"""Multi-chip SPMD/FSDP training entry point for Cloud TPU (v4 / v5e / v6e)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

from .models import ModelConfig, count_params, forward_model, init_model, wsn_layout


PRESETS = {
    "30m": dict(d=448, heads=7, repeats=3, ff_wsn=1080, ff_transformer=1264, ff_hybrid=1104, lr=8e-4),
    "150m": dict(d=768, heads=12, repeats=5, ff_wsn=2024, ff_transformer=2232, ff_hybrid=1968, lr=6e-4),
    "350m": dict(d=1024, heads=16, repeats=6, ff_wsn=3104, ff_transformer=3384, ff_hybrid=3032, lr=4e-4),
    "1b": dict(d=2048, heads=32, repeats=5, ff_wsn=4864, ff_transformer=5408, ff_hybrid=4704, lr=3e-4),
}

MACROS = {
    "wsn": "WSN",
    "hybrid": "GGGH",
    "transformer": "TTTT",
}


def build_fsdp_sharding(tree, mesh: Mesh):
    """Shard largest dimension of >=2D tensors along FSDP axis; replicate 1D/scalar leaves."""
    def _spec(leaf) -> NamedSharding:
        ndim = getattr(leaf, "ndim", 0)
        if ndim < 2:
            return NamedSharding(mesh, P())
        n_dev = mesh.shape["fsdp"]
        for ax in sorted(range(ndim), key=lambda i: leaf.shape[i], reverse=True):
            if leaf.shape[ax] % n_dev == 0:
                spec = [None] * ndim
                spec[ax] = "fsdp"
                return NamedSharding(mesh, P(*spec))
        return NamedSharding(mesh, P())

    return jax.tree_util.tree_map(_spec, tree)


def make_schedule(lr: float, steps: int, warmup: int) -> optax.Schedule:
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=lr,
        warmup_steps=warmup,
        decay_steps=steps,
        end_value=0.1 * lr,
    )


def load_memmap_tokens(path: Path, dtype: str) -> np.ndarray:
    dt = np.uint8 if dtype == "uint8" else np.uint16
    return np.memmap(path, dtype=dt, mode="r")


def main():
    parser = argparse.ArgumentParser(description="Train WSN / Hybrid / Transformer on Cloud TPU.")
    parser.add_argument("--preset", choices=list(PRESETS), default="150m")
    parser.add_argument("--arch", choices=list(MACROS), default="wsn")
    parser.add_argument("--swa-window", type=int, default=8192)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-bin", type=Path, required=True)
    parser.add_argument("--val-bin", type=Path, required=True)
    parser.add_argument("--token-dtype", choices=["uint8", "uint16"], default="uint8")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("tpu_run.jsonl"))
    args = parser.parse_args()

    spec = PRESETS[args.preset]
    ff = spec[f"ff_{args.arch}"]
    lr = args.lr or spec["lr"]
    layout = wsn_layout(spec["repeats"]) if args.arch == "wsn" else MACROS[args.arch] * spec["repeats"]
    cfg = ModelConfig(
        layout=layout,
        d=spec["d"],
        heads=spec["heads"],
        ff=ff,
        vocab=args.vocab,
        damp=0.35,
        chunk_size=64,
        swa_window=args.swa_window,
        use_tiled_ledger=True,
    )

    devices = np.array(jax.devices())
    mesh = Mesh(devices, ("fsdp",))
    data_sharding = NamedSharding(mesh, P("fsdp", None))

    key = jax.random.PRNGKey(args.seed)
    params = init_model(key, cfg)
    param_sharding = build_fsdp_sharding(params, mesh)
    params = jax.device_put(params, param_sharding)

    sched = make_schedule(lr, args.steps, args.warmup)
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=sched, b1=0.9, b2=0.95, weight_decay=0.1),
    )
    opt_sharding = build_fsdp_sharding(jax.eval_shape(tx.init, params), mesh)
    opt_state = jax.jit(tx.init, out_shardings=opt_sharding)(params)

    def loss_fn(p, x, y):
        logits = forward_model(p, x, cfg, compute_dtype=jnp.bfloat16)
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    @jax.jit
    def train_step(p, st, x, y):
        loss, grads = jax.value_and_grad(loss_fn)(p, x, y)
        updates, st = tx.update(grads, st, p)
        p = optax.apply_updates(p, updates)
        return p, st, loss

    @jax.jit
    def eval_step(p, x, y):
        return loss_fn(p, x, y)

    train_data = load_memmap_tokens(args.train_bin, args.token_dtype)
    val_data = load_memmap_tokens(args.val_bin, args.token_dtype)
    rng = np.random.default_rng(10000 + args.seed)
    n_params = count_params(params, include_embedding=False)
    toks_per_step = args.batch_size * args.seq_len

    print(
        f"TPU {args.preset}/{args.arch} ({cfg.layout}) | devices={len(devices)} | "
        f"non_emb={n_params:,} | seq={args.seq_len} | batch={args.batch_size}"
    )

    bits_key = "bpb" if args.vocab == 256 else "bpt"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for step in range(args.steps):
        starts = rng.integers(0, len(train_data) - args.seq_len - 1, size=args.batch_size)
        batch = np.asarray(train_data[starts[:, None] + np.arange(args.seq_len + 1)], dtype=np.int32)
        x = jax.device_put(batch[:, :-1], data_sharding)
        y = jax.device_put(batch[:, 1:], data_sharding)
        params, opt_state, loss = train_step(params, opt_state, x, y)

        if step % args.log_every == 0 or step == args.steps - 1:
            loss_val = float(loss)
            dt = time.monotonic() - t0
            tps = ((step + 1) * toks_per_step) / max(dt, 1e-6)
            rec = {
                "step": step,
                "tokens_M": round((step + 1) * toks_per_step / 1e6, 2),
                "train_loss": round(loss_val, 5),
                f"train_{bits_key}": round(loss_val / math.log(2), 5),
                "tok_per_s": round(tps, 1),
                "elapsed_s": round(dt, 1),
            }
            if step > 0 and (step % (args.log_every * 5) == 0 or step == args.steps - 1):
                v_starts = np.arange(0, min(len(val_data) - args.seq_len - 1, 64 * args.seq_len), args.seq_len)
                v_losses = []
                for j in range(0, len(v_starts) - args.batch_size + 1, args.batch_size):
                    vb = np.asarray(val_data[v_starts[j : j + args.batch_size, None] + np.arange(args.seq_len + 1)], dtype=np.int32)
                    vx = jax.device_put(vb[:, :-1], data_sharding)
                    vy = jax.device_put(vb[:, 1:], data_sharding)
                    v_losses.append(float(eval_step(params, vx, vy)))
                if v_losses:
                    rec[f"val_{bits_key}"] = round(float(np.mean(v_losses)) / math.log(2), 5)
            print(json.dumps(rec), flush=True)
            with args.output.open("a", encoding="utf8") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
