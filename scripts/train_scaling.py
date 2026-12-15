"""Matched-budget language modeling scaling study on the byte-level Python corpus.

Compares WSN (GGWS + middle GGES with ConstantLerp damping), Hybrid (GGGH), and RoPE Transformer (TTTT)
at matched non-embedding parameter budgets with an identical deterministic batch stream,
CUDA-graphed micro-steps, disjoint evaluation at L=512/1024/2048, causal Ledger ablations,
and CUDA-graphed autoregressive decode benchmarks.
"""

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsn import ledger, models
from wsn.data import CodeLM, default_code_roots
from wsn.kernels import FastDecodeCache, causal_conv4, patch_model

SCALES = {
    "3m": {
        "target": 3_575_580,
        "d": 256,
        "heads": 4,
        "repeats": 1,
        "micro_batch": 16,
        "accum": 2,
        "steps": 2500,
        "lr": 1.5e-3,
        "warmup": 200,
    },
    "15m": {
        "target": 15_000_000,
        "d": 384,
        "heads": 6,
        "repeats": 2,
        "micro_batch": 8,
        "accum": 4,
        "steps": 4000,
        "lr": 1.0e-3,
        "warmup": 200,
    },
    "30m": {
        "target": 30_000_000,
        "d": 448,
        "heads": 7,
        "repeats": 3,
        "micro_batch": 8,
        "accum": 4,
        "steps": 5000,
        "lr": 8.0e-4,
        "warmup": 250,
    },
}

ARCH_MACROS = {
    "wsn": "WSN",
    "transformer": "TTTT",
    "hybrid": "GGGH",
}


def amp(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def build_scaled_model(
    scale_name: str,
    arch_name: str,
    damp: float = 0.35,
    swa_window: int = 8192,
    use_cuda_kernels: bool = True,
):
    spec = SCALES[scale_name]
    if arch_name == "wsn":
        layout = models.wsn_layout(spec["repeats"])
        model = models.build(
            layout,
            spec["d"],
            spec["heads"],
            spec["target"],
            swa_window=swa_window,
            qk_norm_ledger=False,
            vocab=256,
        )
    else:
        layout = ARCH_MACROS[arch_name] * spec["repeats"]
        model = models.build(layout, spec["d"], spec["heads"], spec["target"], vocab=256)
    if arch_name == "wsn" and damp < 1.0:
        for blk in model.blocks:
            if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, damp)
    if use_cuda_kernels and arch_name in ("wsn", "hybrid"):
        patch_model(model)
    return model, layout


def lr_schedule(step: int, total: int, lr: float, warm: int) -> float:
    if step < warm:
        return lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.inference_mode()
def eval_disjoint_bpb(model, ds: CodeLM, seq_len: int, dev: torch.device, max_windows: int = None, batch_size: int = 8):
    n_test = len(ds.test)
    starts = np.arange(0, n_test - seq_len - 1, seq_len, dtype=np.int64)
    if max_windows is not None:
        starts = starts[:max_windows]
    model.eval()
    total_nll = torch.zeros((), dtype=torch.float64, device=dev)
    total_toks = 0
    with amp(dev):
        for j in range(0, len(starts), batch_size):
            b_starts = starts[j : j + batch_size]
            toks = ds.test[b_starts[:, None] + np.arange(seq_len + 1)].astype(np.int64)
            x = torch.from_numpy(toks[:, :-1]).to(dev)
            y = torch.from_numpy(toks[:, 1:]).to(dev)
            logits = model(tokens=x)["logits"]
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum")
            total_nll += loss.double()
            total_toks += y.numel()
    return float(total_nll.item() / total_toks / math.log(2)), int(len(starts))


@torch.inference_mode()
def eval_fast_val(model, ds: CodeLM, dev: torch.device, batch_size: int = 8) -> float:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    with amp(dev):
        for x, y in ds.test_batches(batch_size, dev):
            logits = model(tokens=x)["logits"]
            total_nll += F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum").item()
            total_toks += y.numel()
    return total_nll / total_toks / math.log(2)


@torch.inference_mode()
def eval_ledger_ablations(model, ds: CodeLM, dev: torch.device, batch_size: int = 8) -> dict:
    saved_tg = []
    for blk in model.blocks:
        if isinstance(blk.mix, ledger.LedgerAttention) and not blk.mix.overwrite_only:
            saved_tg.append((blk.mix, blk.mix.tgate.weight.detach().clone(), blk.mix.tgate.bias.detach().clone()))
            blk.mix.tgate.weight.zero_()
            blk.mix.tgate.bias.fill_(-1000.0)
    bpb_notrans, _ = eval_disjoint_bpb(model, ds, 512, dev, max_windows=512, batch_size=batch_size)
    for m, w, b in saved_tg:
        m.tgate.weight.copy_(w)
        m.tgate.bias.copy_(b)

    saved_fwds = []
    for blk in model.blocks:
        if isinstance(blk.mix, ledger.LedgerAttention):
            m = blk.mix
            saved_fwds.append((m, m.forward))

            def _plain_ablate(x, events=None, mod=m):
                bs, seq_len, d = x.shape
                heads, dh = mod.heads, mod.dh
                z = causal_conv4(mod.qkv(x), mod.conv.weight, silu=False)
                q, k, v = (t.reshape(bs, seq_len, heads, dh).transpose(1, 2) for t in z.chunk(3, -1))
                if mod.q_norm is not None:
                    q, k = mod.q_norm(q).to(v.dtype), mod.k_norm(k).to(v.dtype)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                y = y.transpose(1, 2).reshape(bs, seq_len, d)
                return mod.out(y * mod.gate(x).sigmoid())

            m.forward = _plain_ablate
    bpb_plain, _ = eval_disjoint_bpb(model, ds, 512, dev, max_windows=512, batch_size=batch_size)
    for m, orig_fwd in saved_fwds:
        m.forward = orig_fwd

    bpb_base512, _ = eval_disjoint_bpb(model, ds, 512, dev, max_windows=512, batch_size=batch_size)
    return {
        "ablate_base512_bpb": round(bpb_base512, 5),
        "transport_off_bpb": round(bpb_notrans, 5),
        "delta_transport_bpb": round(bpb_notrans - bpb_base512, 5),
        "overwrite_off_bpb": round(bpb_plain, 5),
        "delta_overwrite_bpb": round(bpb_plain - bpb_base512, 5),
    }


@torch.inference_mode()
def eval_decode_and_eviction(model, ds: CodeLM, arch_name: str, dev: torch.device) -> dict:
    model.eval()
    starts = np.arange(0, len(ds.test) - 513, 512, dtype=np.int64)[:16]
    toks = ds.test[starts[:, None] + np.arange(513)].astype(np.int64)
    x_eval = torch.from_numpy(toks[:, :-1]).to(dev)
    y_eval = torch.from_numpy(toks[:, 1:]).to(dev)

    res = {}
    taus = [0.0, 1e-2] if arch_name == "wsn" else [0.0]
    for tau in taus:
        dec = FastDecodeCache(model, 16, 512, dev, tau=tau).capture_graph(dtype=torch.bfloat16)
        nll = 0.0
        for t in range(512):
            logits = dec.step(x_eval[:, t], use_graph=True, dtype=torch.bfloat16)
            nll += F.cross_entropy(logits.float(), y_eval[:, t], reduction="sum").item()
        bpb = nll / (16 * 512) / math.log(2)
        ret = dec.live_ledger_retention()
        tag = f"tau{tau:.0e}" if tau > 0 else "tau0"
        res[f"decode16_bpb_{tag}"] = round(bpb, 5)
        res[f"decode16_ledger_ret_{tag}"] = round(ret, 4)
        del dec
        gc.collect()
        torch.cuda.empty_cache()

    code_seq = torch.from_numpy(ds.test[:2048].astype(np.int64)).to(dev)
    for batch_size in (1, 8):
        seq_b = code_seq.unsqueeze(0).expand(batch_size, -1).contiguous()
        for seq_len in (512, 2048):
            for tau in taus:
                dec = FastDecodeCache(model, batch_size, seq_len, dev, tau=tau).capture_graph(dtype=torch.bfloat16)
                for t in range(8):
                    dec.step(seq_b[:, t], use_graph=True, dtype=torch.bfloat16)
                dec.reset()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for t in range(seq_len):
                    dec.step(seq_b[:, t], use_graph=True, dtype=torch.bfloat16)
                torch.cuda.synchronize()
                dt_s = time.perf_counter() - t0
                tag = f"tau{tau:.0e}" if tau > 0 else "tau0"
                res[f"toks_B{batch_size}_L{seq_len}_{tag}"] = round((batch_size * seq_len) / dt_s, 1)
                res[f"ret_B{batch_size}_L{seq_len}_{tag}"] = round(dec.live_ledger_retention(), 4)
                del dec
                gc.collect()
                torch.cuda.empty_cache()
    return res


def run_scaled_experiment(scale_name: str, arch_name: str, seed: int, out_dir: Path, steps_override=None):
    dev = torch.device("cuda")
    spec = SCALES[scale_name]
    steps = steps_override or spec["steps"]
    b_micro = spec["micro_batch"]
    accum = spec["accum"]
    seq_len = 512

    log_path = out_dir / f"scaling_{scale_name}.jsonl"
    cp_path = out_dir / f"{scale_name}-{arch_name}-s{seed}.pt"
    if log_path.exists() and cp_path.exists():
        done = {
            (json.loads(s).get("scale"), json.loads(s).get("arch"), json.loads(s).get("seed"), json.loads(s).get("steps"))
            for s in log_path.read_text(encoding="utf8").splitlines()
            if s.strip()
        }
        if (scale_name, arch_name, seed, steps) in done:
            print(f"skip {scale_name} {arch_name} s{seed}", flush=True)
            return

    ds = CodeLM(default_code_roots())

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    batch_rng = np.random.default_rng(10000 + seed)

    model, layout = build_scaled_model(scale_name, arch_name, damp=0.35, use_cuda_kernels=True)
    model = model.to(dev)
    params = models.count_params(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"start {scale_name} {arch_name} ({layout}) seed={seed} non_emb={params:,} "
        f"total={total_params:,} ff={model.ff} steps={steps} ({steps * b_micro * accum * seq_len / 1e6:.1f}M toks)",
        flush=True,
    )

    opt = torch.optim.AdamW(
        model.parameters(), lr=spec["lr"], betas=(0.9, 0.95), weight_decay=0.1, fused=True
    )

    bx = torch.zeros((b_micro, seq_len), device=dev, dtype=torch.long)
    by = torch.zeros((b_micro, seq_len), device=dev, dtype=torch.long)
    inv_accum = 1.0 / accum

    def next_micro_batch():
        starts = batch_rng.integers(0, len(ds.train) - seq_len - 1, size=b_micro)
        arr = ds.train[starts[:, None] + np.arange(seq_len + 1)].astype(np.int64)
        return torch.from_numpy(arr[:, :-1]), torch.from_numpy(arr[:, 1:])

    def micro_fb():
        with amp(dev):
            logits = model(tokens=bx)["logits"]
            loss = F.cross_entropy(logits.float().flatten(0, 1), by.flatten())
        (loss * inv_accum).backward()
        return loss

    torch.cuda.reset_peak_memory_stats()
    model.train()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            opt.zero_grad(set_to_none=False)
            _ = micro_fb()
    torch.cuda.current_stream().wait_stream(stream)
    opt.zero_grad(set_to_none=False)

    g_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)
    capture = torch.cuda.CUDAGraph()
    with torch.cuda.graph(capture, stream=stream):
        g_loss = micro_fb()
        g_loss_acc.add_(g_loss)
    opt.zero_grad(set_to_none=False)

    batch_rng = np.random.default_rng(10000 + seed)

    hist = []
    val_curve = []
    t_start = time.monotonic()
    toks_per_step = b_micro * accum * seq_len

    for step in range(steps):
        opt.param_groups[0]["lr"] = lr_schedule(step, steps, spec["lr"], spec["warmup"])
        opt.zero_grad(set_to_none=False)
        g_loss_acc.zero_()
        for _ in range(accum):
            hx, hy = next_micro_batch()
            bx.copy_(hx, non_blocking=True)
            by.copy_(hy, non_blocking=True)
            capture.replay()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 250 == 0 or step == steps - 1:
            tr_loss = g_loss_acc.item() * inv_accum
            if not math.isfinite(tr_loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            elapsed = time.monotonic() - t_start
            tok_s = ((step + 1) * toks_per_step) / max(1e-6, elapsed)
            hist.append([step, round(tr_loss, 5), round(elapsed, 1)])
            msg = (
                f"{scale_name}/{arch_name} step {step:4d}/{steps}: "
                f"loss={tr_loss:.4f} (bpb={tr_loss / math.log(2):.4f}) | {tok_s / 1000:.1f}k tok/s | {elapsed:.0f}s"
            )
            if (step > 0 and step % 500 == 0) or step == steps - 1:
                vbpb = eval_fast_val(model, ds, dev, batch_size=b_micro)
                val_curve.append([step, round((step + 1) * toks_per_step / 1e6, 2), round(elapsed, 1), round(vbpb, 5)])
                msg += f" | val256_bpb={vbpb:.4f}"
                model.train()
            print(msg, flush=True)

    train_secs = time.monotonic() - t_start
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    avg_tok_s = (steps * toks_per_step) / train_secs

    torch.save(
        {"scale": scale_name, "arch": arch_name, "layout": layout, "seed": seed, "weights": model.state_dict()},
        cp_path,
    )
    del capture, opt
    gc.collect()
    torch.cuda.empty_cache()

    bpb_512, n_512 = eval_disjoint_bpb(model, ds, 512, dev, batch_size=max(4, b_micro))
    bpb_1024, n_1024 = eval_disjoint_bpb(model, ds, 1024, dev, max_windows=512, batch_size=max(2, b_micro // 2))
    bpb_2048, n_2048 = eval_disjoint_bpb(model, ds, 2048, dev, max_windows=256, batch_size=2)

    ablate = eval_ledger_ablations(model, ds, dev, batch_size=max(4, b_micro)) if arch_name == "wsn" else {}
    dec_stats = eval_decode_and_eviction(model, ds, arch_name, dev)

    rec = {
        "scale": scale_name,
        "arch": arch_name,
        "layout": layout,
        "seed": seed,
        "d": spec["d"],
        "heads": spec["heads"],
        "ff": model.ff,
        "params": params,
        "total_params": total_params,
        "steps": steps,
        "tokens_M": round(steps * toks_per_step / 1e6, 2),
        "train_seconds": round(train_secs, 2),
        "train_tok_per_s": round(avg_tok_s, 1),
        "peak_train_mib": round(peak_mib, 1),
        "disjoint_bpb_L512": round(bpb_512, 5),
        "n_win_L512": n_512,
        "disjoint_bpb_L1024": round(bpb_1024, 5),
        "n_win_L1024": n_1024,
        "disjoint_bpb_L2048": round(bpb_2048, 5),
        "n_win_L2048": n_2048,
        "val_curve": val_curve,
        "hist": hist,
        "checkpoint": cp_path.name,
        "corpus": ds.hashes,
        **ablate,
        **dec_stats,
    }
    print(json.dumps({k: v for k, v in rec.items() if k not in ("hist", "val_curve", "corpus")}, indent=2), flush=True)
    with log_path.open("a", encoding="utf8") as f:
        f.write(json.dumps(rec, allow_nan=False) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=sorted(SCALES), required=True)
    p.add_argument("--archs", nargs="+", choices=sorted(ARCH_MACROS), default=["wsn", "transformer", "hybrid"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "scaling")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for arch in args.archs:
        run_scaled_experiment(args.scale, arch, args.seed, args.out, args.steps)


if __name__ == "__main__":
    main()
