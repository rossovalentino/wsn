"""Matched-budget BPE language model pretraining with WSD schedule, DDP, and resume.

Supports single-GPU (`python scripts/train_bpe.py ...`) and multi-GPU DDP
(`torchrun --nproc_per_node=4 scripts/train_bpe.py ...`) across WSN (`wsn`),
Hybrid (`hybrid`), and RoPE Transformer (`transformer`).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as grad_checkpoint

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wsn import ledger, models
from wsn.data import ResumableTokenLoader, ShardedTokenDataset
from wsn.kernels import causal_conv4, patch_model

PRESETS = {
    "30m": {
        "target": 30_000_000,
        "d": 448,
        "heads": 7,
        "repeats": 3,
        "seq_len": 512,
        "micro_batch": 8,
        "global_batch_tokens": 65_536,
        "default_tokens": 100_000_000,
        "lr": 8.0e-4,
        "warmup": 200,
    },
    "150m": {
        "target": 150_000_000,
        "d": 768,
        "heads": 12,
        "repeats": 5,
        "seq_len": 2048,
        "micro_batch": 4,
        "global_batch_tokens": 524_288,
        "default_tokens": 3_000_000_000,
        "lr": 6.0e-4,
        "warmup": 300,
    },
    "350m": {
        "target": 350_000_000,
        "d": 1024,
        "heads": 16,
        "repeats": 6,
        "seq_len": 2048,
        "micro_batch": 2,
        "global_batch_tokens": 524_288,
        "default_tokens": 7_000_000_000,
        "lr": 4.0e-4,
        "warmup": 500,
    },
    "1b": {
        "target": 1_000_000_000,
        "d": 2048,
        "heads": 32,
        "repeats": 5,
        "seq_len": 2048,
        "micro_batch": 1,
        "global_batch_tokens": 524_288,
        "default_tokens": 20_000_000_000,
        "lr": 3.0e-4,
        "warmup": 1000,
    },
}

ARCH_MACROS = {
    "wsn": "WSN",
    "hybrid": "GGGH",
    "transformer": "TTTT",
}


def init_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dev = torch.device("cuda", local_rank)
        else:
            dev = torch.device("cpu")
        return rank, world_size, local_rank, dev
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def build_bpe_model(
    preset: str,
    arch: str,
    vocab_size: int,
    *,
    damp: float = 0.35,
    swa_window: int = 8192,
    use_cuda_kernels: bool = True,
):
    spec = PRESETS[preset]
    if arch == "wsn":
        layout = models.wsn_layout(spec["repeats"])
        model = models.build(
            layout,
            spec["d"],
            spec["heads"],
            spec["target"],
            swa_window=swa_window,
            qk_norm_ledger=False,
            vocab=vocab_size,
        )
    else:
        layout = ARCH_MACROS[arch] * spec["repeats"]
        model = models.build(layout, spec["d"], spec["heads"], spec["target"], vocab=vocab_size)
    if arch == "wsn" and damp < 1.0:
        for blk in model.blocks:
            if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, damp)
    if use_cuda_kernels and torch.cuda.is_available() and arch in ("wsn", "hybrid"):
        patch_model(model)
    return model, layout


def lr_at_step(
    step: int,
    total_steps: int,
    lr: float,
    warmup: int,
    schedule: str,
    decay_frac: float,
    min_lr_ratio: float,
    stable_only: bool,
) -> float:
    if warmup > 0 and step < warmup:
        return lr * (step + 1) / warmup
    if schedule == "cosine":
        prog = (step - warmup) / max(1, total_steps - warmup)
        return lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
    # WSD: Warmup -> Stable -> Linear Decay
    if stable_only or decay_frac <= 0.0:
        return lr
    decay_steps = max(1, int(round(total_steps * decay_frac)))
    decay_start = max(warmup, total_steps - decay_steps)
    if step < decay_start:
        return lr
    prog = min(1.0, (step - decay_start) / max(1, total_steps - decay_start))
    return lr * (1.0 - prog * (1.0 - min_lr_ratio))


def _chunk_ce_fn(h_chunk: torch.Tensor, weight: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h_chunk, weight).float()
    return F.cross_entropy(logits, y_chunk, reduction="sum")


def chunked_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int = 1024,
    use_ckpt: bool = True,
) -> torch.Tensor:
    """Exact FP32 cross-entropy over large vocabularies without O(B*L*V) logit peak VRAM."""
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    y_flat = targets.reshape(-1)
    n_tok = h_flat.shape[0]
    total = h_flat.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_size):
        hc = h_flat[start : start + chunk_size]
        yc = y_flat[start : start + chunk_size]
        if use_ckpt and torch.is_grad_enabled():
            total = total + grad_checkpoint(_chunk_ce_fn, hc, weight, yc, use_reentrant=False)
        else:
            total = total + _chunk_ce_fn(hc, weight, yc)
    return total / n_tok


def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


@torch.inference_mode()
def eval_disjoint_nll(
    model: torch.nn.Module,
    val_ds: ShardedTokenDataset,
    seq_len: int,
    dev: torch.device,
    *,
    max_windows: int = 128,
    batch_size: int = 4,
    chunk_size: int = 1024,
) -> tuple[float, float, int]:
    max_possible = (val_ds.total_tokens - 1) // seq_len
    n_win = min(max_possible, max_windows)
    if n_win <= 0:
        return float("nan"), float("nan"), 0
    starts = np.arange(n_win, dtype=np.int64) * seq_len
    model.eval()
    total_nll = 0.0
    total_toks = 0
    amp_ctx = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    with amp_ctx:
        for i in range(0, n_win, batch_size):
            x, y = val_ds.sample_batch(starts[i : i + batch_size], seq_len)
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            h = model(tokens=x, return_hidden=True)["hidden"]
            loss = chunked_cross_entropy(h, model.emb.weight, y, chunk_size=chunk_size, use_ckpt=False)
            n = y.numel()
            total_nll += float(loss.item()) * n
            total_toks += n
    mean_nll = total_nll / max(1, total_toks)
    return mean_nll, math.exp(min(mean_nll, 20.0)), n_win


@torch.inference_mode()
def eval_ledger_ablations(
    model: torch.nn.Module,
    val_ds: ShardedTokenDataset,
    arch: str,
    seq_len: int,
    dev: torch.device,
    *,
    max_windows: int = 64,
    batch_size: int = 4,
) -> dict:
    if arch != "wsn":
        return {}
    base_nll, _, _ = eval_disjoint_nll(model, val_ds, seq_len, dev, max_windows=max_windows, batch_size=batch_size)
    out = {"ablate_base_nll": round(base_nll, 5)}

    saved_tg = []
    for blk in model.blocks:
        if isinstance(blk.mix, ledger.LedgerAttention) and not blk.mix.overwrite_only:
            saved_tg.append((blk.mix, blk.mix.tgate.weight.detach().clone(), blk.mix.tgate.bias.detach().clone()))
            blk.mix.tgate.weight.zero_()
            blk.mix.tgate.bias.fill_(-1000.0)
    notrans_nll, _, _ = eval_disjoint_nll(model, val_ds, seq_len, dev, max_windows=max_windows, batch_size=batch_size)
    for m, w, b in saved_tg:
        m.tgate.weight.copy_(w)
        m.tgate.bias.copy_(b)
    out["transport_off_nll"] = round(notrans_nll, 5)
    out["delta_transport_nll"] = round(notrans_nll - base_nll, 5)

    saved_fwds = []
    for blk in model.blocks:
        if isinstance(blk.mix, ledger.LedgerAttention):
            m = blk.mix
            saved_fwds.append((m, m.forward))

            def _plain_ablate(x, events=None, mod=m):
                bs, slen, d = x.shape
                heads, dh = mod.heads, mod.dh
                z = (
                    causal_conv4(mod.qkv(x), mod.conv.weight, silu=False)
                    if x.is_cuda
                    else mod.conv(mod.qkv(x).transpose(1, 2))[..., :slen].transpose(1, 2)
                )
                q, k, v = (t.reshape(bs, slen, heads, dh).transpose(1, 2) for t in z.chunk(3, -1))
                if mod.q_norm is not None:
                    q, k = mod.q_norm(q).to(v.dtype), mod.k_norm(k).to(v.dtype)
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                y = y.transpose(1, 2).reshape(bs, slen, d)
                return mod.out(y * mod.gate(x).sigmoid())

            m.forward = _plain_ablate

    plain_nll, _, _ = eval_disjoint_nll(model, val_ds, seq_len, dev, max_windows=max_windows, batch_size=batch_size)
    for m, orig_fwd in saved_fwds:
        m.forward = orig_fwd
    out["overwrite_off_nll"] = round(plain_nll, 5)
    out["delta_overwrite_nll"] = round(plain_nll - base_nll, 5)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Directory with meta.json and train/val shards.")
    p.add_argument("--preset", choices=sorted(PRESETS), default="150m")
    p.add_argument("--arch", choices=sorted(ARCH_MACROS), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--global-batch-tokens", type=int, default=None)
    p.add_argument("--tokens", type=int, default=None, help="Total training tokens (overrides preset default).")
    p.add_argument("--steps", type=int, default=None, help="Exact optimizer steps (overrides --tokens).")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    p.add_argument("--decay-frac", type=float, default=0.10, help="Fraction of steps for WSD linear cooldown.")
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--stable-only", action="store_true", help="Keep LR flat after warmup (no cooldown phase).")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-ckpt", action="store_true", help="Enable per-block activation checkpointing.")
    p.add_argument("--cuda-graph", action="store_true", help="Capture single-GPU micro-step forward/backward in a CUDA Graph.")
    p.add_argument("--ce-chunk", type=int, default=1024, help="Token chunk size for exact FP32 cross-entropy.")
    p.add_argument("--swa-window", type=int, default=8192, help="Sliding window size for WSN S blocks (8192 = global GQA, 512 = bounded SWA).")
    p.add_argument("--no-cuda-kernels", action="store_true", help="Disable native CUDA kernel patching.")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--val-windows", type=int, default=128)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", type=Path, default=None, help="Resume model/optimizer/data cursor from checkpoint.")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "bpe_scaling")
    p.add_argument("--run-name", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank, world_size, _local_rank, dev = init_distributed()
    is_main = rank == 0

    spec = PRESETS[args.preset]
    seq_len = args.seq_len or spec["seq_len"]
    micro_batch = args.micro_batch or spec["micro_batch"]
    global_batch_tokens = args.global_batch_tokens or spec["global_batch_tokens"]
    lr = args.lr or spec["lr"]
    warmup = args.warmup if args.warmup is not None else spec["warmup"]

    toks_per_micro_all_ranks = micro_batch * seq_len * world_size
    if global_batch_tokens < toks_per_micro_all_ranks or global_batch_tokens % toks_per_micro_all_ranks != 0:
        raise ValueError(
            f"global_batch_tokens ({global_batch_tokens}) must be a positive multiple of "
            f"micro_batch * seq_len * world_size ({toks_per_micro_all_ranks})."
        )
    accum = global_batch_tokens // toks_per_micro_all_ranks

    if args.steps is not None:
        total_steps = args.steps
    else:
        target_tokens = args.tokens or spec["default_tokens"]
        total_steps = max(1, math.ceil(target_tokens / global_batch_tokens))

    train_ds = ShardedTokenDataset(args.data, split="train")
    val_ds = ShardedTokenDataset(args.data, split="val")
    vocab_size = train_ds.padded_vocab_size

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    raw_model, layout = build_bpe_model(
        args.preset,
        args.arch,
        vocab_size,
        damp=0.35,
        swa_window=args.swa_window,
        use_cuda_kernels=not args.no_cuda_kernels,
    )
    raw_model = raw_model.to(dev)
    non_emb_params = models.count_params(raw_model)
    total_params = sum(p.numel() for p in raw_model.parameters())

    # Apply weight decay only to 2D+ matrices, excluding biases, RMSNorm weights, and embeddings.
    decay_params, no_decay_params = [], []
    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.startswith(("emb.", "base.emb.")):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    opt_kwargs = {"lr": lr, "betas": (0.9, 0.95)}
    if dev.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        **opt_kwargs,
    )

    loader = ResumableTokenLoader(
        train_ds, seq_len, micro_batch, seed=10000 + args.seed, rank=rank, world_size=world_size
    )

    start_step = 0
    tokens_seen = 0
    best_val_nll = float("inf")
    hist: list[list] = []
    val_curve: list[list] = []

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        tokens_seen = int(ckpt.get("tokens_seen", start_step * global_batch_tokens))
        best_val_nll = float(ckpt.get("best_val_nll", float("inf")))
        hist = list(ckpt.get("hist", []))
        val_curve = list(ckpt.get("val_curve", []))
        if "data_state" in ckpt:
            loader.load_state_dict(ckpt["data_state"])
        if is_main:
            print(f"resumed from {args.resume} at step={start_step} tokens={tokens_seen / 1e6:.2f}M", flush=True)

    model: torch.nn.Module = (
        DDP(raw_model, device_ids=[dev.index] if dev.type == "cuda" else None) if world_size > 1 else raw_model
    )

    run_name = args.run_name or f"{args.preset}-{args.arch}-s{args.seed}"
    args.out.mkdir(parents=True, exist_ok=True)
    latest_path = args.out / f"{run_name}_latest.pt"
    stable_path = args.out / f"{run_name}_stable.pt"
    final_path = args.out / f"{run_name}_final.pt"
    log_path = args.out / f"bpe_{args.preset}.jsonl"

    decay_steps = max(1, int(round(total_steps * args.decay_frac))) if (args.schedule == "wsd" and not args.stable_only) else 0
    decay_start = max(warmup, total_steps - decay_steps) if decay_steps > 0 else total_steps + 1

    if is_main:
        print(
            f"run={run_name} layout={layout} world={world_size} non_emb={non_emb_params:,} total={total_params:,} "
            f"ff={raw_model.ff} vocab={vocab_size} seq={seq_len} micro={micro_batch} accum={accum} "
            f"gbt={global_batch_tokens:,} steps={start_step}->{total_steps} ({total_steps * global_batch_tokens / 1e9:.3f}B tok) "
            f"sched={args.schedule} grad_ckpt={args.grad_ckpt}",
            flush=True,
        )

    def make_ckpt(step_done: int) -> dict:
        return {
            "preset": args.preset,
            "arch": args.arch,
            "layout": layout,
            "seed": args.seed,
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "step": step_done,
            "tokens_seen": tokens_seen,
            "best_val_nll": best_val_nll,
            "model": raw_model.state_dict(),
            "optimizer": opt.state_dict(),
            "data_state": loader.state_dict(),
            "hist": hist,
            "val_curve": val_curve,
        }

    amp_ctx = torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")
    use_graph = bool(args.cuda_graph and dev.type == "cuda" and world_size == 1)
    if args.cuda_graph and not use_graph and is_main:
        print("note: --cuda-graph requires single-GPU CUDA; falling back to eager mode.", flush=True)

    capture = None
    g_bx = g_by = g_loss_acc = None
    inv_accum = 1.0 / accum

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    model.train()
    if use_graph:
        g_bx = torch.zeros((micro_batch, seq_len), device=dev, dtype=torch.long)
        g_by = torch.zeros((micro_batch, seq_len), device=dev, dtype=torch.long)
        g_loss_acc = torch.zeros((), device=dev, dtype=torch.float32)

        def _micro_fb():
            with amp_ctx:
                h = raw_model(tokens=g_bx, return_hidden=True, grad_ckpt=args.grad_ckpt)["hidden"]
                loss = chunked_cross_entropy(h, raw_model.emb.weight, g_by, chunk_size=args.ce_chunk, use_ckpt=True)
            (loss * inv_accum).backward()
            g_loss_acc.add_(loss.detach())

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=False)
                _micro_fb()
        torch.cuda.current_stream().wait_stream(stream)
        opt.zero_grad(set_to_none=False)
        g_loss_acc.zero_()

        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture, stream=stream):
            _micro_fb()
        opt.zero_grad(set_to_none=False)
        g_loss_acc.zero_()

    t_start = time.monotonic()
    steps_run = 0
    saved_stable = False

    for step in range(start_step, total_steps):
        if is_main and not saved_stable and args.schedule == "wsd" and not args.stable_only and step == decay_start:
            atomic_save(make_ckpt(step), stable_path)
            saved_stable = True
            print(f"saved pre-cooldown stable branch -> {stable_path.name} (step {step})", flush=True)

        cur_lr = lr_at_step(
            step, total_steps, lr, warmup, args.schedule, args.decay_frac, args.min_lr_ratio, args.stable_only
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if use_graph:
            opt.zero_grad(set_to_none=False)
            g_loss_acc.zero_()
            for _ in range(accum):
                x, y = loader.next_batch()
                g_bx.copy_(x, non_blocking=True)
                g_by.copy_(y, non_blocking=True)
                capture.replay()
            loss_acc = g_loss_acc
        else:
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=dev, dtype=torch.float32)

            for micro_idx in range(accum):
                x, y = loader.next_batch()
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                sync_ctx = model.no_sync() if (world_size > 1 and micro_idx < accum - 1) else nullcontext()
                with sync_ctx:
                    with amp_ctx:
                        h = model(tokens=x, return_hidden=True, grad_ckpt=args.grad_ckpt)["hidden"]
                        loss = chunked_cross_entropy(h, raw_model.emb.weight, y, chunk_size=args.ce_chunk, use_ckpt=True)
                    (loss / accum).backward()
                loss_acc += loss.detach()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        step_loss = loss_acc / accum
        if world_size > 1:
            dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)
        tr_loss = float(step_loss.item())
        if not math.isfinite(tr_loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")

        tokens_seen += global_batch_tokens
        steps_run += 1
        step_done = step + 1

        did_val = step_done % args.val_every == 0 or step_done == total_steps
        did_save = args.save_every > 0 and step_done % args.save_every == 0 and step_done < total_steps

        if is_main and (step == start_step or step_done % args.log_every == 0 or did_val):
            elapsed = time.monotonic() - t_start
            tok_s = (steps_run * global_batch_tokens) / max(1e-6, elapsed)
            hist.append([step_done, round(tr_loss, 5), round(elapsed, 1)])
            msg = (
                f"{run_name} step {step_done:5d}/{total_steps} ({tokens_seen / 1e6:7.1f}M tok): "
                f"loss={tr_loss:.4f} ppl={math.exp(min(tr_loss, 20.0)):6.2f} lr={cur_lr:.2e} "
                f"gnorm={float(grad_norm):.2f} | {tok_s / 1000:.1f}k tok/s | {elapsed:.0f}s"
            )
            if did_val:
                vnll, vppl, _ = eval_disjoint_nll(
                    raw_model, val_ds, seq_len, dev, max_windows=args.val_windows, batch_size=max(1, micro_batch)
                )
                best_val_nll = min(best_val_nll, vnll)
                val_curve.append([step_done, round(tokens_seen / 1e6, 2), round(elapsed, 1), round(vnll, 5)])
                msg += f" | val_nll={vnll:.4f} (ppl={vppl:.2f})"
                model.train()
            print(msg, flush=True)

        if is_main and did_save:
            atomic_save(make_ckpt(step_done), latest_path)

        if world_size > 1 and (did_val or did_save):
            dist.barrier()

    if world_size > 1:
        dist.barrier()

    if is_main:
        train_secs = time.monotonic() - t_start
        avg_tok_s = (steps_run * global_batch_tokens) / max(1e-6, train_secs)
        peak_mib = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0

        atomic_save(make_ckpt(total_steps), final_path)
        atomic_save(make_ckpt(total_steps), latest_path)

        capture = None
        del opt
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        eval_lens = [seq_len]
        for mult in (2, 4):
            cand = seq_len * mult
            if cand <= 8192 and val_ds.total_tokens > cand + 1:
                eval_lens.append(cand)

        extrap = {}
        for el in eval_lens:
            bs_eval = max(1, micro_batch // max(1, el // seq_len))
            max_w = max(16, args.val_windows // max(1, el // seq_len))
            nll, ppl, nw = eval_disjoint_nll(raw_model, val_ds, el, dev, max_windows=max_w, batch_size=bs_eval)
            extrap[f"val_nll_L{el}"] = round(nll, 5)
            extrap[f"val_ppl_L{el}"] = round(ppl, 3)
            extrap[f"n_win_L{el}"] = nw

        ablate = eval_ledger_ablations(
            raw_model,
            val_ds,
            args.arch,
            seq_len,
            dev,
            max_windows=min(64, args.val_windows),
            batch_size=max(1, micro_batch),
        )

        rec = {
            "run_name": run_name,
            "preset": args.preset,
            "arch": args.arch,
            "layout": layout,
            "seed": args.seed,
            "world_size": world_size,
            "d": spec["d"],
            "heads": spec["heads"],
            "ff": raw_model.ff,
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "params": non_emb_params,
            "total_params": total_params,
            "steps": total_steps,
            "tokens_M": round(tokens_seen / 1e6, 2),
            "schedule": args.schedule,
            "train_seconds": round(train_secs, 2),
            "train_tok_per_s": round(avg_tok_s, 1),
            "peak_train_mib": round(peak_mib, 1),
            "checkpoint": final_path.name,
            "dataset": train_ds.meta.get("source"),
            "tokenizer": train_ds.tokenizer,
            **extrap,
            **ablate,
            "val_curve": val_curve,
            "hist": hist,
        }
        print(json.dumps({k: v for k, v in rec.items() if k not in ("hist", "val_curve")}, indent=2), flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, allow_nan=False) + "\n")

    train_ds.close()
    val_ds.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
