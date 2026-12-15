"""Reproducible CUDA kernel and full-model step throughput benchmarks."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_scaling import build_scaled_model
from wsn import ledger, models
from wsn.kernels import flash_ledger, flash_swa, gated_delta_chunk_tc, gated_delta_recurrent, patch_model


def bench_ms(fn, warmup: int = 8, iters: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def bench_graph_step(model, batch_size: int, seq_len: int, dev: torch.device):
    model = model.to(dev).train()
    x = torch.randint(0, 256, (batch_size, seq_len), device=dev)
    y = torch.randint(0, 256, (batch_size, seq_len), device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)

    def fwd_bwd():
        opt.zero_grad(set_to_none=False)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(tokens=x)["logits"]
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        loss.backward()
        return loss

    torch.cuda.reset_peak_memory_stats()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _ = fwd_bwd()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _ = fwd_bwd()
    ms = bench_ms(lambda: graph.replay(), warmup=5, iters=20)
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    del graph, opt, model
    gc.collect()
    torch.cuda.empty_cache()
    return round(ms, 2), round((batch_size * seq_len) / (ms / 1000.0), 1), round(peak_mib, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    dev = torch.device("cuda")
    records = []

    for batch_size, seq_len in [(8, 512), (4, 1024), (2, 2048), (1, 4096)]:
        heads, dh, dv, dw = 6, 64, 72, 32
        q = torch.randn(batch_size, heads, seq_len, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(batch_size, heads, seq_len, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(batch_size, heads, seq_len, dv, device=dev, dtype=torch.bfloat16, requires_grad=True)
        w = F.normalize(torch.randn(batch_size, heads, seq_len, dw, device=dev, dtype=torch.float32), dim=-1).detach().requires_grad_(True)
        logits = torch.randn(batch_size, heads, seq_len, device=dev, dtype=torch.float32, requires_grad=True)
        do = torch.randn(batch_size, heads, seq_len, dv, device=dev, dtype=torch.bfloat16)

        def run_fl():
            for t in (q, k, v, w, logits):
                t.grad = None
            out = flash_ledger(q, k, v, w, logits)
            out.backward(do)

        fl_ms = bench_ms(run_fl, warmup=5, iters=15)

        v_ow = torch.randn(batch_size, heads, seq_len, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        do_ow = torch.randn(batch_size, heads, seq_len, dh, device=dev, dtype=torch.bfloat16)

        def run_fl_ow():
            for t in (q, k, v_ow, w, logits):
                t.grad = None
            out = flash_ledger(q, k, v_ow, w, logits)
            out.backward(do_ow)

        fl_ow_ms = bench_ms(run_fl_ow, warmup=5, iters=15)

        kv_heads = models.default_kv_heads(heads)
        k_s = torch.randn(batch_size, kv_heads, seq_len, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        v_s = torch.randn(batch_size, kv_heads, seq_len, dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        do_s = torch.randn(batch_size, heads, seq_len, dh, device=dev, dtype=torch.bfloat16)

        def run_swa(win):
            for t in (q, k_s, v_s):
                t.grad = None
            out = flash_swa(q, k_s, v_s, win)
            out.backward(do_s)

        swa_global_ms = bench_ms(lambda: run_swa(8192), warmup=5, iters=15)
        swa_512_ms = bench_ms(lambda: run_swa(512), warmup=5, iters=15)

        qkv = torch.randn(batch_size, seq_len, 3 * heads * dh, device=dev, dtype=torch.bfloat16, requires_grad=True)
        ab = torch.randn(batch_size, seq_len, 2 * heads, device=dev, dtype=torch.bfloat16, requires_grad=True)
        a_log = torch.zeros(heads, device=dev, dtype=torch.float32, requires_grad=True)
        dt_b = torch.zeros(heads, device=dev, dtype=torch.float32, requires_grad=True)
        do_g = torch.randn(batch_size, seq_len, heads, dh, device=dev, dtype=torch.bfloat16)

        def run_gdn(fn):
            for t in (qkv, ab, a_log, dt_b):
                t.grad = None
            out = fn(qkv, ab, a_log, dt_b, heads)
            out.backward(do_g)

        rec_ms = bench_ms(lambda: run_gdn(gated_delta_recurrent), warmup=5, iters=15)
        tc_ms = bench_ms(lambda: run_gdn(gated_delta_chunk_tc), warmup=5, iters=15)

        m_ggws = patch_model(models.build("GGWS", 384, 6, 7_500_000, swa_window=8192, vocab=256))
        m_ggws_w512 = patch_model(models.build("GGWS", 384, 6, 7_500_000, swa_window=512, vocab=256))
        m_gges = models.build("wsn", 384, 6, 7_500_000, swa_window=8192, vocab=256)
        for blk in m_gges.blocks:
            if isinstance(blk.mix, ledger.LedgerAttention) and hasattr(blk.mix, "ab"):
                blk.mix.ab = ledger.ConstantLerp(blk.mix.ab, blk.mix.heads, 0.35)
        m_gges = patch_model(m_gges)
        m_tttt = models.build("transformer", 384, 6, 7_500_000, vocab=256)
        ggws_ms, ggws_tps, ggws_mib = bench_graph_step(m_ggws, batch_size, seq_len, dev)
        ggws512_ms, ggws512_tps, ggws512_mib = bench_graph_step(m_ggws_w512, batch_size, seq_len, dev)
        gges_ms, gges_tps, gges_mib = bench_graph_step(m_gges, batch_size, seq_len, dev)
        tttt_ms, tttt_tps, tttt_mib = bench_graph_step(m_tttt, batch_size, seq_len, dev)

        rec = {
            "kind": "macro_4blk",
            "B": batch_size,
            "L": seq_len,
            "flash_ledger_e_ms": round(fl_ms, 2),
            "flash_ledger_w_ms": round(fl_ow_ms, 2),
            "flash_swa_global_ms": round(swa_global_ms, 2),
            "flash_swa_w512_ms": round(swa_512_ms, 2),
            "gdn_recurrent_ms": round(rec_ms, 2),
            "gdn_chunk_tc_ms": round(tc_ms, 2),
            "ggws_step_ms": ggws_ms,
            "ggws_tok_s": ggws_tps,
            "ggws_mib": ggws_mib,
            "ggws_w512_step_ms": ggws512_ms,
            "ggws_w512_tok_s": ggws512_tps,
            "ggws_w512_mib": ggws512_mib,
            "gges_step_ms": gges_ms,
            "gges_tok_s": gges_tps,
            "gges_mib": gges_mib,
            "tttt_step_ms": tttt_ms,
            "tttt_tok_s": tttt_tps,
            "tttt_mib": tttt_mib,
            "ratio_ggws_to_tttt": round(ggws_ms / tttt_ms, 3),
            "ratio_gges_to_tttt": round(gges_ms / tttt_ms, 3),
        }
        records.append(rec)
        print(json.dumps(rec), flush=True)

    for scale in ("15m", "30m"):
        for arch in ("wsn", "hybrid", "transformer"):
            m, _ = build_scaled_model(scale, arch, damp=0.35, use_cuda_kernels=True)
            ms, tps, mib = bench_graph_step(m, 8, 512, dev)
            rec = {
                "kind": "full_scale_step",
                "scale": scale,
                "arch": arch,
                "B": 8,
                "L": 512,
                "step_ms": ms,
                "tok_s": tps,
                "peak_mib": mib,
            }
            records.append(rec)
            print(json.dumps(rec), flush=True)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf8") as f:
            for r in records:
                f.write(json.dumps(r, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
