"""CUDA-graphed autoregressive decode throughput and Ledger KV eviction benchmark."""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_scaling import SCALES, build_scaled_model
from wsn.data import CodeLM, default_code_roots
from wsn.kernels import FastDecodeCache


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scale", choices=sorted(SCALES), default="15m")
    p.add_argument("--arch", choices=["wsn", "hybrid", "transformer"], default="wsn")
    p.add_argument("--swa-window", type=int, default=8192)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--lengths", nargs="+", type=int, default=[512, 2048])
    p.add_argument("--batches", nargs="+", type=int, default=[1, 8])
    p.add_argument("--tau", type=float, default=1e-2)
    args = p.parse_args()

    dev = torch.device("cuda")
    model, layout = build_scaled_model(
        args.scale, args.arch, damp=0.35, swa_window=args.swa_window, use_cuda_kernels=True
    )
    if args.checkpoint is not None:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["weights"] if "weights" in ckpt else ckpt)
    model = model.to(dev).eval()

    max_l = max(args.lengths)
    ds = CodeLM(default_code_roots())
    code_seq = torch.from_numpy(ds.test[:max_l].astype(np.int64)).to(dev)

    taus = [0.0, args.tau] if args.arch == "wsn" and args.tau > 0 else [0.0]
    for batch_size in args.batches:
        seq_b = code_seq.unsqueeze(0).expand(batch_size, -1).contiguous()
        for seq_len in args.lengths:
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
                rec = {
                    "scale": args.scale,
                    "arch": args.arch,
                    "layout": layout,
                    "B": batch_size,
                    "L": seq_len,
                    "tau": tau,
                    "tok_per_s": round((batch_size * seq_len) / dt_s, 1),
                    "ledger_retention": round(dec.live_ledger_retention(), 4),
                }
                print(json.dumps(rec), flush=True)
                del dec
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
