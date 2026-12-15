"""Evaluate a saved scaling checkpoint on disjoint LM windows, ablations, and decode."""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_scaling import (
    SCALES,
    build_scaled_model,
    eval_decode_and_eviction,
    eval_disjoint_bpb,
    eval_ledger_ablations,
)
from wsn.data import CodeLM, default_code_roots


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--scale", choices=sorted(SCALES), default=None)
    p.add_argument("--arch", choices=["wsn", "transformer", "hybrid"], default=None)
    p.add_argument("--damp", type=float, default=0.35)
    p.add_argument("--swa-window", type=int, default=8192)
    p.add_argument("--skip-decode", action="store_true")
    p.add_argument("--skip-ablations", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    scale = args.scale or ckpt.get("scale")
    arch = args.arch or ckpt.get("arch")
    if scale is None or arch is None:
        raise ValueError("Provide --scale and --arch when checkpoint metadata omits them")

    state = ckpt["weights"] if "weights" in ckpt else ckpt
    has_damp = any(".ab.projection." in k for k in state)
    model, layout = build_scaled_model(
        scale, arch, damp=(args.damp if has_damp else 1.0), swa_window=args.swa_window, use_cuda_kernels=(dev.type == "cuda")
    )
    model.load_state_dict(state)
    model = model.to(dev).eval()

    ds = CodeLM(default_code_roots())
    bpb_512, n_512 = eval_disjoint_bpb(model, ds, 512, dev, batch_size=8)
    bpb_1024, n_1024 = eval_disjoint_bpb(model, ds, 1024, dev, max_windows=512, batch_size=4)
    bpb_2048, n_2048 = eval_disjoint_bpb(model, ds, 2048, dev, max_windows=256, batch_size=2)

    rec = {
        "checkpoint": args.checkpoint.name,
        "scale": scale,
        "arch": arch,
        "layout": layout,
        "disjoint_bpb_L512": round(bpb_512, 5),
        "n_win_L512": n_512,
        "disjoint_bpb_L1024": round(bpb_1024, 5),
        "n_win_L1024": n_1024,
        "disjoint_bpb_L2048": round(bpb_2048, 5),
        "n_win_L2048": n_2048,
    }
    if arch == "wsn" and not args.skip_ablations and dev.type == "cuda":
        rec.update(eval_ledger_ablations(model, ds, dev, batch_size=8))
    if not args.skip_decode and dev.type == "cuda":
        rec.update(eval_decode_and_eviction(model, ds, arch, dev))

    print(json.dumps(rec, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf8") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
