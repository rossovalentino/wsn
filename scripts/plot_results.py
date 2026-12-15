"""Generate summary plots from benchmark JSONL logs under results/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

COLORS = {
    "wsn": "#1D4ED8",
    "wsn_w512": "#0D9488",
    "hybrid": "#D97706",
    "transformer": "#DC2626",
}


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.75,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.96,
            "legend.fontsize": 8.6,
        }
    )


def plot_extrapolation_and_kernels(out_dir: Path) -> Path:
    s3_rows = load_jsonl(ROOT / "results" / "scaling" / "scaling_3m.jsonl")
    s3 = {r["arch"]: r for r in s3_rows}
    k_rows = load_jsonl(ROOT / "results" / "benchmarks" / "kernels.jsonl")
    macros = [r for r in k_rows if r["kind"] == "macro_4blk"]
    full = [r for r in k_rows if r["kind"] == "full_scale_step"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=220)

    # Panel 1: 3.58M context extrapolation
    lens = [512, 1024, 2048]
    x_pos = np.arange(len(lens))
    for arch, label, marker, ls in (
        ("wsn", "WSN", "o", "-"),
        ("hybrid", "Hybrid (GGGH)", "s", "--"),
        ("transformer", "RoPE Transformer", "^", "-."),
    ):
        if arch not in s3:
            continue
        ys = [s3[arch][f"disjoint_bpb_L{l}"] for l in lens]
        ax1.plot(x_pos, ys, color=COLORS[arch], marker=marker, linestyle=ls, linewidth=2.1, markersize=6, label=label)
        for xi, yi in zip(x_pos, ys):
            if arch == "wsn":
                dx, dy = 0, -14
            elif arch == "hybrid" and xi == 0:
                dx, dy = 18, 4
            else:
                dx, dy = 0, 11
            ax1.annotate(
                f"{yi:.3f}",
                (xi, yi),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                va="center",
                fontsize=8.2,
                color=COLORS[arch],
                fontweight="bold" if arch == "wsn" else "normal",
            )
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["512\n(1x)", "1024\n(2x)", "2048\n(4x)"])
    ax1.set_ylim(0.80, 3.08)
    ax1.set_ylabel("Test Bits-per-Byte (lower is better)")
    ax1.set_xlabel("Evaluation Context Length")
    ax1.set_title("3.58M Code LM Extrapolation")
    ax1.legend(loc="upper left")

    # Panel 2: 4-block macro CUDA step latency vs context length
    ctx_labels = [f"{r['B']}x{r['L']}" for r in macros]
    xm = np.arange(len(macros))
    w = 0.25
    ax2.bar(xm - w, [r["ggws_step_ms"] for r in macros], width=w, color=COLORS["wsn"], label="WSN GGWS (W=8192)")
    ax2.bar(xm, [r["ggws_w512_step_ms"] for r in macros], width=w, color=COLORS["wsn_w512"], label="WSN GGWS (W=512)")
    ax2.bar(xm + w, [r["tttt_step_ms"] for r in macros], width=w, color=COLORS["transformer"], label="Transformer (FlashAttn-2)")
    for xi, r in zip(xm, macros):
        ax2.text(xi - w, r["ggws_step_ms"] + 0.8, f"{r['ggws_step_ms']:.1f}", ha="center", fontsize=7.3)
        ax2.text(xi, r["ggws_w512_step_ms"] + 0.8, f"{r['ggws_w512_step_ms']:.1f}", ha="center", fontsize=7.3)
        ax2.text(xi + w, r["tttt_step_ms"] + 0.8, f"{r['tttt_step_ms']:.1f}", ha="center", fontsize=7.3)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(ctx_labels)
    ax2.set_ylim(0, 43.0)
    ax2.set_ylabel("Step Time (ms, fwd + bwd)")
    ax2.set_xlabel("Micro-Batch x Context Length (4,096 tok/step)")
    ax2.set_title("4-Block CUDA Step Latency (d=384, H=6)")
    ax2.legend(loc="upper left")

    # Panel 3: Full-model 15M & 30M training throughput (B=8, L=512)
    scales = ["15m", "30m"]
    xs = np.arange(len(scales))
    full_map = {(r["scale"], r["arch"]): r["tok_s"] / 1000.0 for r in full}
    for i, (arch, label) in enumerate((("wsn", "WSN"), ("hybrid", "Hybrid (GGGH)"), ("transformer", "Transformer"))):
        vals = [full_map[(sc, arch)] for sc in scales]
        bars = ax3.bar(xs + (i - 1) * w, vals, width=w, color=COLORS[arch], label=label)
        for b, v in zip(bars, vals):
            ax3.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}k", ha="center", fontsize=8.0)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(["15M (8 blk)", "30M (12 blk)"])
    ax3.set_ylim(0, 148.0)
    ax3.set_ylabel("Throughput (k tok/s, B=8, L=512)")
    ax3.set_xlabel("Model Scale")
    ax3.set_title("Full-Model CUDA-Graph Throughput")
    ax3.legend(loc="upper right")

    fig.tight_layout()
    out_path = out_dir / "wsn_benchmarks.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    path = plot_extrapolation_and_kernels(args.out_dir)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
