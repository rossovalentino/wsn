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


def plot_bpe_150m(out_dir: Path) -> Path:
    rows = load_jsonl(ROOT / "results" / "scaling" / "bpe_150m.jsonl")
    by_arch = {r["arch"]: r for r in rows}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=220)

    series = (
        ("wsn", "WSN (GGWSx4 + GGES)", "o", "-"),
        ("hybrid", "Hybrid (GGGHx5)", "s", "--"),
        ("transformer", "RoPE Transformer (TTTTx5)", "^", "-."),
    )

    # Panel 1: Validation NLL vs Tokens (from 262M to 1.50B tokens)
    ax1.axvspan(1.35, 1.505, color="#F1F5F9", alpha=0.9, zorder=0, label="WSD cooldown (10%)")
    for arch, label, marker, ls in series:
        r = by_arch[arch]
        pts = [p for p in r["val_curve"] if p[1] >= 250.0]
        xs = [p[1] / 1000.0 for p in pts]
        ys = [p[3] for p in pts]
        ax1.plot(xs, ys, color=COLORS[arch], marker=marker, linestyle=ls, linewidth=2.0, markersize=4.8, label=label)
        dy = -6 if arch == "wsn" else (5 if arch == "hybrid" else 2)
        ax1.annotate(
            f"{ys[-1]:.3f}",
            (xs[-1], ys[-1]),
            xytext=(5, dy),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=8.0,
            color=COLORS[arch],
            fontweight="bold" if arch == "wsn" else "normal",
        )
    ax1.set_xlim(0.22, 1.69)
    ax1.set_ylim(3.02, 4.35)
    ax1.set_xlabel("Training Tokens (Billions)")
    ax1.set_ylabel("Validation NLL at L=2048 (lower is better)")
    ax1.set_title("150M FineWeb-Edu: Loss vs. Tokens")
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel 2: Validation NLL vs Wall-Clock Time (RTX 4090)
    for arch, label, marker, ls in series:
        r = by_arch[arch]
        pts = [p for p in r["val_curve"] if p[1] >= 250.0]
        xs = [p[2] / 3600.0 for p in pts]
        ys = [p[3] for p in pts]
        short_lbl = {
            "wsn": "WSN (39.3k tok/s)",
            "hybrid": "Hybrid (40.9k tok/s)",
            "transformer": "Transformer (47.1k tok/s)",
        }[arch]
        ax2.plot(xs, ys, color=COLORS[arch], marker=marker, linestyle=ls, linewidth=2.0, markersize=4.8, label=short_lbl)
        if arch == "wsn":
            dx, dy, ha = 5, -3, "left"
        elif arch == "hybrid":
            dx, dy, ha = -6, -13, "center"
        else:
            dx, dy, ha = -6, -13, "center"
        ax2.annotate(
            f"{ys[-1]:.3f}",
            (xs[-1], ys[-1]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8.0,
            color=COLORS[arch],
            fontweight="bold" if arch == "wsn" else "normal",
        )
    ax2.set_xlim(1.3, 11.9)
    ax2.set_ylim(3.02, 4.35)
    ax2.set_xlabel("RTX 4090 Wall-Clock Time (Hours)")
    ax2.set_ylabel("Validation NLL at L=2048 (lower is better)")
    ax2.set_title("150M FineWeb-Edu: Loss vs. Wall-Clock")
    ax2.legend(loc="upper right", fontsize=8.0)

    # Panel 3: Zero-shot Length Extrapolation (2K / 4K / 8K) with WSN vs Hybrid zoomed inset
    lens = [2048, 4096, 8192]
    x_pos = np.arange(len(lens))
    for arch, label, marker, ls in series:
        r = by_arch[arch]
        ys = [r[f"val_nll_L{l}"] for l in lens]
        ax3.plot(x_pos, ys, color=COLORS[arch], marker=marker, linestyle=ls, linewidth=2.1, markersize=6, label=label)
        if arch == "transformer":
            for xi, yi in zip(x_pos, ys):
                dx, dy = (-12, 10) if xi == 1 else (0, 10)
                ax3.annotate(
                    f"{yi:.2f}",
                    (xi, yi),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8.1,
                    color=COLORS[arch],
                )
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(["2048\n(1x)", "4096\n(2x)", "8192\n(4x)"])
    ax3.set_xlim(-0.18, 2.25)
    ax3.set_ylim(2.96, 5.38)
    ax3.set_xlabel("Evaluation Context Length")
    ax3.set_ylabel("Validation NLL (lower is better)")
    ax3.set_title("150M Zero-Shot Extrapolation")
    ax3.legend(loc="upper left", fontsize=7.8)

    # Zoomed inset in the clean bottom-right triangle showing WSN vs Hybrid divergence (2K -> 8K)
    axins = ax3.inset_axes([0.55, 0.14, 0.43, 0.30])
    axins.set_facecolor("#FFFFFF")
    for arch, _, marker, ls in series[:2]:
        r = by_arch[arch]
        ys = [r[f"val_nll_L{l}"] for l in lens]
        axins.plot(x_pos, ys, color=COLORS[arch], marker=marker, linestyle=ls, linewidth=1.8, markersize=4.5)
        for xi, yi in zip(x_pos, ys):
            dy = -9 if arch == "wsn" else 8
            axins.annotate(
                f"{yi:.3f}",
                (xi, yi),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                fontsize=6.7,
                color=COLORS[arch],
                fontweight="bold" if arch == "wsn" else "normal",
            )
    axins.set_xticks(x_pos)
    axins.set_xticklabels(["2K", "4K", "8K"], fontsize=7.2)
    axins.set_xlim(-0.32, 2.32)
    axins.set_ylim(3.048, 3.142)
    axins.tick_params(axis="y", labelsize=6.8)
    axins.grid(True, axis="y", linestyle="--", linewidth=0.6, color="#E2E8F0")
    axins.set_title("Zoom: WSN vs. Hybrid", fontsize=7.6, fontweight="bold", pad=2)

    fig.tight_layout()
    out_path = out_dir / "bpe_150m.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "assets")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_style()
    for fn in (plot_extrapolation_and_kernels, plot_bpe_150m):
        path = fn(args.out_dir)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
