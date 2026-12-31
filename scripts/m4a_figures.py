#!/usr/bin/env python3
"""Draw Figure 10 from released measurements. No data preparation or training."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

os.environ["SOURCE_DATE_EPOCH"] = "1798675200"

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/m4a"
STEM = "fig10_m4a_sparse_scaling"
INK, SUB, GRID = "#142f38", "#445d68", "#d7e2e2"
GREEN, BLUE, RUST = "#006856", "#365d99", "#b44e21"
LIGHT = "#def1e8"
MIB = 2**20
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9.4, "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8, "xtick.color": SUB, "ytick.color": SUB,
    "text.color": INK, "axes.labelcolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": GRID,
    "legend.frameon": True, "legend.facecolor": "white", "legend.framealpha": 1.,
    "legend.edgecolor": "none", "legend.fontsize": 8.5, "legend.handlelength": 1.7,
    "legend.borderaxespad": .2, "legend.labelspacing": .38, "legend.handletextpad": .6,
    "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": "smfvi-m4a-figure8",
    "savefig.facecolor": "white", "lines.solid_capstyle": "round",
}


def rule(fig, y, color=GRID):
    fig.add_artist(Line2D([.04, .96], [y, y], transform=fig.transFigure,
                          linewidth=1., color=color, zorder=-1))


def panel(fig, n, title, note):
    top = .781 if n < 3 else .418
    x = (.039, .359, .679)[n % 3]
    fig.text(x, top, "ABCDEF"[n], weight="bold", size=13, color=GREEN)
    fig.text(x + .022, top, title, weight="bold", size=11.6)
    fig.text(x, top - .025, note, size=8.9, color=SUB)
    ax = fig.add_axes((x + .047, top - .283, .232, .229))
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.yaxis.labelpad = 5
    ax.xaxis.labelpad = 5
    return ax


def series(ax, x, y, label, color, marker, *, low=None, high=None):
    ax.plot(x, y, marker=marker, lw=1.8, color=color, mec="white", mew=.65,
            markersize=5.8, label=label, zorder=3)
    if low is not None:
        ax.fill_between(x, low, high, color=color, alpha=.14, linewidth=0)


def time_plot(fig, data):
    ax = panel(fig, 0, "Wall time by graph size", "Five seeds per size, medians and interquartile ranges")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for key, label, color, marker in (("total", "All five stages", INK, "s"),
                                      ("core", "Build + heat", BLUE, "^"),
                                      ("heat", "Heat only", GREEN, "o")):
        m = key + "_wall_s"
        series(ax, data.spots, data[m], label, color, marker, low=data[m + "_p25"], high=data[m + "_p75"])
    ax.set_xticks([1000, 2500, 5000, 10000, 25000, 50000, 100000],
                  ["1", "2.5", "5", "10", "25", "50", "100"])
    ax.set_xlabel("Spots (thousands, log scale)")
    ax.set_ylabel("Wall time (s, log scale)")
    ax.set_yticks([.01, .1, 1., 10.], ["0.01", "0.1", "1", "10"])
    ax.set_xlim(870, 115000)
    ax.set_ylim(min(.007, data.heat_wall_s_p25.min() * .75), max(20., 1.3 * data.total_wall_s_p75.max()))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper left")


def memory_plot(fig, data):
    ax = panel(fig, 1, "Process memory", "Peak resident memory includes Python, Torch and inputs")
    x = data.spots / 1000
    for key, label, color, marker in (("peak_rss", "All five stages", INK, "s"),
                                      ("core_peak", "Through heat", BLUE, "^"),
                                      ("baseline_hwm", "After warm-up + inputs", RUST, "o")):
        series(ax, x, data[key + "_mib"], label, color, marker)
    ax.set_ylim(0, data.peak_rss_mib.max() * 1.18)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Spots (thousands)")
    ax.set_ylabel("High-water mark (MiB)")
    ax.legend(loc="lower right")


def graph_plot(fig, data):
    ax = panel(fig, 2, "Graph storage", "Float64 weights and degrees, int32 column and row indices")
    x = data.spots / 1000
    # CSR entries and degree vector, allowing up to one isolated self-loop per row.
    bound = (12 * (2 * data.k + 1) * data.spots + 12 * data.spots + 4) / MIB
    ax.plot(x, bound, ls=(0, (4, 3)), color=SUB, linewidth=1.4, label="2Nk + N entry bound")
    series(ax, x, data.graph_bytes / MIB, "Measured storage", GREEN, "o")
    ax.set_ylabel("CSR + degrees (MiB)")
    ax.set_xlabel("Spots (thousands)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(0, max(bound) * 1.08)
    ax.annotate(f"{data.graph_bytes.iloc[-1] / MIB:.2f} MiB",
                xy=(100, data.graph_bytes.iloc[-1]/MIB), xytext=(100, 12.5),
                ha="right", color=GREEN, weight="bold", fontsize=9.3,
                arrowprops=dict(arrowstyle="-", color=GREEN, lw=.8, shrinkB=5, relpos=(.94, 1)))
    ax.legend(loc="upper left")


def width_plot(fig, data):
    ax = panel(fig, 3, "Cost by neighborhood size", "25,000 spots at each k, including the k = 20 run above")
    for key, label, color, marker in (("core", "Build + heat", BLUE, "^"),
                                      ("heat", "Heat only", GREEN, "o")):
        y = key + "_wall_s"
        series(ax, data.k, data[y], label, color, marker, low=data[y + "_p25"], high=data[y + "_p75"])
    ax.set_xticks(data.k)
    ax.set_ylim(0, data.core_wall_s_p75.max() * 1.15)
    ax.set_ylabel("Wall time (s)")
    ax.set_xlabel("Directed neighbors per spot (k)")
    ax.legend(loc="upper left")


def accuracy_plot(fig):
    ax = panel(fig, 4, "Heat approximation error", "Worst relative error across five graphs per diffusion time")
    conv = pd.read_csv(DATA / "convergence.csv", float_precision="round_trip")
    ax.set_yscale("log")
    ax.axhline(1e-10, linestyle=(0, (4, 3)), linewidth=1.2, color=SUB)
    ax.text(31.8, 2.3e-10, "10⁻¹⁰", ha="right", va="bottom", color=SUB, fontsize=8.4)
    for t, color, marker in ((.5, BLUE, "o"), (2., GREEN, "s"), (8., RUST, "^")):
        y = conv[conv.time == t].groupby("order").relative_fro.max()
        series(ax, y.index, y, f"t = {t:g}", color, marker)
    ax.set_ylabel("Relative Frobenius error")
    ax.set_xlabel("Chebyshev polynomial degree")
    ax.set_xticks(sorted(conv.order.unique()))
    ax.set_ylim(1e-16, 2)
    ax.set_yticks([1, 1e-4, 1e-8, 1e-12, 1e-16])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.legend(loc="upper right")


def guardrail_plot(fig):
    ax = panel(fig, 5, "Four-organ preservation", "M1 settings, five seeds per model. Points can overlap.")
    df = pd.read_csv(DATA / "integration_runs.csv")
    human = df[df.dataset == "HumanCITE"]
    ax.add_patch(Rectangle((90, 85), 20, 25, fc=LIGHT, ec="none", zorder=0))
    for setting, color, mark, name, label_at in (
        ("SMFVI_GF", GREEN, "o", "Canonical GF", (77, 99)),
        ("M1_C1_latent", BLUE, "s", "M1 latent", (75, 58)),
        ("SMFVI_GF_GlobalHSIC_0.35", RUST, "^", "Global HSIC", (77, 14)),
    ):
        rows = human[human.model == setting]
        assert len(rows) == 5
        x, y = 100 * rows.bio_retention, 100 * rows.organ_marker_r2_retention
        ax.scatter(x, y, s=30, c=color, edgecolor="white", linewidths=.7, marker=mark, alpha=.9, zorder=5)
        ax.annotate(f"{name}  {rows.guardrail_pass.sum()}/5", xy=(x.mean(), y.mean()),
                    xytext=label_at, textcoords="data", ha="center", fontsize=8.9,
                    arrowprops=dict(arrowstyle="-", color=color, shrinkB=9, lw=.8),
                    bbox=dict(boxstyle="square,pad=.15", facecolor="white", edgecolor="none"),
                    color=color, weight="bold")
    ax.axvline(90, color=SUB, linestyle=(0, (3, 3)), lw=1.)
    ax.axhline(85, color=SUB, linestyle=(0, (3, 3)), lw=1.)
    ax.set_ylim(-4, 110)
    ax.set_xlim(60, 110)
    ax.set_xticks([60, 70, 80, 90, 100, 110])
    ax.set_yticks([0, 25, 50, 75, 85, 100])
    ax.set_xlabel("Shared biology retained (%)")
    ax.set_ylabel("Organ marker R² retained (%)")


def figure():
    import json
    with (DATA / "environment.json").open() as f:
        env = json.load(f)
    all_rows = pd.read_csv(DATA / "scaling_summary.csv")
    data = all_rows[all_rows.k == env["k"]].sort_values("spots")
    widths = all_rows[all_rows.spots == env["k_sweep_at"]].sort_values("k")
    assert data.spots.tolist() == env["sizes"] and widths.k.tolist() == env["k_sweep"]
    assert len(data) == 8 and len(widths) == 4 and all_rows.runs.eq(5).all()
    fig = plt.figure(figsize=(14.1, 9.6), facecolor="white")
    fig.text(.04, .958, "SMFVI-GF     /     FIGURE 10     ·     M4a", color=GREEN, size=9.5, weight="bold")
    fig.text(.96, .958, "SPARSE DIFFUSION    /    INTEGRATION", color=SUB, size=9, ha="right")
    rule(fig, .942, INK)
    fig.text(.04, .888, "Sparse diffusion to 100,000 spots and cross-organ preservation",
             size=21.5, fontfamily="DejaVu Serif")
    fig.text(.04, .849, f"{env['cpu']}   ·   One CPU thread   ·   Jittered 2D grids   ·   "
             "20 neighbors unless varied   ·   24 channels   ·   Degree 24 at t = 2 for timing",
             size=10.6, color=SUB)
    time_plot(fig, data)
    memory_plot(fig, data)
    graph_plot(fig, data)
    width_plot(fig, widths)
    accuracy_plot(fig)
    guardrail_plot(fig)
    rule(fig, .065)
    fig.text(.04, .039, "A–D    Each worker builds the graph, applies heat, runs a fixed-weight GF forward pass, "
             "estimates nine return probabilities and checks the gradient. Timings exclude startup and training.",
             color=SUB, size=8.85)
    fig.text(.04, .017, "E    The reference is a dense matrix exponential on 64–512 spots.     "
             "F    Retention uses unintegrated PCA as the reference. The shaded area requires ≥90% biology and ≥85% marker R².",
             color=SUB, size=8.85)
    return fig


def export(folder, preview=None):
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = figure()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for label in fig.texts:
            box = label.get_window_extent(renderer)
            if box.xmin < 0 or box.xmax > fig.bbox.width or box.ymin < 0 or box.ymax > fig.bbox.height:
                raise ValueError(f"Out-of-frame label {label.get_text()}")
        metadata = {"Title": "SMFVI-GF Figure 10. Coupled diffusion and C1 preservation"}
        for ext in ("pdf", "svg", "png"):
            path = folder / f"{STEM}.{ext}"
            fig.savefig(path, dpi=300, metadata=metadata, format=ext)
            if ext == "svg":
                source = "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
                source = source.replace("font-family: 'DejaVu Sans'", "font-family: 'DejaVu Sans', Arial, sans-serif")
                source = source.replace("font-family: 'DejaVu Serif'", "font-family: 'DejaVu Serif', Georgia, serif")
                path.write_text(source)
        if preview:
            fig.savefig(preview, dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/figures")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    export(args.output, args.preview)
