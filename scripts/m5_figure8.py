#!/usr/bin/env python3
"""Draw M5 Figure 8 from the released empirical and synthetic measurements."""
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
import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, NullLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.fit import DEPTH, GF, MOSAIC, NO_GRAPH, RIDGE

STEM = "fig8_m5_identifiability_resolution"
INK, MUTED, GRID = "#102e3b", "#425e6a", "#d4e0e3"
TEAL, BLUE, OCHRE, GRAY = "#006c62", "#2f56a3", "#ac491e", "#556979"
LIGHT, MID = "#e8eef2", "#8bd4c1"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9.3, "axes.labelsize": 9.7,
    "axes.labelcolor": INK, "text.color": INK, "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.left": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRID, "axes.labelpad": 5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 8.5, "legend.handlelength": 1.4,
    "legend.handletextpad": .42, "legend.columnspacing": 1.05, "legend.borderpad": 0,
    "svg.fonttype": "none", "pdf.fonttype": 42, "svg.hashsalt": STEM,
    "lines.solid_capstyle": "round", "savefig.facecolor": "white",
}
LEFT = (.04, .355, .67)
NORM = colors.Normalize(-1.5, 1.5, clip=True)
CMAP = matplotlib.colormaps["viridis"]


def rule(fig, y):
    fig.add_artist(Line2D([.04, .96], [y, y], transform=fig.transFigure, color=GRID, lw=.95))


def header(fig, index, title, subtitle):
    x, top = LEFT[index % 3], (.851, .566, .281)[index // 3]
    fig.text(x, top, "ABCDEFGHI"[index], size=13, weight="bold", color=TEAL)
    fig.text(x + .024, top, title, size=11.8, weight="bold")
    fig.text(x, top - .021, subtitle, size=8.9, color=MUTED)
    return x, top


def axes(fig, index, title, subtitle, xlabel, ylabel):
    x, top = header(fig, index, title, subtitle)
    ax = fig.add_axes([x + .048, top - .176, .234, .131])
    ax.grid(axis="y", lw=.6, color=GRID)
    ax.tick_params(axis="both", length=0, pad=4)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    return ax


def legend(fig, ax, index, handles=None):
    opts = dict(handles=handles) if handles else {}
    if not handles:
        opts["handles"], opts["labels"] = ax.get_legend_handles_labels()
    fig.legend(**opts, loc="center", ncol=len(opts["handles"]),
               bbox_to_anchor=(LEFT[index % 3] + .144, (.608, .323)[index // 3]))


def logticks(ax, keys):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(keys, [str(i) for i in keys])
    ax.set_xlim(keys[0] / 1.17, keys[-1] * 1.17)


def line(ax, x, y, label, color, marker, **kwargs):
    ax.plot(x, y, color=color, marker=marker, label=label, lw=1.85,
            markersize=6.1, mew=.72, mec="white", clip_on=False, **kwargs)


def boundary(fig, data):
    ax = axes(fig, 0, "Threshold at q² − 1", "One mean, then single or repeated contrasts",
              "Extra scalar measurements", "Block side, q")
    grid = data[(data.noise == .05) & (data.seed == 101)]
    mask = [grid[grid.family == name].pivot(index="factor", columns="overlap",
                                            values="identifiable").to_numpy(dtype=int)
            for name in ("independent", "duplicated")]
    if (mask[1] > mask[0]).any():
        raise ValueError("Inconsistent ordering of the two panels")
    ax.grid(False)
    for i, row in enumerate(mask[0] + mask[1]):
        for state, color in enumerate((LIGHT, MID, TEAL)):
            cells = np.flatnonzero(row == state)
            if len(cells):
                if cells[-1] - cells[0] + 1 != len(cells):
                    raise ValueError("Unexpected non-monotone region")
                ax.add_patch(Rectangle((cells[0]-.5, i+.5), len(cells), 1,
                                       facecolor=color, edgecolor="none"))
    ax.set(xlim=(-.5, 64.5), ylim=(.5, 8.5))
    ax.set_xticks([0, 16, 32, 48, 64])
    ax.set_yticks(range(1, 9))
    ax.tick_params(axis="y", labelsize=8.1)
    for y in np.arange(1.5, 8, 1):
        ax.axhline(y, color="white", lw=.7)
    legend(fig, ax, 0, [Patch(facecolor=c, label=s) for c, s in (
        (LIGHT, "Neither"), (MID, "Single only"), (TEAL, "Both"))])


def program(fig, grid, reality):
    ax = axes(fig, 1, "Real gene loadings", "32 source programs across 75 nested panels",
              "Shared genes", "Fraction of panels")
    view = grid[grid.programs == 32].groupby("width")[["identifiable", "operator_pass"]].mean()
    real = reality[reality.programs == 32].copy()
    real["joint"] = real.operator_pass & real.feasible
    passed = real.groupby("width").joint.mean()
    for flag, name, color in (("identifiable", "Exact", TEAL), ("operator_pass", "Bound ≤ 0.25", BLUE)):
        ax.step(view.index, view[flag], where="post", color=color, label=name, lw=1.9)
    ax.scatter(passed.index, passed, marker="D", s=27, color=OCHRE,
               edgecolors="white", lw=.6, label="+ Data fit", zorder=4)
    logticks(ax, [8, 16, 32, 64, 128, 256])
    ax.set_ylim(-.06, 1.06)
    ax.set_yticks([0, .25, .5, .75, 1.])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    legend(fig, ax, 1)


def physical(fig, data):
    ax = axes(fig, 2, "Simulated fine detail", "SMFVI-GF at 12 and 16 µm, both exposures",
              "Shared genes", "Fine Pearson r")
    d = data[(data.method == GF) & data.pitch.isin([12, 16])]
    for condition, name, color, marker in (("shared", "All programs", TEAL, "o"),
                                            ("blind", "Four invisible", OCHRE, "s")):
        v = d[d.condition == condition].groupby(["seed", "overlap"]).fine_r.mean().unstack()
        mean, se = v.mean(), v.sem()
        ax.fill_between(v.columns, mean-se, mean+se, color=color, alpha=.16, linewidth=0)
        line(ax, v.columns, mean, name, color, marker)
    logticks(ax, [4, 8, 16, 32, 64])
    legend(fig, ax, 2)


def transfer(fig, df):
    ax = axes(fig, 3, "Cross-assay transfer", "48 hidden genes per panel, six specimens",
              "Shared genes", "Pearson r")
    for method, label, color, marker in ((GF, "SMFVI-GF", TEAL, "o"),
                                          (NO_GRAPH, "No graph", "#8a4385", "D"),
                                          (RIDGE, "Ridge", BLUE, "s"),
                                          (DEPTH, "Depth", GRAY, "^")):
        values = df[(df.study == "cross") & (df.method == method)].sort_values("width")
        line(ax, values.width, values.r, label, color, marker,
             linestyle="--" if method == NO_GRAPH else "-")
    logticks(ax, [16, 32, 64, 128, 256])
    ax.set_ylim(bottom=min(0., ax.get_ylim()[0]))
    legend(fig, ax, 3)


def endpoints(fig, df):
    ax = axes(fig, 4, "Local and global scores", "256 shared genes, 95% specimen intervals",
              "Evaluation scale", "Pearson r")
    fields = ["r", "partial_r", "within_r", "fine_r"]
    compare = df[(df.study == "cross") & (df.width == 256)].set_index("method")
    for j, (method, label, color, marker) in enumerate(((GF, "SMFVI-GF", TEAL, "o"),
                                                        (RIDGE, "Ridge", BLUE, "s"),
                                                        (MOSAIC, "SpaMosaic", OCHRE, "D"))):
        values = compare.loc[method]
        y = np.array([values[k] for k in fields])
        spread = [y - [values[k + "_lo"] for k in fields],
                  [values[k + "_hi"] for k in fields] - y]
        ax.errorbar(np.arange(4) + (j-1) * .21, y, yerr=spread, color=color,
                    marker=marker, lw=0, elinewidth=1.25, markersize=5.7, mew=.65, mec="white",
                    capsize=0, label=label)
    ax.set_xticks(range(4), ["Raw", "Partial", "Local", "Fine"])
    ax.set_xlim(-.5, 3.5)
    ax.set_ylim(bottom=min(0., ax.get_ylim()[0]))
    legend(fig, ax, 4)


def control(fig, df):
    ax = axes(fig, 5, "Guarded tissue folds", "SMFVI-GF on three tissues, five folds each",
              "Source block side", "Pearson r")
    values = df[(df.study == "coarsen") & (df.method == GF)].sort_values("factor")
    for metric, label, color, marker in (("r", "Raw", TEAL, "o"), ("within_r", "Local", BLUE, "s"),
                                          ("partial_r", "Partial", OCHRE, "D")):
        line(ax, values.factor, values[metric], label, color, marker)
    ax.set_xticks([2, 3, 4], ["2×", "3×", "4×"])
    ax.set_xlim(1.84, 4.16)
    ax.set_ylim(bottom=min(0., ax.get_ylim()[0]))
    legend(fig, ax, 5)


def selected_neighborhood(item):
    """Choose a local field from coordinates alone, before looking at map values."""
    xy = np.asarray(item["xy"])
    if item["study"] == "coarsen":
        return np.arange(len(xy))
    center = np.quantile(xy, .25, axis=0)
    return np.argsort(np.sum((xy - center) ** 2, axis=1), kind="stable")[:1024]


def maps(fig, data):
    groups = [
        ("visiumhd_lung/VCAN", "VCAN · lung", "16 µm HD bins, one 1,024-site region", 100),
        ("xeniumMT_ovarian/MZB1", "MZB1 · ovarian", "12 µm Xenium MT bins, one 1,024-site region", 100),
        ("GSE263333_E13/Myh3", "Myh3 · embryo", "50 µm query sites, five folds at 2× coarsening", 500),
    ]
    for j, (name, title, subtitle, scale) in enumerate(groups):
        x, _ = header(fig, 6 + j, title, subtitle)
        item = data[name]
        rows = selected_neighborhood(item)
        xy = np.asarray(item["xy"])[rows]
        pitch = item["pitch_um"]
        span = np.ptp(xy, axis=0).max() + 1.5 * pitch
        mid = (xy.min(0) + xy.max(0)) / 2
        side = .090
        for i, (k, label) in enumerate((("measured", "Measured"), (GF, "SMFVI-GF"),
                                        (RIDGE, "Ridge"))):
            left = x + i * .0965
            fig.text(left + side/2, .233, label, size=8.9, ha="center", weight="bold")
            ax = fig.add_axes([left, .141, side, side * fig.get_figwidth() / fig.get_figheight()])
            ax.set_facecolor("#edf1f2")
            ax.set_xlim(mid[0] - span/2, mid[0] + span/2)
            ax.set_ylim(mid[1] + span/2, mid[1] - span/2)
            corners = pitch * .50 * np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
            squares = PolyCollection(xy[:, None, :] + corners, edgecolors="none", antialiaseds=False,
                                     cmap=CMAP, norm=NORM)
            squares.set_array(np.asarray(item["series"][k])[rows])
            ax.add_collection(squares)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines["bottom"].set_visible(False)
        origin = x + .085
        width = side * scale / span
        fig.add_artist(Line2D([origin, origin+width], [.123, .123],
                              transform=fig.transFigure, lw=2.1, color=INK, solid_capstyle="butt"))
        fig.text(origin+width + .009, .1196, f"{scale} µm", size=8.7, color=MUTED)
    bar = fig.add_axes([.04, .070, .184, .011])
    # Overlap opaque vector swatches to avoid rasterization and hairline seams.
    bar.set(xlim=(NORM.vmin, NORM.vmax), ylim=(0, 1))
    bar.set_xticks([NORM.vmin, 0, NORM.vmax])
    bar.set_yticks([])
    bar.spines["bottom"].set_visible(False)
    bar.tick_params(length=0, pad=3, labelsize=8.4)
    for i, color in enumerate(CMAP.colors):
        left = i / CMAP.N
        bar.add_patch(Rectangle((left, 0), 1 - left, 1, transform=bar.transAxes,
                                facecolor=color, edgecolor="none", linewidth=0))
    fig.text(.04, .091, "Standardized expression", weight="bold", size=8.9)
    fig.text(.259, .088, "All maps use the same color limits. Fine-slide target counts enter only at scoring.",
             size=9.4, weight="bold")
    fig.text(.259, .066, "Partial removes overlap depth. Local removes means in 55 µm squares or source blocks.",
             size=9., color=MUTED)
    fig.text(.259, .044, "Fine uses a spatial high-pass filter. Shading in C is ±1 SE across seeds. Bars in E resample specimens.",
             size=9., color=MUTED)


def figure(data):
    df = pd.read_csv(data / "summary.csv")
    fig = plt.figure(figsize=(11.6, 12.7))
    fig.text(.04, .960, "FIGURE 8     /     M5", weight="bold", size=10.1, color=TEAL)
    fig.text(.96, .960, "SMFVI-GF     /     UNMEASURED GENES", ha="right", size=9.4, color=MUTED)
    fig.text(.04, .921, "Which spatial details can a shared gene panel resolve?",
             weight="bold", size=21.)
    fig.text(.04, .897, "Independent measurements determine the exact boundary. Noise and differences between assays limit prediction.",
             color=MUTED, size=10.7)
    for y in (.881, .587, .302, .106):
        rule(fig, y)
    boundary(fig, pd.read_csv(data / "phase_diagram.csv.gz"))
    program(fig, pd.read_csv(data / "program_frontier.csv.gz"), pd.read_csv(data / "program_scores.csv.gz"))
    physical(fig, pd.read_csv(data / "physical_sweep.csv.gz"))
    transfer(fig, df)
    endpoints(fig, df)
    control(fig, df)
    maps(fig, json.loads(gzip.decompress((data / "marker_maps.json.gz").read_bytes())))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/m5")
    parser.add_argument("--out", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = figure(args.data)
        for ext in ("pdf", "svg", "png"):
            path = args.out / f"{STEM}.{ext}"
            fig.savefig(path, dpi=300)
            if ext == "svg":
                # Keep a single line break between SVG path segments.
                data = path.read_text(encoding="utf-8")
                path.write_text("\n".join(s.rstrip() for s in data.splitlines()) + "\n",
                                encoding="utf-8")
            print(path.name, path.stat().st_size)
        plt.close(fig)


if __name__ == "__main__":
    main()
