#!/usr/bin/env python3
"""Plot submission figures directly from committed tables. No model is refit.

Run from the repository (Python >=3.10, NumPy, torch, Matplotlib). Use --only
1 2 4 5 6 to work without the optional release replay. The release manifest
links the PDF artwork to its source tables and machine-readable receipts.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import shutil
from pathlib import Path

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["SOURCE_DATE_EPOCH"] = "0"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "submission_pack" / "figures"
NAMES = ("gauge", "prediction", "atlas", "resolution", "registered", "transfer")
INK, MUTED, GRID, PALE = "#142f41", "#415d70", "#d9e2e6", "#eef4f5"
TEAL, RUST, BLUE, GOLD, VIOLET = "#00776f", "#b84829", "#3267aa", "#aa710b", "#795598"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "font.weight": "normal",
        "axes.labelsize": 8,
        "axes.labelpad": 4,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.55,
        "axes.edgecolor": MUTED,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.35,
        "lines.markersize": 4,
        "legend.frameon": False,
        "legend.fontsize": 7.4,
        "legend.handlelength": 1.45,
        "legend.handletextpad": 0.55,
        "legend.columnspacing": 1.3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "smfvi-rc1",
        "savefig.facecolor": "white",
        "figure.dpi": 110,
        "mathtext.fontset": "dejavusans",
    }
)


def rows(name):
    filename = RES / name
    opener = gzip.open if filename.suffix == ".gz" else open
    with opener(filename, "rt", newline="", encoding="utf8") as io:
        return list(csv.DictReader(io))


def receipt(name):
    return json.loads((RES / name).read_text())


def sheet(height):
    return plt.figure(figsize=(180 / 25.4, height / 25.4))


def mm(fig, x, y):
    return x / 180, 1 - y / (fig.get_figheight() * 25.4)


def label(fig, x, y, text, color=INK, size=8, bold=False, align="left", **kwargs):
    return fig.text(
        *mm(fig, x, y),
        text,
        color=color,
        fontsize=size,
        va="center",
        ha=align,
        fontweight="bold" if bold else "normal",
        **kwargs,
    )


def panel(fig, x, y, letter, text):
    label(fig, x, y, letter, INK, 11, True)
    label(fig, x + 6, y, text, INK, 9, True)


def axbox(fig, x, y, w, h, grid=None):
    ax = fig.add_axes([*mm(fig, x, y + h), w / 180, h / (fig.get_figheight() * 25.4)])
    if grid:
        ax.grid(axis=grid)
    return ax


def legend(fig, y, items, x=90):
    handles = [
        Line2D(
            [],
            [],
            label=title,
            color=col,
            marker=mk,
            markersize=4,
            linestyle=ls,
            linewidth=1.25,
        )
        for title, col, mk, ls in items
    ]
    fig.legend(
        handles=handles, loc="center", ncol=len(items), bbox_to_anchor=mm(fig, x, y)
    )


def ci(ax, y, score, lo, hi, color=TEAL, marker="o"):
    x, low, high = map(float, (score, lo, hi))
    ax.plot([low, high], [y, y], color=color, lw=1.15, solid_capstyle="round")
    ax.plot(x, y, marker, mfc=color, mec="white", mew=0.45, ms=5, zorder=5)


def strip(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)


def gauge():
    fig = sheet(159)
    panel(fig, 2, 4, "a", "One observed decoder, two decompositions")
    panel(fig, 95, 4, "b", "Error changes with the simulator")
    ax = axbox(fig, 16, 17, 69, 42, "y")
    # Analytic illustration. Each shift is a function of z alone.
    z = np.linspace(0, 1, 101)
    b = 0.82 * np.sin(z * 2 * np.pi)
    shift = 0.55 + 0.4 * z
    ax.fill_between(z, b - 0.42, b + 0.42, color=PALE)
    ax.plot(z, b + 0.42, color=MUTED, lw=1.1)
    ax.plot(z, b - 0.42, color=MUTED, lw=1.1)
    ax.plot(z, b, color=TEAL, lw=1.8)
    ax.plot(z, b + shift, color=RUST, ls="--")
    ax.set(
        xlabel="State coordinate z",
        ylabel="Decoder output",
        xlim=(0, 1),
        ylim=(-1.5, 1.75),
    )
    legend(
        fig,
        11,
        [
            ("Observed F±", MUTED, "", "-"),
            ("Bank mean", TEAL, "", "-"),
            ("Shifted B", RUST, "", "--"),
        ],
        x=45,
    )

    ax = axbox(fig, 111, 17, 66, 42, "y")
    runs = rows("m1/two_regime_confounding_all_runs.csv")
    paired = {}
    for r in runs:
        key = tuple(r[k] for k in ("dgp_regime", "world", "regime", "seed"))
        paired.setdefault(key, {})[r["model"]] = float(r["bio_rmse"])
    assert len(paired) == 90
    ax.axhline(0, color=INK, lw=0.8)
    for j, dgp in enumerate(sorted({k[0] for k in paired})):
        diffs = [
            v["SMFVI_GF_Full"] - v["Ridge_Spatial_Nuisance"]
            for k, v in sorted(paired.items())
            if k[0] == dgp
        ]
        assert len(diffs) == 45
        col = RUST if np.mean(diffs) > 0 else TEAL
        ax.scatter(
            j + np.linspace(-0.23, 0.23, 45), diffs, c=col, alpha=0.56, s=9, linewidth=0
        )
        ax.plot([j - 0.31, j + 0.31], [np.mean(diffs)] * 2, lw=1.6, c=INK)
    ax.set_xlim(-0.52, 1.52)
    ax.set_xticks([0, 1], ["Linear", "Multiplicative"])
    ax.set_ylabel("Biological RMSE, GF − ridge")
    label(
        fig,
        144,
        11,
        "45 paired runs per regime   •   dark bar = mean",
        MUTED,
        7.2,
        align="center",
    )
    panel(fig, 2, 81, "c", "Perturbation gap in external readouts")
    panel(fig, 97, 81, "d", "Projection and biological error")
    source = receipt("release_evidence.json")["m3"]
    order = sorted(source["by_model"].items(), key=lambda t: -t[1]["raw_mean"])
    legend(
        fig,
        88,
        [
            ("Raw", RUST, "o", ""),
            ("Projected", TEAL, "s", ""),
            ("0.015 budget", MUTED, "", "--"),
        ],
        x=50,
    )
    ax = axbox(fig, 32, 95, 56, 49, "x")
    ax.axvline(0.015, color=MUTED, linestyle="--", linewidth=0.75)
    for y, (_, val) in enumerate(order):
        x, projected = val["raw_mean"], val["projected_mean"]
        ax.plot([projected, x], [y, y], color="#a0b3bd", lw=1.3)
        ax.plot(x, y, "o", color=RUST)
        ax.plot(projected, y, "s", color=TEAL, ms=3.7)
    ax.set_yticks(np.arange(len(order)), [k.replace("_", " ") for k, _ in order])
    ax.set(ylim=(8.5, -0.5), xlim=(0, 0.18), xlabel="Mean gap, RMSE")
    strip(ax)
    ax = axbox(fig, 113, 95, 63, 49, "both")
    runs = rows("m3/m3_cohort4_groundtruth_gauge_all_runs.csv")
    subset = [r for r in runs if r["model"] in source["by_model"]]
    assert len(subset) == 108
    allvals = [
        float(r[k]) for r in subset for k in ("bio_rmse_raw", "bio_rmse_rescued")
    ]
    low, high = min(allvals) - 0.05, max(allvals) + 0.05
    ax.plot([low, high], [low, high], ls="--", color=MUTED, lw=0.85)
    for dgp, col, marker in zip(
        sorted({r["dgp_regime"] for r in subset}), (RUST, TEAL), ("o", "^"), strict=True
    ):
        sub = [r for r in subset if r["dgp_regime"] == dgp]
        ax.scatter(
            [float(v["bio_rmse_raw"]) for v in sub],
            [float(v["bio_rmse_rescued"]) for v in sub],
            s=13,
            c=col,
            alpha=0.65,
            marker=marker,
            edgecolor="none",
        )
    ax.set(
        xlim=(low, high),
        ylim=(low, high),
        xlabel="Before projection, RMSE",
        ylabel="After projection, RMSE",
    )
    legend(
        fig,
        88,
        [
            ("Linear", RUST, "o", ""),
            ("Multiplicative", TEAL, "^", ""),
            ("Equality", MUTED, "", "--"),
        ],
        x=142,
    )
    return fig


def prediction():
    fig = sheet(176)
    tests = rows("m4a/paired_tests.csv")
    families = ["MISO", "SpatialGlue / 3M", "SpaMosaic", "MEFISTO", "totalVI / MultiVI"]
    panels = [
        ("rmse", "RNA reconstruction error", "Comparator − GF, RMSE (log scale)"),
        ("gene_r", "Spatial correlation", "GF − comparator, r"),
        ("local_within_tile_r", "Within-tile correlation", "GF − comparator, r"),
        ("fine_gene_r", "Fine-band correlation", "GF − comparator, r"),
    ]
    for i, (metric, title, xlabel) in enumerate(panels):
        x, y = 91 * (i % 2), 55 * (i // 2)
        panel(fig, x + 2, y + 4, "abcd"[i], title)
        ax = axbox(fig, x + 31, y + 11, 54, 29.5, "x")
        contrast = {r["family"]: r for r in tests if r["metric"] == metric}
        for j, method in enumerate(families):
            r = contrast[method]
            sign = -1 if i == 0 else 1
            low, high = sorted([float(r[k]) * sign for k in ("ci95_low", "ci95_high")])
            ci(ax, j, float(r["gf_minus_method"]) * sign, low, high)
        ax.set_yticks(range(5), families)
        ax.set(ylim=(4.6, -0.6), xlabel=xlabel)
        if i == 0:
            ax.set_xscale("log")
            ax.set_xlim(0.008, 1.0)
            ax.set_xticks(
                [0.01, 0.03, 0.1, 0.3, 1], ["0.01", "0.03", "0.1", "0.3", "1"]
            )
            ax.minorticks_off()
        else:
            ax.set_xlim(left=0)
            ax.axvline(0, color=MUTED, linewidth=0.8)
        strip(ax)
    panel(fig, 2, 114, "e", "Four-organ retention")
    sub = [
        r for r in rows("m4a/integration_summary.csv") if r["dataset"] == "HumanCITE"
    ]
    controls = [
        r
        for r in rows("m4a/integration_controls.csv")
        if r["dataset"] == "HumanCITE" and r["control"] == "companion_pca"
    ]
    ax = axbox(fig, 30, 128, 55, 34, "x")
    for key, col, offset in (
        ("bio_retention", BLUE, -0.145),
        ("organ_marker_r2_retention", TEAL, 0.145),
    ):
        vals = [float(r[key]) for r in sub] + [
            np.mean([float(r[key]) for r in controls])
        ]
        ax.barh(np.arange(4) + offset, np.array(vals) * 100, height=0.255, color=col)
    ax.set_yticks(range(4), ["C1 latent", "Companion", "Global HSIC", "Protein PCA"])
    ax.set(
        ylim=(3.5, -0.5), xlim=(0, 116), xlabel="Relative to unintegrated features (%)"
    )
    ax.axvline(100, color=INK, ls="--", lw=0.8)
    legend(fig, 121.5, [("Biology", BLUE, "s", ""), ("Marker R²", TEAL, "s", "")], x=55)
    strip(ax)

    panel(fig, 93, 114, "f", "Topology of the fine band")
    ax = axbox(fig, 108, 127, 68, 34, "y")
    data = rows("m4a/paired_sections.csv") + rows("m2/paired_sections.csv")
    methods = ["SMFVI_GF", "SMFVI_GF_Laplacian", "SpaMosaic"]
    table = {}
    for r in data:
        if r["model"] in methods and r["set"] == "untouched":
            table.setdefault(r["tissue"], {}).setdefault(
                r["model"], float(r["fine_h1_w1"])
            )
    assert len(table) == 12 and all(len(d) == 3 for d in table.values())
    v = np.array([[s[k] for k in methods] for s in table.values()])
    ax.plot(range(3), v.T, color="#b4c5cd", lw=0.75, marker="o", ms=2.5)
    ax.plot(range(3), v.mean(axis=0), color=TEAL, lw=1.65, marker="o", ms=4)
    ax.set_xticks(range(3), ["GF", "+ Laplacian", "SpaMosaic"])
    ax.set(xlim=(-0.35, 2.35), ylabel="H₁ Wasserstein distance")
    legend(
        fig, 121.5, [("Section", "#9cb2bd", "o", "-"), ("Mean", TEAL, "o", "-")], x=141
    )
    return fig


def atlas():
    fig = sheet(205)
    orig = receipt("m4b_atlas_scaling_stats.json")
    pilot = receipt("m4b_gf_replay.json")
    replay = receipt("m4b_retime/m4b_atlas_scaling_stats.json")
    sizes = replay["sizes"]
    series = [
        (pilot, "Pilot (flagged)", GOLD, "s", ":"),
        (orig, "Guarded (flagged)", RUST, "^", "--"),
        (replay, "Quiet launch, unflagged", TEAL, "o", "-"),
    ]
    legend(fig, 12, [r[1:] for r in series])
    for i, (key, title, ylabel) in enumerate(
        [
            ("wall_clock_sec", "GF wall time", "Timed workflow (s)"),
            ("peak_rss_gib", "GF memory", "Process peak RSS (GiB)"),
        ]
    ):
        panel(fig, 2 + 91 * i, 4, "ab"[i], title)
        ax = axbox(fig, 16 + 91 * i, 19, 68, 39, "y")
        for record, _, col, symbol, ls in series:
            runs = sorted(
                (r for r in record["trials"] if r["method"] == "SMFVI_GF"),
                key=lambda r: r["n"],
            )
            assert [r["n"] for r in runs] == sizes
            assert all(
                r["parallel_contention_detected"] == (record is not replay)
                for r in runs
            )
            ax.plot(
                sizes, [r[key] for r in runs], color=col, marker=symbol, ls=ls, ms=4.3
            )
        ax.set_xscale("log")
        if i == 0:
            ax.set_yscale("log")
            ax.set_yticks(
                [5, 10, 25, 50, 100, 250], ["5", "10", "25", "50", "100", "250"]
            )
        else:
            ax.set_ylim(bottom=0)
        ax.set_xticks(sizes, ["5", "25", "100", "250"])
        ax.minorticks_off()
        ax.set(xlabel="Synthetic spots (thousands)", ylabel=ylabel)
    panel(fig, 2, 77, "c", "Timed workflows and stop reasons")
    label(fig, 176, 77, "Seconds for completed cells only", MUTED, 7.5, align="right")
    methods = [
        "SMFVI_GF",
        "Original_SMFVI",
        "MEFISTO",
        "SpaMosaic",
        "SpatialGlue",
        "scVI",
    ]
    for col, (record, title) in enumerate(
        ((orig, "Guarded"), (replay, "Quiet launch"))
    ):
        x0 = 44 + col * 71
        label(fig, x0 + 27, 85, title, TEAL if col else RUST, 8.2, True, "center")
        for j, n in enumerate(sizes):
            x = x0 + j * 17.4
            label(fig, x, 91, f"{n // 1000}k", MUTED, 7.6, align="center")
            for i, method in enumerate(methods):
                y = 97 + i * 6.7
                if col == j == 0:
                    label(
                        fig,
                        4,
                        y,
                        method.replace("_", "-")
                        if i == 0
                        else method.replace("_", " "),
                        INK,
                        7.8,
                        i == 0,
                    )
                (row,) = (
                    r for r in record["trials"] if r["method"] == method and r["n"] == n
                )
                if row["status"] == "completed":
                    txt, color = f"{row['wall_clock_sec']:.2f}", INK if i else TEAL
                elif row["status"] == "timeout":
                    txt, color = "T", VIOLET
                elif row["status"] == "oom_guard":
                    txt, color = {
                        "preflight": ("G", MUTED),
                        "host_pressure": ("P", RUST),
                    }[row["guard"]]
                else:
                    raise ValueError(row["status"])
                label(fig, x, y, txt, color, 7.7, i == 0 or txt.isalpha(), "center")
    for y in [94, 100.5, 134]:
        fig.add_artist(
            Line2D(
                [0.02, 0.98],
                [mm(fig, 0, y)[1]] * 2,
                transform=fig.transFigure,
                color=GRID,
                lw=0.65,
            )
        )
    label(fig, 4, 139, "G   Allocation guard", MUTED, 7.7, True)
    label(fig, 56, 139, "P   Host pressure", RUST, 7.7, True)
    label(fig, 111, 139, "T   180 s external deadline", VIOLET, 7.7, True)
    panel(fig, 2, 150, "d", "Measured Xenium RNA")
    panel(fig, 85, 150, "e", "Held-out protein alignment")
    xenium = receipt("real_gate/xenium.json")
    fit = xenium["fit"]
    values = [
        ("Cells × genes", f"{fit['n']:,} × {fit['genes']}"),
        ("Visits per cell", str(fit["hyperparams"]["epochs"])),
        ("Max. C2-NL residual", f"{fit['c2nl_max_abs_error']:.2g}"),
        ("Workflow", f"{xenium['wall_clock_sec']:.2f} s"),
        ("Peak RSS", f"{xenium['peak_rss_gib']:.3f} GiB"),
        ("Load flag", "Yes" if xenium["parallel_contention_detected"] else "No"),
        (
            "Loss, first → last",
            f"{fit['training']['loss_first']:.2f} → {fit['training']['loss_last']:.2g}",
        ),
    ]
    for j, (title, value) in enumerate(values):
        label(fig, 5, 160 + j * 6.5, title, MUTED)
        label(fig, 77, 160 + j * 6.5, value, INK, 8.1, bold=True, align="right")
    rec = receipt("real_gate/protein.json")["sections"]
    ax = axbox(fig, 104, 164, 71, 27, "x")
    names = [
        (None, "Shuffle 95%", MUTED, "|"),
        ("pca", "PCA", GOLD, "^"),
        ("coordinates_depth", "XY + depth", BLUE, "s"),
        ("gf", "GF", TEAL, "o"),
    ]
    for offset, (key, _, color, marker) in zip([0, -0.21, 0, 0.21], names, strict=True):
        v = [
            r["alignment"]["within_tile_r"][key]
            if key
            else r["alignment"]["shuffle_p95"]
            for r in rec
        ]
        ax.plot(
            v, np.arange(4) + offset, marker, color=color, ms=4 if key else 8, mew=1
        )
    ax.set_yticks(range(4), [r["section"].replace("human", "").title() for r in rec])
    ax.set(ylim=(3.5, -0.5), xlabel="Mean within-tile r", xlim=(0, 0.172))
    strip(ax)
    legend(fig, 157, [(*v[1:], "") for v in names], x=132)
    return fig


def resolution():
    fig = sheet(166)
    panel(fig, 2, 4, "a", "Independent information, 4 × 4 block")
    panel(fig, 94, 4, "b", "Noise required by observed genes")
    sub = [
        r
        for r in rows("m5/phase_diagram.csv.gz")
        if r["factor"] == "4"
        and r["seed"] == "101"
        and float(r["noise"]) == 0.05
        and int(r["overlap"]) <= 34
    ]
    ax = axbox(fig, 16, 19, 69, 47, "y")
    styles = [
        ("independent", "Independent", TEAL, ""),
        ("duplicated", "Duplicated", BLUE, ""),
        ("blind", "Blind", RUST, ""),
    ]
    for family, _, color, _ in styles:
        tab = sorted(
            [r for r in sub if r["family"] == family], key=lambda r: int(r["overlap"])
        )
        assert len(tab) == 35
        ax.step(
            [int(r["overlap"]) for r in tab],
            [int(r["rank"]) for r in tab],
            where="post",
            lw=1.4,
            color=color,
            ls=":" if family == "blind" else "-",
        )
    ax.plot([15], [16], "o", c=TEAL)
    ax.plot([29], [16], "o", c=BLUE)
    ax.set(
        xlim=(0, 34),
        ylim=(0, 17.5),
        ylabel="Rank including the mean",
        xlabel="Extra measurement rows",
        yticks=[0, 4, 8, 12, 16],
    )
    ax.set_xticks([0, 5, 10, 15, 20, 25, 29, 34])
    legend(
        fig,
        12,
        [(name, c, "", ":" if k == "blind" else "-") for k, name, c, _ in styles],
        x=46,
    )
    designs = [r for r in rows("m5/designs.csv") if r["study"] == "cross"]
    assert (
        len(designs) == 375 and sum(int(r["n_source_feasible"]) for r in designs) == 0
    )
    ax = axbox(fig, 110, 19, 66, 47, "y")
    widths = [16, 32, 64, 128, 256]
    for j, w in enumerate(widths):
        group = [r for r in designs if int(r["width"]) == w]
        assert len(group) == 75
        y = [float(r["min_source_noise"]) for r in group]
        ax.scatter(
            j + np.linspace(-0.22, 0.22, len(y)),
            y,
            fc=RUST,
            s=6,
            alpha=0.48,
            linewidth=0,
        )
        ax.plot([j - 0.31, j + 0.31], [min(y)] * 2, c=INK, lw=1.55)
    ax.axhline(0.05, c=TEAL, ls="--")
    ax.set(
        xlim=(-0.6, 4.6),
        ylim=(0, None),
        xlabel="Shared genes",
        ylabel="Minimum source noise",
    )
    ax.set_xticks(range(5), widths)
    legend(
        fig,
        12,
        [
            ("Design", RUST, "o", ""),
            ("Minimum", INK, "", "-"),
            ("Budget 0.05", TEAL, "", "--"),
        ],
        x=136,
    )
    panel(fig, 2, 88, "c", "Unregistered assays")
    panel(fig, 94, 88, "d", "Six specimens, 256 shared genes")
    results = [r for r in rows("m5/summary.csv") if r["study"] == "cross"]
    ax = axbox(fig, 16, 105, 66, 46, "y")
    styles = [
        ("SMFVI_GF", "GF", TEAL, "o"),
        ("GF_no_graph", "No graph", BLUE, "s"),
        ("Panel_ridge", "Ridge", RUST, "^"),
        ("Certified_design_TSVD", "TSVD", GOLD, "D"),
    ]
    for method, _, color, marker in styles:
        by_width = {
            int(r["width"]): float(r["r"]) for r in results if r["method"] == method
        }
        ax.plot(range(5), [by_width[w] for w in widths], color=color, marker=marker)
    ax.set_xticks(range(5), widths)
    ax.set(ylim=(0.13, 0.35), xlabel="Shared genes", ylabel="Mean spatial r")
    legend(fig, 96, [(name, c, m, "-") for k, name, c, m in styles], x=47)
    ax = axbox(fig, 121, 102, 55, 49, "x")
    data = sorted(
        [r for r in results if r["width"] == "256"], key=lambda r: -float(r["r"])
    )
    names = {k: n for k, n, *_ in styles}
    names.update(Overlap_depth="Depth", Shuffled_source="Shuffled")
    for j, r in enumerate(data):
        k = r["method"]
        col = next((c for name, _, c, _ in styles if name == k), MUTED)
        ci(ax, j, r["r"], r["r_lo"], r["r_hi"], col)
    ax.axvline(0, ls="--", color=MUTED, lw=0.8)
    ax.set_yticks(range(len(data)), [names.get(d["method"], d["method"]) for d in data])
    ax.set(ylim=(7.55, -0.55), xlabel="Mean spatial r and 95% interval")
    strip(ax)
    return fig


def registered():
    fig = sheet(205)
    panel(fig, 2, 4, "a", "Hidden-gene prediction")
    panel(fig, 97, 4, "b", "GF minus comparator")
    data = receipt("m5b_registered_superres_stats.json")
    sub = [r for r in data["groups"] if r["width"] == 0 and r["tissue"] != "all"]
    titles = {"GSE263333_E13": "E13", "humantonsil": "Tonsil", "humanspleen": "Spleen"}
    ytick = [f"{titles[r['tissue']]}  {r['factor']}×" for r in sub]
    styles = [
        ("Coarse", MUTED, "D"),
        ("Panel ridge", GOLD, "^"),
        ("Original SMFVI", RUST, "s"),
        ("GF", TEAL, "o"),
    ]
    legend(fig, 12, [(name, c, m, "") for name, c, m in styles])
    for k in range(2):
        ax = axbox(fig, 25 + 91 * k, 20, 61, 47, "x")
        ax.axhspan(3.5, 5.5, color="#faf1ec", zorder=-1)
        for i, g in enumerate(sub):
            for j, (method, (_, color, marker)) in enumerate(
                zip(data["models"], styles, strict=True)
            ):
                if k == 0:
                    ax.plot(
                        g["models"][method]["spatial_r"],
                        i + (j - 1.5) * 0.16,
                        marker,
                        c=color,
                        ms=4.3,
                        mec="white",
                        mew=0.4,
                    )
                elif j < 3:
                    (r,) = (
                        r
                        for r in g["paired"]
                        if r["endpoint"] == "spatial_r" and r["baseline"] == method
                    )
                    assert r["p_holm"] == 0.1875
                    ci(
                        ax,
                        i + (j - 1) * 0.23,
                        r["difference"],
                        r["ci_low"],
                        r["ci_high"],
                        color,
                        marker,
                    )
        ax.set_yticks(range(6), ytick)
        ax.set_ylim(5.48, -0.48)
        if k == 0:
            ax.set_xlabel("Spatial r, pooled widths")
            ax.set_xlim(0, 0.80)
        else:
            ax.axvline(0, ls="--", c=INK, lw=0.85)
            ax.set_xlabel("Paired difference in r and 95% interval")
        strip(ax)

    panel(fig, 2, 87, "c", "Native expression and predictions on held-out tiles")
    label(fig, 176, 87, "2 × 2 bins   •   80 shared genes", MUTED, 7.5, align="right")
    cmap = LinearSegmentedColormap.from_list(
        "expression", ["#243b82", "#4297bc", "#f7f7ee", "#e99c49", "#a32a25"]
    )
    cmap = cmap.with_extremes(bad="#d1dce1")
    side = 26.4
    labels = ["Measured", "Coarse", "Panel ridge", "Original", "GF"]
    for j, name in enumerate(labels):
        label(
            fig, 42 + j * 30.3, 96, name, TEAL if j == 4 else INK, 8.2, True, "center"
        )
    with np.load(RES / "m5b/marker_maps.npz", allow_pickle=False) as z:
        for i, (tissue, gene, pitch) in enumerate(
            [
                ("GSE263333_E13", "Myh3", 50),
                ("humantonsil", "IGKC", 25),
                ("humanspleen", "CD74", 25),
            ]
        ):
            key = f"{tissue}_q2_m80"
            values = z[key + "_values"][:, data["markers"][tissue].index(gene)]
            ij = np.floor(z[key + "_xy"] / pitch).astype(int)
            assert (
                (ij >= 0).all()
                and (ij < 50).all()
                and len(np.unique(ij, axis=0)) == len(ij)
            )
            top = 100 + i * 30.5
            label(fig, 4, top + 6, titles[tissue], MUTED, 7.8)
            label(fig, 4, top + 11, gene, INK, 8.8, True)
            label(fig, 4, top + 17, f"{pitch} µm", MUTED, 7.5)
            label(fig, 4, top + 21, "pitch", MUTED, 7.5)
            for j in range(5):
                ax = axbox(fig, 42 + 30.3 * j - side / 2, top, side, side)
                a = np.full((50, 50), np.nan)
                a[ij[:, 1], ij[:, 0]] = values[:, j]
                ax.imshow(a, interpolation="none", vmin=-1.5, vmax=1.5, cmap=cmap)
                ax.set_axis_off()
                ax.plot([1, 1 + 250 / pitch], [47.5] * 2, c="white", lw=3.5)
                ax.plot([1, 1 + 250 / pitch], [47.5] * 2, c=INK, lw=1.6)
    label(fig, 4, 196, "Expression z", INK, 7.9, True)
    ax = axbox(fig, 32, 194.5, 47, 3)
    fig.colorbar(
        mpl.cm.ScalarMappable(mpl.colors.Normalize(-1.5, 1.5), cmap),
        cax=ax,
        orientation="horizontal",
        ticks=[-1.5, 0, 1.5],
    )
    label(
        fig,
        176,
        196,
        "Gray = no spot    •    Scale bars = 250 µm",
        MUTED,
        7.7,
        align="right",
    )
    return fig


def transfer():
    fig = sheet(175)
    panel(fig, 2, 4, "a", "Patient-held-out site discrimination")
    panel(fig, 94, 4, "b", "Agreement of graph-derived states")
    graph = rows("m6/graph_sensitivity.csv")
    methods = ["SMFVI_GF", "PCA", "scVI", "SpaMosaic", "MEFISTO", "MISO"]
    names = ["SMFVI-GF", *methods[1:]]
    legend(
        fig,
        12,
        [("Earlier graph", RUST, "^", ""), ("Canonical graph", TEAL, "o", "")],
        x=50,
    )
    a = axbox(fig, 25, 19, 60, 40, "x")
    b = axbox(fig, 116, 19, 59, 40, "x")
    label(
        fig,
        144,
        12,
        "Earlier vs. canonical • all 25 sections",
        MUTED,
        7.5,
        align="center",
    )
    for i, method in enumerate(methods):
        (r,) = (r for r in graph if r["method"] == method)
        prior, new = [float(r[k + "_lopo_auc"]) for k in ("prior", "canonical")]
        a.plot([prior, new], [i, i], color="#a6b9c5", lw=1.3)
        a.plot(prior, i, "^", color=RUST, ms=4.4)
        a.plot(new, i, "o", color=TEAL, ms=4.1)
        ari = float(r["state_ari"])
        b.barh(i, ari, height=0.45, color=TEAL if not i else "#849fb1")
        b.text(ari + 0.024, i, f"{ari:.2f}", va="center", fontsize=7.5)
    for ax in (a, b):
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(5.6, -0.6)
        strip(ax)
    a.set(xlim=(0.47, 1), xlabel="Primary versus lung site AUC")
    a.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    b.set(xlim=(0, 1.16), xlabel="Adjusted Rand index")
    b.set_xticks([0, 0.25, 0.5, 0.75, 1])
    panel(fig, 2, 80, "c", "Overall survival")
    panel(fig, 94, 80, "d", "Five-year metastasis status")
    methods += ["Pseudobulk", "Proliferation"]
    names += ["Pseudobulk", "Proliferation"]
    cox = [r for r in rows("m6/cox.csv") if r["model"] == "univariate"]
    auc = rows("m6/metastasis.csv")
    a = axbox(fig, 26, 98, 59, 61, "x")
    b = axbox(fig, 117, 98, 58, 61, "x")
    legend(fig, 89, [("TARGET-OS", BLUE, "o", "-"), ("GSE21257", TEAL, "s", "-")], x=51)
    label(
        fig, 143, 89, "GSE21257 • 34 cases and 19 controls", MUTED, 7.5, align="center"
    )
    for ax in (a, b):
        ax.axhspan(-0.5, 0.5, color="#e1f2ef")
        ax.set_yticks(range(8), names)
        ax.set_ylim(7.5, -0.5)
        strip(ax)
    for i, method in enumerate(methods):
        for j, (cohort, color, marker) in enumerate(
            [
                ("TARGET-OS", BLUE, "o"),
                ("GSE21257", TEAL, "s"),
            ]
        ):
            (r,) = (
                v for v in cox if v["cohort"] == cohort and v["signature"] == method
            )
            ci(a, i + 0.33 * (j - 0.5), r["hr"], r["lower"], r["upper"], color, marker)
        (r,) = (v for v in auc if v["signature"] == method)
        ci(
            b,
            i,
            r["auc"],
            r["lower"],
            r["upper"],
            RUST if method == "Proliferation" else TEAL,
        )
    a.set_xscale("log")
    a.set_xticks([0.5, 0.7, 1, 1.5, 2, 2.5], ["0.5", "0.7", "1", "1.5", "2", "2.5"])
    a.minorticks_off()
    a.axvline(1, color=INK, ls="--", lw=0.8)
    a.set(xlim=(0.43, 2.75), xlabel="Hazard ratio per SD (log scale)")
    b.axvline(0.5, color=INK, ls="--", lw=0.8)
    b.set(xlim=(0.2, 0.9), xlabel="AUC and 95% interval")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", type=int, choices=range(1, 7), nargs="+", default=range(1, 7)
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=OUT,
        help="Alternative output directory for proofs. No repository writes.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.only:
        maker = (gauge, prediction, atlas, resolution, registered, transfer)[number - 1]
        fig = maker()
        dest = args.out / f"main_{number:02d}_{NAMES[number - 1]}.pdf"
        fig.savefig(
            dest,
            metadata={
                "Title": maker.__name__.capitalize() + " | SMFVI-GF",
                "CreationDate": None,
            },
        )
        if number == 3 and args.out.resolve() == OUT:
            dest2 = RES / "figures/fig11_m4b_atlas_scaling"
            shutil.copyfile(dest, dest2.with_suffix(".pdf"))
            svg = dest2.with_suffix(".svg")
            fig.savefig(svg, metadata={"Date": None})
            svg.write_text(
                "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
            )
            fig.savefig(dest2.with_suffix(".png"), dpi=400)
        print(dest.name)
        plt.close(fig)


if __name__ == "__main__":
    main()
