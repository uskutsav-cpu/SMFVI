#!/usr/bin/env python3
"""Generate publication-grade vector Main Figures 1-6 for Nature Machine Intelligence.

Reads strictly from committed locked tables (results/) and strictly separated
post-audit diagnostic outputs (results/post_audit/). Never modifies any frozen
historical figure or archive. Writes submission_pack/nmi/figures/Fig1_NMI.pdf
through Fig6_NMI.pdf.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

for _key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_key] = "1"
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "submission_pack" / "nmi" / "figures"

# Colorblind-safe Nature editorial palette
INK = "#142F41"
MUTED = "#486375"
GRID = "#DCE4E9"
PALE = "#F1F5F7"
TEAL = "#00796B"       # Primary / SMFVI-GF / Certified / Stabilized
RUST = "#C64323"       # Unanchored / Exploding / Fragile / Failure
BLUE = "#2B6CB0"       # Comparator / Regularized / TARGET-OS
GOLD = "#B7791F"       # PCA / TSVD / Pilot
VIOLET = "#6B4C9A"     # Timeout / Secondary accent
POST_BG = "#EDF6F5"    # Subtle tint for post-audit callouts

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "axes.labelpad": 3.5,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.edgecolor": MUTED,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "lines.linewidth": 1.35,
        "lines.markersize": 4.2,
        "legend.frameon": False,
        "legend.fontsize": 7.3,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.5,
        "legend.columnspacing": 1.15,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.facecolor": "white",
        "figure.dpi": 120,
        "mathtext.fontset": "dejavusans",
    }
)


def rows(rel_path: str) -> list[dict[str, str]]:
    path = RES / rel_path
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf8") as fp:
        return list(csv.DictReader(fp))


def receipt(rel_path: str) -> dict:
    return json.loads((RES / rel_path).read_text())


def sheet(height_mm: float):
    return plt.figure(figsize=(180.0 / 25.4, height_mm / 25.4))


def mm(fig, x: float, y: float) -> tuple[float, float]:
    return x / 180.0, 1.0 - y / (fig.get_figheight() * 25.4)


def label(fig, x: float, y: float, text: str, color=INK, size=8.0, bold=False, align="left", **kw):
    return fig.text(
        *mm(fig, x, y),
        text,
        color=color,
        fontsize=size,
        va="center",
        ha=align,
        fontweight="bold" if bold else "normal",
        **kw,
    )


def panel(fig, x: float, y: float, letter: str, title: str):
    label(fig, x, y, letter, INK, 10.5, True)
    label(fig, x + 5.2, y, title, INK, 8.8, True)


def axbox(fig, x: float, y: float, w: float, h: float, grid=None):
    ax = fig.add_axes([*mm(fig, x, y + h), w / 180.0, h / (fig.get_figheight() * 25.4)])
    if grid:
        ax.grid(axis=grid)
    return ax


def legend(fig, y: float, items, x: float = 90.0, ncol: int | None = None):
    handles = [
        Line2D([], [], label=t, color=c, marker=mk, markersize=4.0, linestyle=ls, linewidth=1.3)
        for t, c, mk, ls in items
    ]
    fig.legend(
        handles=handles,
        loc="center",
        ncol=len(items) if ncol is None else ncol,
        bbox_to_anchor=mm(fig, x, y),
    )


def ci(ax, y: float, score, lo, hi, color=TEAL, marker="o", ms=4.8):
    s, l, h = map(float, (score, lo, hi))
    ax.plot([l, h], [y, y], color=color, lw=1.2, solid_capstyle="round")
    ax.plot(s, y, marker, mfc=color, mec="white", mew=0.45, ms=ms, zorder=5)


def strip(ax):
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)


# ---------------------------------------------------------------------------
# Figure 1 | Three-tier identifiability hierarchy and field-wide gauge audit
# ---------------------------------------------------------------------------


def make_fig1():
    fig = sheet(182)
    panel(fig, 2, 4.5, "a", "Three-tier identifiability hierarchy & C2-NL shift invariance")

    # Left half of top row: clean 3-tier schematic
    ax_sch = axbox(fig, 3, 10, 102, 62)
    ax_sch.set_xlim(0, 100)
    ax_sch.set_ylim(0, 62)
    ax_sch.axis("off")

    tiers = [
        (43, "#E6F4F2", TEAL, "TIER 1  |  Decoder Gauge Identifiability",
         r"C2-NL centering uniquely fixes $B(z) = \sum_h w_h F(z,h)$ given $H_{\mathrm{ref}}$",
         "Internal model property  |  22 Lean proofs  |  258 external probes"),
        (23, "#EBF3FA", BLUE, "TIER 2  |  Measurement & Source Feasibility",
         r"Sharp law $m_\star = \max(0, r - c)$ and $\min_{\|x\|\leq R}\|Ax - y\| \leq \epsilon$",
         "Data / assay property  |  21 Lean proofs  |  0/43,200 source-feasible"),
        (3, "#FBF0EC", RUST, "TIER 3  |  OOD & Biological / Clinical Transfer",
         "Atlas convergence, graph regularity & locked external outcomes",
         "External validity  |  9 separation proofs  |  TARGET-OS / GSE21257 null"),
    ]
    for y0, fc, ec, head, line1, line2 in tiers:
        box = FancyBboxPatch(
            (1.5, y0), 96.5, 14.5,
            boxstyle="round,pad=0.6,rounding_size=2.0",
            facecolor=fc, edgecolor=ec, linewidth=1.0,
        )
        ax_sch.add_patch(box)
        ax_sch.text(4.0, y0 + 10.7, head, color=ec, fontsize=7.5, fontweight="bold", va="center")
        ax_sch.text(4.0, y0 + 6.4, line1, color=INK, fontsize=7.1, va="center")
        ax_sch.text(4.0, y0 + 2.5, line2, color=MUTED, fontsize=6.6, va="center")

    # Non-implication arrows between tiers
    for y_top, y_bot in ((42.6, 38.2), (22.6, 18.2)):
        arr = FancyArrowPatch((50, y_top), (50, y_bot), arrowstyle="-|>", mutation_scale=8, color=RUST, lw=1.0)
        ax_sch.add_patch(arr)
        ax_sch.text(53.0, 0.5 * (y_top + y_bot), r"$\nRightarrow$  (formally separated)", color=RUST, fontsize=6.8, fontweight="bold", va="center")

    # Right half of top row: analytic C2-NL shift invariance illustration
    ax_an = axbox(fig, 120, 17, 56, 44, "y")
    z = np.linspace(0, 1, 101)
    b = 0.82 * np.sin(z * 2 * np.pi)
    shift = 0.55 + 0.4 * z
    ax_an.fill_between(z, b - 0.42, b + 0.42, color=PALE)
    ax_an.plot(z, b + 0.42, color=MUTED, lw=1.0)
    ax_an.plot(z, b - 0.42, color=MUTED, lw=1.0)
    ax_an.plot(z, b, color=TEAL, lw=1.7)
    ax_an.plot(z, b + shift, color=RUST, ls="--", lw=1.3)
    ax_an.set(xlabel="Biological state z", ylabel="Decoder readout", xlim=(0, 1), ylim=(-1.45, 1.75))
    legend(fig, 11.2, [("Observed F±", MUTED, "", "-"), ("C2-NL mean B", TEAL, "", "-"), ("Shifted B+u", RUST, "", "--")], x=142)

    # Panel b: Linear vs multiplicative confounding simulation
    panel(fig, 2, 79, "b", "Confounding flips winner")
    ax_b = axbox(fig, 16, 92, 46, 74, "y")
    runs_m1 = rows("m1/two_regime_confounding_all_runs.csv")
    paired = {}
    for r in runs_m1:
        key = tuple(r[k] for k in ("dgp_regime", "world", "regime", "seed"))
        paired.setdefault(key, {})[r["model"]] = float(r["bio_rmse"])
    assert len(paired) == 90
    ax_b.axhline(0, color=INK, lw=0.8)
    for j, dgp in enumerate(sorted({k[0] for k in paired})):
        diffs = [v["SMFVI_GF_Full"] - v["Ridge_Spatial_Nuisance"] for k, v in sorted(paired.items()) if k[0] == dgp]
        assert len(diffs) == 45
        col = RUST if np.mean(diffs) > 0 else TEAL
        ax_b.scatter(j + np.linspace(-0.22, 0.22, 45), diffs, c=col, alpha=0.62, s=11, linewidth=0)
        ax_b.plot([j - 0.30, j + 0.30], [np.mean(diffs)] * 2, lw=1.7, c=INK)
    ax_b.text(0, 0.12, "GF wins\n7 / 45", ha="center", va="bottom", fontsize=6.9, color=RUST, fontweight="bold")
    ax_b.text(1, -0.42, "GF wins\n45 / 45", ha="center", va="top", fontsize=6.9, color=TEAL, fontweight="bold")
    ax_b.set_xlim(-0.55, 1.55)
    ax_b.set_ylim(-0.54, 0.24)
    ax_b.set_xticks([0, 1], ["Linear", "Multiplicative"])
    ax_b.set_ylabel("Biological RMSE, GF − ridge")
    label(fig, 39, 86, "45 paired runs / regime", MUTED, 7.0, align="center")

    # Panel c: Field-wide perturbation gap across 9 external models (258 runs)
    panel(fig, 66, 79, "c", "258 probes (9 external models)")
    source = receipt("release_evidence.json")["m3"]
    order = sorted(source["by_model"].items(), key=lambda t: -t[1]["raw_mean"])
    legend(fig, 86, [("Raw", RUST, "o", ""), ("C2-NL proj.", TEAL, "s", ""), ("0.015 budget", MUTED, "", "--")], x=95)
    ax_c = axbox(fig, 88, 92, 36, 74, "x")
    ax_c.axvline(0.015, color=MUTED, ls="--", lw=0.8)
    for y_idx, (_, val) in enumerate(order):
        ax_c.plot([val["projected_mean"], val["raw_mean"]], [y_idx, y_idx], color="#A4B7C2", lw=1.25)
        ax_c.plot(val["raw_mean"], y_idx, "o", color=RUST, ms=4.0)
        ax_c.plot(val["projected_mean"], y_idx, "s", color=TEAL, ms=3.7)
    ax_c.set_yticks(np.arange(len(order)), [k.replace("_", " ") for k, _ in order])
    ax_c.set(ylim=(8.6, -0.6), xlim=(0, 0.185), xlabel="Mean gap (RMSE)")
    ax_c.set_xticks([0, 0.05, 0.10, 0.15])
    strip(ax_c)

    # Panel d: Biological RMSE before vs after projection
    panel(fig, 131, 79, "d", r"Gap $\neq$ biological error")
    ax_d = axbox(fig, 139, 92, 38, 74, "both")
    runs_gt = rows("m3/m3_cohort4_groundtruth_gauge_all_runs.csv")
    subset = [r for r in runs_gt if r["model"] in source["by_model"]]
    assert len(subset) == 108
    allvals = [float(r[k]) for r in subset for k in ("bio_rmse_raw", "bio_rmse_rescued")]
    lo, hi = min(allvals) - 0.06, max(allvals) + 0.06
    ax_d.plot([lo, hi], [lo, hi], ls="--", color=MUTED, lw=0.85)
    for dgp, col, mk in zip(sorted({r["dgp_regime"] for r in subset}), (RUST, TEAL), ("o", "^"), strict=True):
        sub = [r for r in subset if r["dgp_regime"] == dgp]
        ax_d.scatter(
            [float(v["bio_rmse_raw"]) for v in sub],
            [float(v["bio_rmse_rescued"]) for v in sub],
            s=13, c=col, alpha=0.68, marker=mk, edgecolor="none",
        )
    ax_d.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Before projection (RMSE)", ylabel="After C2-NL (RMSE)")
    ax_d.text(0.62, 1.56, r"Lin: 0.724$\rightarrow$0.752", fontsize=6.6, color=RUST, fontweight="bold")
    ax_d.text(0.62, 1.44, r"Mul: 1.033$\rightarrow$0.978", fontsize=6.6, color=TEAL, fontweight="bold")
    legend(fig, 86, [("Lin.", RUST, "o", ""), ("Mul.", TEAL, "^", ""), ("y = x", MUTED, "", "--")], x=158)
    return fig


# ---------------------------------------------------------------------------
# Figure 2 | In-regime multi-omics accuracy versus topological & retention trade-offs
# ---------------------------------------------------------------------------


def make_fig2():
    fig = sheet(176)
    tests = rows("m4a/paired_tests.csv")
    families = ["MISO", "SpatialGlue / 3M", "SpaMosaic", "MEFISTO", "totalVI / MultiVI"]
    panels_cfg = [
        ("rmse", "Masked RNA reconstruction error", "Comparator − GF, RMSE (log scale)"),
        ("gene_r", "Global spatial correlation", "GF − comparator, Pearson r"),
        ("local_within_tile_r", "Within-tile spatial correlation", "GF − comparator, Pearson r"),
        ("fine_gene_r", "Fine-band spatial correlation", "GF − comparator, Pearson r"),
    ]
    for i, (metric, title, xlabel) in enumerate(panels_cfg):
        x, y = 91 * (i % 2), 54 * (i // 2)
        panel(fig, x + 2, y + 4.5, "abcd"[i], title)
        ax = axbox(fig, x + 31, y + 11.5, 55, 29.5, "x")
        contrast = {r["family"]: r for r in tests if r["metric"] == metric}
        for j, method in enumerate(families):
            r = contrast[method]
            sign = -1 if i == 0 else 1
            low, high = sorted([float(r[k]) * sign for k in ("ci95_low", "ci95_high")])
            ci(ax, j, float(r["gf_minus_method"]) * sign, low, high, color=TEAL)
        ax.set_yticks(range(5), families)
        ax.set(ylim=(4.6, -0.6), xlabel=xlabel)
        if i == 0:
            ax.set_xscale("log")
            ax.set_xlim(0.008, 1.0)
            ax.set_xticks([0.01, 0.03, 0.1, 0.3, 1.0], ["0.01", "0.03", "0.1", "0.3", "1"])
            ax.minorticks_off()
        else:
            ax.set_xlim(left=0)
            ax.axvline(0, color=MUTED, lw=0.8)
        strip(ax)
    label(fig, 90, 108.5, "All 20 paired contrasts across 12 primary sections favour SMFVI-GF (exact sign-flip Holm P = 0.00977; 95% section bootstrap CIs)", MUTED, 7.1, align="center")

    panel(fig, 2, 115, "e", r"Four-organ biology vs. marker $R^2$ retention")
    sub = [r for r in rows("m4a/integration_summary.csv") if r["dataset"] == "HumanCITE"]
    controls = [r for r in rows("m4a/integration_controls.csv") if r["dataset"] == "HumanCITE" and r["control"] == "companion_pca"]
    ax_e = axbox(fig, 29, 129, 57, 34, "x")
    for key, col, offset in (("bio_retention", BLUE, -0.15), ("organ_marker_r2_retention", TEAL, 0.15)):
        vals = [float(r[key]) for r in sub] + [np.mean([float(r[key]) for r in controls])]
        ax_e.barh(np.arange(4) + offset, np.array(vals) * 100, height=0.27, color=col)
    ax_e.axvline(90, color=BLUE, ls=":", lw=0.8)
    ax_e.axvline(85, color=TEAL, ls="--", lw=0.8)
    ax_e.set_yticks(range(4), ["C1 latent", "Companion", "Global HSIC", "Protein PCA"])
    ax_e.set(ylim=(3.55, -0.55), xlim=(0, 115), xlabel="Retention vs. unintegrated PCs (%)")
    legend(fig, 122.5, [(r"Biology ($\geq$90%)", BLUE, "s", ""), (r"Marker $R^2$ ($\geq$85%)", TEAL, "s", "")], x=56)
    strip(ax_e)

    panel(fig, 93, 115, "f", r"Fine-band $H_1$ topology trade-off")
    ax_f = axbox(fig, 108, 129, 68, 34, "y")
    data_sec = rows("m4a/paired_sections.csv") + rows("m2/paired_sections.csv")
    methods = ["SMFVI_GF", "SMFVI_GF_Laplacian", "SpaMosaic"]
    table = {}
    for r in data_sec:
        if r["model"] in methods and r["set"] == "untouched":
            table.setdefault(r["tissue"], {}).setdefault(r["model"], float(r["fine_h1_w1"]))
    assert len(table) == 12 and all(len(d) == 3 for d in table.values())
    v = np.array([[s[k] for k in methods] for s in table.values()])
    ax_f.plot(range(3), v.T, color="#B8C8D1", lw=0.75, marker="o", ms=2.4)
    means = v.mean(axis=0)
    ax_f.plot(range(3), means, color=TEAL, lw=1.8, marker="o", ms=4.5, zorder=5)
    for idx_m, mv in enumerate(means):
        ax_f.text(idx_m, mv + 0.9, f"{mv:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=INK)
    ax_f.set_xticks(range(3), ["SMFVI-GF", "+ Laplacian (0.02)", "SpaMosaic"])
    ax_f.set(xlim=(-0.35, 2.35), ylim=(0, max(v.max() + 2.5, 22)), ylabel=r"Fine-band $H_1$ Wasserstein")
    legend(fig, 122.5, [("Individual section (n=12)", "#9CB2BD", "o", "-"), ("Section mean", TEAL, "o", "-")], x=141)
    return fig


# ---------------------------------------------------------------------------
# Figure 3 | Atlas-scale computation, post-audit Xenium diagnosis & protein check
# ---------------------------------------------------------------------------


def make_fig3():
    fig = sheet(214)
    orig = receipt("m4b_atlas_scaling_stats.json")
    pilot = receipt("m4b_gf_replay.json")
    replay = receipt("m4b_retime/m4b_atlas_scaling_stats.json")
    sizes = replay["sizes"]
    series = [
        (pilot, "Pilot (flagged)", GOLD, "s", ":"),
        (orig, "Guarded (flagged)", RUST, "^", "--"),
        (replay, "Quiet launch (unflagged)", TEAL, "o", "-"),
    ]
    legend(fig, 11.5, [r[1:] for r in series])
    for i, (key, title, ylabel) in enumerate(
        [("wall_clock_sec", "Synthetic wall time (5k–250k)", "Workflow time (s)"),
         ("peak_rss_gib", "Synthetic peak memory", "Process peak RSS (GiB)")]
    ):
        panel(fig, 2 + 91 * i, 4.5, "ab"[i], title)
        ax = axbox(fig, 16 + 91 * i, 18.5, 68, 38, "y")
        for record, _, col, sym, ls in series:
            runs = sorted((r for r in record["trials"] if r["method"] == "SMFVI_GF"), key=lambda r: r["n"])
            ax.plot(sizes, [r[key] for r in runs], color=col, marker=sym, ls=ls, ms=4.3)
        ax.set_xscale("log")
        if i == 0:
            ax.set_yscale("log")
            ax.set_yticks([5, 10, 25, 50, 100, 250], ["5", "10", "25", "50", "100", "250"])
            ax.annotate("179.3 s", xy=(250000, 179.32), xytext=(95000, 200),
                        fontsize=7.0, fontweight="bold", color=TEAL,
                        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
        else:
            ax.set_ylim(0, 1.45)
            ax.annotate("1.232 GiB", xy=(250000, 1.232), xytext=(80000, 1.28),
                        fontsize=7.0, fontweight="bold", color=TEAL,
                        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))
        ax.set_xticks(sizes, ["5k", "25k", "100k", "250k"])
        ax.minorticks_off()
        ax.set(xlabel="Synthetic spots", ylabel=ylabel)

    # Panel c: completion & stop-reason matrix
    panel(fig, 2, 71, "c", "Workflow completion and stop-reason matrix")
    label(fig, 177, 71, "Completed cells show wall time (s)", MUTED, 7.0, align="right")
    methods = ["SMFVI_GF", "Original_SMFVI", "MEFISTO", "SpaMosaic", "SpatialGlue", "scVI"]
    for col, (record, title) in enumerate(((orig, "Guarded series"), (replay, "Quiet-launch replay"))):
        x0 = 44 + col * 71
        label(fig, x0 + 27, 78.5, title, TEAL if col else RUST, 8.0, True, "center")
        for j, n in enumerate(sizes):
            x = x0 + j * 17.4
            label(fig, x, 84, f"{n // 1000}k", MUTED, 7.4, align="center")
            for i, method in enumerate(methods):
                y = 90 + i * 6.0
                if col == j == 0:
                    label(fig, 4, y, "SMFVI-GF" if i == 0 else method.replace("_", " "), INK, 7.6, i == 0)
                (row,) = (r for r in record["trials"] if r["method"] == method and r["n"] == n)
                if row["status"] == "completed":
                    txt, color = f"{row['wall_clock_sec']:.1f}", INK if i else TEAL
                elif row["status"] == "timeout":
                    txt, color = "T", VIOLET
                else:
                    txt, color = {"preflight": ("G", MUTED), "host_pressure": ("P", RUST)}[row["guard"]]
                label(fig, x, y, txt, color, 7.5, i == 0 or txt.isalpha(), "center")
    for y_line in (87, 93.0, 123.5):
        fig.add_artist(Line2D([0.02, 0.98], [mm(fig, 0, y_line)[1]] * 2, transform=fig.transFigure, color=GRID, lw=0.65))
    label(fig, 4, 127.2, "G  Allocation guard (8 GiB)", MUTED, 7.2, True)
    label(fig, 68, 127.2, "P  Host memory pressure", RUST, 7.2, True)
    label(fig, 128, 127.2, "T  180 s external deadline", VIOLET, 7.2, True)

    # Panel d: Real 250k x 377 Xenium epoch-by-epoch diagnosis + post-audit stabilized trajectory
    panel(fig, 2, 136, "d", "Real 250k Xenium: locked vs. post-audit fix")
    orig_x = receipt("post_audit/xenium_diagnosis/xenium_original_trace.json")
    stab_x = receipt("post_audit/xenium_diagnosis/xenium_stabilized_trace.json")
    ep_o = [r["epoch"] for r in orig_x["epoch_traces"]]
    obj_o = [r["objective"] for r in orig_x["epoch_traces"]]
    anc_o = [max(r["anchor_loss"], 1e-4) for r in orig_x["epoch_traces"]]
    mse_o = [r["mse"] for r in orig_x["epoch_traces"]]
    ep_s = [r["epoch"] for r in stab_x["epoch_traces"]]
    obj_s = [r["objective"] for r in stab_x["epoch_traces"]]
    mse_s = [r["mse"] for r in stab_x["epoch_traces"]]

    ax_d = axbox(fig, 16, 151, 74, 50, "y")
    ax_d.plot(ep_o, obj_o, color=RUST, lw=1.7, marker="o", ms=3.2, label="Locked objective")
    ax_d.plot(ep_o, anc_o, color=GOLD, lw=1.1, ls=":", label="Locked anchor term")
    ax_d.plot(ep_o, mse_o, color=MUTED, lw=1.1, ls="--", label="Locked MSE")
    ax_d.plot(ep_s, obj_s, color=TEAL, lw=1.8, marker="s", ms=3.2, label="Post-audit stabilized")
    ax_d.axvline(8, color=RUST, ls=":", lw=0.8, alpha=0.7)
    ax_d.annotate(
        "Ep 8 onset\n" + r"($\|z\|$: 602$\rightarrow$60k)",
        xy=(8.0, 360.96),
        xytext=(1.6, 2.5e4),
        color=RUST,
        fontsize=6.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=RUST, lw=0.85, connectionstyle="arc3,rad=0.15"),
    )
    ax_d.annotate(
        f"Post-audit: {obj_s[-1]:.2f}\n(MSE {mse_s[-1]:.2f}, " + r"$\|z\|$=4.47)",
        xy=(19.0, obj_s[-1]),
        xytext=(11.0, 0.085),
        color=TEAL,
        fontsize=6.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85),
    )
    ax_d.set_yscale("log")
    ax_d.set(xlim=(0.6, 20.4), ylim=(1e-2, 4e6), xlabel="Training epoch (250,000 cells × 377 genes)", ylabel="Objective / component (log)")
    ax_d.set_xticks([1, 4, 8, 12, 16, 20])
    legend(fig, 144.5, [
        ("Locked obj.", RUST, "o", "-"),
        ("Locked MSE", MUTED, "", "--"),
        ("Post-audit stabilized", TEAL, "s", "-"),
    ], x=52)

    # Panel e: Held-out 282-channel protein alignment
    panel(fig, 97, 136, "e", "Withheld 282-channel protein alignment")
    rec = receipt("real_gate/protein.json")["sections"]
    ax_e = axbox(fig, 114, 151, 62, 50, "x")
    names = [
        (None, "Shuffle 95%", MUTED, "|"),
        ("pca", "RNA PCA", GOLD, "^"),
        ("coordinates_depth", "XY + depth", BLUE, "s"),
        ("gf", "SMFVI-GF", TEAL, "o"),
    ]
    for offset, (key, _, color, marker) in zip([0, -0.22, 0, 0.22], names, strict=True):
        vals = [r["alignment"]["within_tile_r"][key] if key else r["alignment"]["shuffle_p95"] for r in rec]
        ax_e.plot(vals, np.arange(4) + offset, marker, color=color, ms=4.5 if key else 9, mew=1.2)
    ax_e.set_yticks(range(4), [r["section"].replace("human", "").title() for r in rec])
    ax_e.set(ylim=(3.55, -0.55), xlim=(0, 0.175), xlabel="Mean within-tile Pearson r (282 proteins)")
    strip(ax_e)
    legend(fig, 144.5, [(*v[1:], "") for v in names], x=138, ncol=2)
    return fig


# ---------------------------------------------------------------------------
# Figure 4 | Sharp identifiability-resolution phase transition & source infeasibility
# ---------------------------------------------------------------------------


def make_fig4():
    fig = sheet(170)
    panel(fig, 2, 4.5, "a", r"Sharp mode-deficit transition $m_\star = \max(0, r - c)$")
    panel(fig, 95, 4.5, "b", "Source noise required across 375 designs")

    sub = [
        r for r in rows("m5/phase_diagram.csv.gz")
        if r["factor"] == "4" and r["seed"] == "101" and float(r["noise"]) == 0.05 and int(r["overlap"]) <= 34
    ]
    ax_a = axbox(fig, 16, 20, 70, 48, "y")
    styles = [("independent", "Independent", TEAL, "-"), ("duplicated", "Duplicated", BLUE, "-"), ("blind", "Blind", RUST, ":")]
    for family, _, color, ls in styles:
        tab = sorted([r for r in sub if r["family"] == family], key=lambda r: int(r["overlap"]))
        ax_a.step([int(r["overlap"]) for r in tab], [int(r["rank"]) for r in tab], where="post", lw=1.45, color=color, ls=ls)
    ax_a.plot([15], [16], "o", c=TEAL, ms=5)
    ax_a.plot([29], [16], "o", c=BLUE, ms=5)
    ax_a.text(13.8, 16.3, r"$m_\star = 15$", fontsize=6.8, color=TEAL, fontweight="bold", ha="right")
    ax_a.text(29.0, 16.5, "29", fontsize=6.8, color=BLUE, fontweight="bold", ha="center")
    ax_a.set(xlim=(0, 34), ylim=(0, 18.2), ylabel="Effective rank (4×4 block)", xlabel="Added measurement rows", yticks=[0, 4, 8, 12, 16])
    ax_a.set_xticks([0, 5, 10, 15, 20, 25, 29, 34])
    legend(fig, 12.5, [(n, c, "", ls) for _, n, c, ls in styles], x=47)

    # Conditioning gain inset inside Panel a (rank preserved at 16, yet ||L|| rises 1 -> 50)
    ax_in = fig.add_axes([*mm(fig, 56.5, 63.0), 27.5 / 180.0, 19.0 / (fig.get_figheight() * 25.4)])
    atten = np.array([1.0, 0.5, 0.2, 0.1, 0.05, 0.02])
    inv_gain = 1.0 / atten
    err_bnd = 0.05 * inv_gain
    ax_in.plot(inv_gain, err_bnd, color=RUST, marker="o", ms=2.8, lw=1.2)
    ax_in.axhline(0.25, color=TEAL, ls="--", lw=0.8)
    ax_in.set_xscale("log")
    ax_in.set_yscale("log")
    ax_in.set_title("Attenuated (rank=16)", fontsize=6.1, pad=2, color=INK, fontweight="bold")
    ax_in.set_xlabel(r"Gain $\|L\|$", fontsize=6.0, labelpad=1)
    ax_in.set_ylabel("Bound", fontsize=6.0, labelpad=1)
    ax_in.tick_params(labelsize=5.5, length=2)
    ax_in.set_facecolor("white")
    for sp in ("top", "right"):
        ax_in.spines[sp].set_visible(True)
        ax_in.spines[sp].set_color(GRID)

    # Panel b: Minimum required source noise across 375 unregistered designs
    designs = [r for r in rows("m5/designs.csv") if r["study"] == "cross"]
    assert len(designs) == 375 and sum(int(r["n_source_feasible"]) for r in designs) == 0
    ax_b = axbox(fig, 110, 20, 66, 48, "y")
    widths = [16, 32, 64, 128, 256]
    for j, w in enumerate(widths):
        group = [r for r in designs if int(r["width"]) == w]
        y_vals = [float(r["min_source_noise"]) for r in group]
        ax_b.scatter(j + np.linspace(-0.22, 0.22, len(y_vals)), y_vals, fc=RUST, s=7, alpha=0.5, lw=0)
        ax_b.plot([j - 0.30, j + 0.30], [min(y_vals)] * 2, c=INK, lw=1.6)
    ax_b.axhline(0.05, c=TEAL, ls="--", lw=1.0)
    ax_b.text(2.0, 0.068, r"Budget $\epsilon = 0.05$  (0 / 18,000 source-feasible)", color=TEAL, fontsize=6.9, fontweight="bold", ha="center")
    ax_b.set(xlim=(-0.6, 4.6), ylim=(0, None), xlabel="Shared genes", ylabel="Min. required source noise")
    ax_b.set_xticks(range(5), widths)
    legend(fig, 12.5, [("Design (75/width)", RUST, "o", ""), ("Width minimum", INK, "", "-"), ("Budget 0.05", TEAL, "", "--")], x=138)

    # Panels c & d: unregistered spatial correlation
    panel(fig, 2, 88, "c", "Unregistered cross-platform accuracy")
    panel(fig, 95, 88, "d", "Six specimens at 256 shared genes")
    results = [r for r in rows("m5/summary.csv") if r["study"] == "cross"]
    ax_c = axbox(fig, 16, 105, 67, 48, "y")
    m_styles = [
        ("SMFVI_GF", "SMFVI-GF", TEAL, "o"),
        ("GF_no_graph", "GF (no graph)", BLUE, "s"),
        ("Panel_ridge", "Panel ridge", RUST, "^"),
        ("Certified_design_TSVD", "TSVD", GOLD, "D"),
    ]
    for method, _, color, marker in m_styles:
        by_w = {int(r["width"]): float(r["r"]) for r in results if r["method"] == method}
        ax_c.plot(range(5), [by_w[w] for w in widths], color=color, marker=marker)
    ax_c.set_xticks(range(5), widths)
    ax_c.set(ylim=(0.13, 0.355), xlabel="Shared panel width (genes)", ylabel="Mean spatial Pearson r")
    legend(fig, 96.5, [(n, c, m, "-") for _, n, c, m in m_styles], x=48)

    ax_d = axbox(fig, 123, 103, 53, 50, "x")
    data256 = sorted([r for r in results if r["width"] == "256"], key=lambda r: -float(r["r"]))
    names_map = {k: n for k, n, *_ in m_styles}
    names_map.update(Overlap_depth="Overlap depth", Shuffled_source="Shuffled source", SpaMosaic="SpaMosaic")
    for j, r in enumerate(data256):
        k = r["method"]
        col = next((c for name, _, c, _ in m_styles if name == k), MUTED)
        ci(ax_d, j, r["r"], r["r_lo"], r["r_hi"], col)
    ax_d.axvline(0, ls="--", color=MUTED, lw=0.8)
    ax_d.set_yticks(range(len(data256)), [names_map.get(d["method"], d["method"]) for d in data256])
    ax_d.set(ylim=(len(data256) - 0.45, -0.55), xlabel="Spatial Pearson r (95% cluster CI)")
    strip(ax_d)
    return fig


# ---------------------------------------------------------------------------
# Figure 5 | Spatial registration does not restore source feasibility
# ---------------------------------------------------------------------------


def make_fig5():
    fig = sheet(215)
    panel(fig, 2, 4.5, "a", "Registered coarsening hidden-gene r")
    panel(fig, 97, 4.5, "b", "Paired differences (all Holm P = 0.1875)")
    data = receipt("m5b_registered_superres_stats.json")
    sub = [r for r in data["groups"] if r["width"] == 0 and r["tissue"] != "all"]
    titles = {"GSE263333_E13": "E13", "humantonsil": "Tonsil", "humanspleen": "Spleen"}
    ytick = [f"{titles[r['tissue']]}  {r['factor']}×" for r in sub]
    styles = [("Coarse", MUTED, "D"), ("Panel ridge", GOLD, "^"), ("Original SMFVI", RUST, "s"), ("SMFVI-GF", TEAL, "o")]
    legend(fig, 12.2, [(n, c, m, "") for n, c, m in styles])

    for k in range(2):
        ax = axbox(fig, 25 + 91 * k, 20.0, 61, 46, "x")
        ax.axhspan(3.5, 5.5, color="#FBF1EC", zorder=-1)
        for i, g in enumerate(sub):
            for j, (method, (_, color, marker)) in enumerate(zip(data["models"], styles, strict=True)):
                if k == 0:
                    ax.plot(g["models"][method]["spatial_r"], i + (j - 1.5) * 0.16, marker, c=color, ms=4.5, mec="white", mew=0.4)
                elif j < 3:
                    (r,) = (r for r in g["paired"] if r["endpoint"] == "spatial_r" and r["baseline"] == method)
                    assert r["p_holm"] == 0.1875
                    ci(ax, i + (j - 1) * 0.23, r["difference"], r["ci_low"], r["ci_high"], color, marker)
        ax.set_yticks(range(6), ytick)
        ax.set_ylim(5.5, -0.5)
        if k == 0:
            ax.set_xlabel("Spatial Pearson r (pooled 40 & 80 genes)")
            ax.set_xlim(0, 0.80)
        else:
            ax.axvline(0, ls="--", c=INK, lw=0.85)
            ax.set_xlabel("GF − comparator (95% fold CI)")
        strip(ax)

    label(fig, 90, 82.0, "Source feasibility: 0 / 25,200 gene–design pairs (0 / 12,600 at 2×2 and 3×3)   •   Original SMFVI led all 6 spatial-r rows", RUST, 7.1, True, align="center")

    panel(fig, 2, 92, "c", "Held-out native tissue expression versus reconstructions")
    label(fig, 177, 92, "2 × 2 binning  •  80 shared genes  •  seed 101", MUTED, 7.3, align="right")
    cmap = LinearSegmentedColormap.from_list("expression", ["#243B82", "#4297BC", "#F7F7EE", "#E99C49", "#A32A25"]).with_extremes(bad="#D1DCE1")
    side = 26.4
    col_labels = ["Measured", "Coarse", "Panel ridge", "Original SMFVI", "SMFVI-GF"]
    for j, name in enumerate(col_labels):
        label(fig, 42 + j * 30.3, 101, name, TEAL if j == 4 else INK, 8.0, True, "center")
    with np.load(RES / "m5b/marker_maps.npz", allow_pickle=False) as z:
        for i, (tissue, gene, pitch) in enumerate([("GSE263333_E13", "Myh3", 50), ("humantonsil", "IGKC", 25), ("humanspleen", "CD74", 25)]):
            key = f"{tissue}_q2_m80"
            values = z[key + "_values"][:, data["markers"][tissue].index(gene)]
            ij = np.floor(z[key + "_xy"] / pitch).astype(int)
            top = 105.5 + i * 30.8
            label(fig, 4, top + 6, titles[tissue], MUTED, 7.8)
            label(fig, 4, top + 11.5, gene, INK, 8.8, True)
            label(fig, 4, top + 17.5, f"{pitch} µm pitch", MUTED, 7.3)
            for j in range(5):
                ax = axbox(fig, 42 + 30.3 * j - side / 2, top, side, side)
                grid_img = np.full((50, 50), np.nan)
                grid_img[ij[:, 1], ij[:, 0]] = values[:, j]
                ax.imshow(grid_img, interpolation="none", vmin=-1.5, vmax=1.5, cmap=cmap)
                ax.set_axis_off()
                bar_len = 250.0 / pitch
                ax.plot([1.5, 1.5 + bar_len], [47.2, 47.2], c="white", lw=3.6, solid_capstyle="butt")
                ax.plot([1.5, 1.5 + bar_len], [47.2, 47.2], c=INK, lw=1.6, solid_capstyle="butt")
    label(fig, 4, 205, "Expression z-score", INK, 7.8, True)
    ax_cb = axbox(fig, 36, 203.2, 46, 3.2)
    fig.colorbar(mpl.cm.ScalarMappable(mpl.colors.Normalize(-1.5, 1.5), cmap), cax=ax_cb, orientation="horizontal", ticks=[-1.5, 0, 1.5])
    label(fig, 177, 205, "Gray = absent site   •   Scale bars = 250 µm", MUTED, 7.5, align="right")
    return fig


# ---------------------------------------------------------------------------
# Figure 6 | Graph-perturbation sensitivity & locked external clinical transfer
# ---------------------------------------------------------------------------


def make_fig6():
    fig = sheet(185)
    panel(fig, 2, 4.5, "a", r"GSE293065 site AUC & post-audit $L_{\mathrm{reg}}$")
    panel(fig, 95, 4.5, "b", r"25-section partition ARI under $10^{-12}$ cutoff")

    graph = rows("m6/graph_sensitivity.csv")
    post_g = receipt("post_audit/graph_stability/graph_stability_summary.json")
    methods = ["SMFVI_GF", "PCA", "scVI", "SpaMosaic", "MEFISTO", "MISO"]
    names_a = ["SMFVI-GF", *methods[1:], r"GF+$L_{\mathrm{reg}}$ ($10^{-2}$)*", r"GF+$L_{\mathrm{reg}}$ ($10^{-1}$)*"]
    reg_01 = post_g["regularized_laplacian"]["lambda_0.01"]
    reg_10 = post_g["regularized_laplacian"]["lambda_0.1"]

    legend(fig, 12.2, [
        ("Earlier rule", RUST, "^", ""),
        ("Canonical rule", TEAL, "o", ""),
        (r"Post-audit $L_{\mathrm{reg}}$*", BLUE, "D", ""),
    ], x=50)
    label(fig, 144, 12.2, "*Post-audit self-loop regularization (GSE293065 only)", BLUE, 6.9, True, align="center")

    ax_a = axbox(fig, 33, 19.5, 53, 50, "x")
    ax_b = axbox(fig, 123, 19.5, 53, 50, "x")
    ax_a.axhspan(5.5, 7.5, color="#EBF3FA", zorder=-1)
    ax_b.axhspan(5.5, 7.5, color="#EBF3FA", zorder=-1)

    for i, method in enumerate(methods):
        (r,) = (r for r in graph if r["method"] == method)
        prior, canon = float(r["prior_lopo_auc"]), float(r["canonical_lopo_auc"])
        ax_a.plot([prior, canon], [i, i], color="#A6B9C5", lw=1.25)
        ax_a.plot(prior, i, "^", color=RUST, ms=4.5)
        ax_a.plot(canon, i, "o", color=TEAL, ms=4.3)
        ari = float(r["state_ari"])
        ax_b.barh(i, ari, height=0.48, color=RUST if i == 0 else "#8AA3B4")
        ax_b.text(ari + 0.025, i, f"{ari:.2f}", va="center", fontsize=7.2, color=RUST if i == 0 else INK, fontweight="bold" if i == 0 else "normal")

    for idx_r, reg_d in ((6, reg_01), (7, reg_10)):
        ax_a.plot(reg_d["lopo_auc"], idx_r, "D", color=BLUE, ms=4.6)
        ax_a.text(reg_d["lopo_auc"] + 0.025, idx_r, f"{reg_d['lopo_auc']:.4f}", va="center", fontsize=6.8, color=BLUE, fontweight="bold")
        ari_r = reg_d["state_ari_under_cutoff_perturbation"]
        ax_b.barh(idx_r, ari_r, height=0.48, color=BLUE)
        ax_b.text(ari_r + 0.025, idx_r, f"{ari_r:.2f}", va="center", fontsize=7.2, color=BLUE, fontweight="bold")

    for ax in (ax_a, ax_b):
        ax.set_yticks(range(8), names_a)
        ax.set_ylim(7.6, -0.6)
        strip(ax)
    ax_a.set(xlim=(0.48, 1.02), xlabel="Primary vs. lung LOPO AUC")
    ax_a.axvline(0.5, color=MUTED, lw=0.8, ls="--")
    ax_b.set(xlim=(0, 1.18), xlabel="Adjusted Rand index (ARI)")
    ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1.0])

    # Panels c & d: Pre-locked external survival & 5-yr metastasis (100% immutable)
    panel(fig, 2, 87, "c", "Locked overall survival (TARGET-OS & GSE21257)")
    panel(fig, 95, 87, "d", "Locked 5-year metastasis (GSE21257)")
    clin_methods = [*methods, "Pseudobulk", "Proliferation"]
    clin_names = ["SMFVI-GF", *methods[1:], "Pseudobulk", "Proliferation"]
    cox = [r for r in rows("m6/cox.csv") if r["model"] == "univariate"]
    auc_rows = rows("m6/metastasis.csv")

    ax_c = axbox(fig, 27, 105, 59, 64, "x")
    ax_d = axbox(fig, 118, 105, 58, 64, "x")
    legend(fig, 96, [("TARGET-OS (n=86, 29 deaths)", BLUE, "o", "-"), ("GSE21257 (n=53, 23 deaths)", TEAL, "s", "-")], x=52)
    label(fig, 145, 96, "34 cases & 19 controls  •  95% DeLong CIs", MUTED, 7.1, align="center")

    for ax in (ax_c, ax_d):
        ax.axhspan(-0.5, 0.5, color="#E2F2EF", zorder=-1)
        ax.set_yticks(range(8), clin_names)
        ax.set_ylim(7.55, -0.55)
        strip(ax)

    for i, method in enumerate(clin_methods):
        for j, (cohort, col, mk) in enumerate([("TARGET-OS", BLUE, "o"), ("GSE21257", TEAL, "s")]):
            (r,) = (v for v in cox if v["cohort"] == cohort and v["signature"] == method)
            ci(ax_c, i + 0.30 * (j - 0.5), r["hr"], r["lower"], r["upper"], col, mk)
        (r,) = (v for v in auc_rows if v["signature"] == method)
        ci(ax_d, i, r["auc"], r["lower"], r["upper"], RUST if method == "Proliferation" else TEAL)

    ax_c.set_xscale("log")
    ax_c.set_xticks([0.5, 0.7, 1.0, 1.5, 2.0, 2.5], ["0.5", "0.7", "1", "1.5", "2", "2.5"])
    ax_c.minorticks_off()
    ax_c.axvline(1.0, color=INK, ls="--", lw=0.85)
    ax_c.set(xlim=(0.43, 2.75), xlabel="Hazard ratio per SD (95% Wald CI, log)")
    ax_d.axvline(0.5, color=INK, ls="--", lw=0.85)
    ax_d.set(xlim=(0.20, 0.90), xlabel="5-year metastasis AUC (fixed direction)")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", type=int, choices=range(1, 7), nargs="+", default=range(1, 7))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--png-dir", type=Path, default=None, help="Optional PNG export dir for visual QA")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.png_dir:
        args.png_dir.mkdir(parents=True, exist_ok=True)
    makers = (make_fig1, make_fig2, make_fig3, make_fig4, make_fig5, make_fig6)
    for num in args.only:
        fig = makers[num - 1]()
        dest = args.out / f"Fig{num}_NMI.pdf"
        fig.savefig(dest, metadata={"Title": f"Figure {num} | Nature Machine Intelligence", "CreationDate": None})
        if args.png_dir:
            fig.savefig(args.png_dir / f"Fig{num}_NMI.png", dpi=220)
        print(f"Wrote {dest}")
        plt.close(fig)


if __name__ == "__main__":
    main()
