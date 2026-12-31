#!/usr/bin/env python3
"""Render the four M4b panels from the published measurements, without refitting."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

for name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/m4b_atlas_scaling_stats.json"
TARGET = ROOT / "figures/fig_m4b_atlas_scaling"
W, H = 576, 582  # typographic points
INK, GRAY, HAIR, PALE = "#132e41", "#445b68", "#cdd9de", "#eff4f5"
TEAL, BLUE, PURPLE, OCHRE = "#00766d", "#3565ae", "#754a9f", "#b76413"
GF = "SMFVI_GF"
# The x offsets in points keep markers with nearly identical y values distinct.
METHODS = {
    GF: ("SMFVI-GF", TEAL, "o", 0),
    "Original_SMFVI": ("Original SMFVI", "#495574", "s", -5),
    "MEFISTO": ("MEFISTO", OCHRE, "D", 0),
    "SpaMosaic": ("SpaMosaic", BLUE, "^", -7),
    "SpatialGlue": ("SpatialGlue", "#bd4564", "P", 5),
    "scVI": ("scVI", PURPLE, "v", 7),
}
STATUS = {
    "completed": ("✓", TEAL, "Completed, plotted in both panels"),
    "preflight": ("G", "#a1384c", "OOM guard for allocations above 8 GiB"),
    "host_pressure": ("P", "#9b5611", "Host memory pressure and rising swap"),
    "timeout": ("T", PURPLE, "External process timed out after 180 s"),
    "watchdog": ("R", "#a1384c", "Live RSS reached the 8 GiB limit"),
    "allocation": ("M", "#a1384c", "Memory allocation failed"),
    "failed": ("F", INK, "Worker failed"),
}
PHASES = {
    "graph_chebyshev": ("Graph + Chebyshev heat", "#e49a32"),
    "training": ("20 epochs + RFF-HSIC", TEAL),
    "inference_audit": ("Inference + audit", "#4a77c6"),
    "landmark_ph": ("Stratified H₀/H₁ (512 landmarks)", "#84569d"),
}


def measurements():
    stats = json.loads(SOURCE.read_text())
    rows = {(r["method"], r["n"]): r for r in stats["trials"]}
    sizes = stats["sizes"]
    with SOURCE.with_name("m4b_atlas_scaling_runs.csv").open() as f:
        csv_rows = list(csv.DictReader(f))
    assert len(rows) == len(csv_rows) == len(sizes) * len(METHODS)
    for item in csv_rows:
        r = rows[item["method"], int(item["n"])]
        assert r["status"] == item["status"]
        for field in ("wall_clock_sec", "peak_rss_gib"):
            assert r[field] == float(item[field])
    return stats, rows


def label(fig, x, y, s, size=8.8, *, bold=False, color=INK, align="left", mono=False):
    return fig.text(
        x / W,
        1 - y / H,
        s,
        size=size,
        va="center",
        ha=align,
        color=color,
        weight="bold" if bold else "normal",
        family="DejaVu Sans Mono" if mono else "DejaVu Sans",
    )


def line(fig, x1, y1, x2, y2, color=HAIR, width=0.65):
    fig.add_artist(
        Line2D(
            [x1 / W, x2 / W],
            [1 - y1 / H, 1 - y2 / H],
            color=color,
            linewidth=width,
            transform=fig.transFigure,
        )
    )


def rect(fig, x, y, w, h, color):
    fig.add_artist(
        Rectangle(
            (x / W, 1 - (y + h) / H),
            w / W,
            h / H,
            facecolor=color,
            transform=fig.transFigure,
            edgecolor="none",
            zorder=0,
        )
    )


def panel(fig, x, y, letter, title):
    label(fig, x, y, f"({letter})", size=11.6, bold=True, color=TEAL)
    label(fig, x + 24, y, title, size=11.6, bold=True)


def scaling(fig, stats, rows, memory=False):
    sizes = stats["sizes"]
    x = 302 if memory else 16
    scale = "beta" if memory else "alpha"
    key = "peak_rss_gib" if memory else "wall_clock_sec"
    slope = stats["exponents"][GF][scale]
    if memory:
        panel(fig, x, 17, "b", "Peak RSS on macOS")
        subtitle = rf"SMFVI-GF RSS  ∝  $N^{{{slope:.3f}}}$   ·   process peak"
    else:
        panel(fig, x, 17, "a", "End-to-end wall time")
        subtitle = rf"SMFVI-GF time  ∝  $N^{{{slope:.3f}}}$   ·   four sizes"
    label(fig, x, 36, subtitle, 9, color=TEAL)
    ax = fig.add_axes([(x + 35) / W, 1 - 190 / H, 219 / W, 136 / H])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3500, 345000)
    ax.set_ylim((0.32, 10.5) if memory else (1.93, 330))
    yticks = [0.4, 0.6, 1, 2, 4, 8] if memory else [2, 5, 10, 20, 50, 100, 200]
    ax.set_yticks(yticks, labels=[str(y) for y in yticks])
    ax.set_xticks(sizes, labels=[f"{n // 1000}k" for n in sizes])
    ax.set_ylabel("GiB" if memory else "Seconds", labelpad=4)
    ax.set_xlabel("Spots", labelpad=3)
    ax.tick_params(length=0, pad=4.5, labelsize=8.6)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[:].set_visible(False)
    ax.spines[["left", "bottom"]].set_visible(True)
    ax.set_axisbelow(True)
    ax.grid(axis="y", c="#dce5e8", lw=0.55)
    ax.grid(axis="x", c=PALE, lw=0.5)
    if memory:
        # Reference slopes only, both anchored to the two-matrix cost at 5k.
        base = 2 * 8 * sizes[0] ** 2 / 2**30
        for power, text, tone, n in ((2, "O(N²)", "#9f4d2a", 12100), (1, "O(N)", GRAY, 50500)):
            ax.plot(
                [sizes[0], sizes[0] * (8 / base) ** (1 / power)],
                [base, 8],
                color=tone,
                lw=0.95,
                ls=(0, (3, 2.5)),
                zorder=1,
            )
            ax.annotate(
                text,
                xy=(n, base * (n / sizes[0]) ** power),
                xytext=(-15 if power == 2 else -11, 7),
                textcoords="offset points",
                ha="center",
                fontsize=8.3,
                color=tone,
                bbox={"fc": "white", "ec": "none", "pad": 0.7},
            )
        ax.axhline(8, lw=0.75, color="#a86868", ls=(0, (2, 2)))
        ax.text(305000, 6.1, "8 GiB cap", ha="right", fontsize=8, color="#934448")
    for method, (_, color, marker, offset) in METHODS.items():
        done = [rows[method, n] for n in sizes if rows[method, n]["status"] == "completed"]
        if not done:
            continue
        ns, ys = [r["n"] for r in done], [r[key] for r in done]
        shift = ScaledTranslation(offset / 72, 0, fig.dpi_scale_trans)
        if method == GF:
            intercept = sum(
                math.log(y) - slope * math.log(n) for n, y in zip(ns, ys, strict=True)
            ) / len(ns)
            extremes = [min(ns), max(ns)]
            ax.plot(
                extremes,
                [math.exp(intercept) * n**slope for n in extremes],
                color=TEAL,
                lw=1.65,
                zorder=2,
            )
            ax.annotate(
                f"{ys[-1]:.3f} GiB" if memory else f"{ys[-1]:.1f} s",
                (ns[-1], ys[-1]),
                xytext=(-1, 9) if memory else (0, 7),
                ha="right",
                textcoords="offset points",
                color=TEAL,
                weight="bold",
                fontsize=8.7,
                zorder=6,
            )
        ax.plot(
            ns,
            ys,
            color=color,
            marker=marker,
            mew=0.65,
            mec="white",
            ms=6.8,
            lw=1.1,
            linestyle="none" if method == GF else "-",
            transform=ax.transData + shift,
            zorder=5 if method == GF else 4,
        )


def outcomes(fig, stats, rows):
    sizes = stats["sizes"]
    line(fig, 16, 229, 560, 229)
    label(fig, 16, 241, "Method", bold=True)
    xs = [136, 176, 216, 256]
    for x, n in zip(xs, sizes, strict=True):
        label(fig, x, 241, f"{n // 1000}k", 8.6, bold=True, align="center")
    shown = set()
    for i, (method, (name, color, shape, _)) in enumerate(METHODS.items()):
        y = 257 + 14 * i
        if i % 2 == 0:
            rect(fig, 13, y - 6.8, 264, 13.6, "#f2f6f7")
        fig.add_artist(
            Line2D(
                [21 / W],
                [1 - y / H],
                marker=shape,
                ms=6.3,
                color=color,
                mec="white",
                mew=0.4,
                transform=fig.transFigure,
            )
        )
        label(fig, 32, y, name, 8.6, color=color, bold=method == GF)
        for x, n in zip(xs, sizes, strict=True):
            r = rows[method, n]
            key = r["guard"] if r["status"] == "oom_guard" else r["status"]
            shown.add(key)
            symbol, tone, _ = STATUS[key]
            label(fig, x, y, symbol, 9.3, color=tone, bold=True, align="center")
    label(fig, 302, 241, "Trial outcomes", bold=True)
    keys = [k for k in STATUS if k in shown]
    for i, key in enumerate(keys):
        symbol, tone, meaning = STATUS[key]
        y = 257 + min(14, 45 / max(1, len(keys) - 1)) * i
        label(fig, 306, y, symbol, 9.3, color=tone, bold=True, align="center")
        label(fig, 320, y, meaning, 8.5)
    label(fig, 302, 315, "Guides meet at 0.37 GiB (two 5k × 5k float64 arrays).", 8, color=GRAY)
    label(fig, 302, 327, "Small horizontal offsets separate nearby markers.", 8, color=GRAY)
    line(fig, 16, 342, 560, 342)


def breakdown(fig, trial):
    panel(fig, 16, 361, "c", "SMFVI-GF at 250,000 spots")
    total = trial["wall_clock_sec"]
    label(fig, 16, 392, f"{total:.2f} s", 20, bold=True, color=TEAL)
    label(fig, 274, 392, f"{trial['peak_rss_gib']:.3f} GiB peak", 10, align="right")
    x = 16
    for key, (_, color) in PHASES.items():
        width = 258 * trial["phase_seconds"][key] / total
        rect(fig, x, 412, width, 12, color)
        x += width
    for x, name, align in (
        (16, "Phase", "left"),
        (222, "Seconds", "right"),
        (274, "Share", "right"),
    ):
        label(fig, x, 440, name, 8.5, bold=True, align=align)
    line(fig, 16, 449, 274, 449)
    for i, (key, (name, color)) in enumerate(PHASES.items()):
        y = 462 + 19 * i
        t = trial["phase_seconds"][key]
        rect(fig, 16, y - 3.2, 6.4, 6.4, color)
        label(fig, 29, y, name, 8.4)
        label(fig, 222, y, f"{t:.2f}", align="right")
        label(fig, 274, y, f"{t / total:.1%}", align="right")
    line(fig, 16, 531, 274, 531)
    train, ph = trial["training"], trial["ph"]
    label(
        fig,
        16,
        545,
        f"{train['spot_visits']:,} spot visits over {train['steps']:,} updates",
        8.6,
        bold=True,
    )
    label(
        fig,
        16,
        561,
        f"Ripser found {ph['h0_finite']} finite H₀ and {ph['h1_finite']} finite H₁ bars.",
        8.6,
        color=GRAY,
    )


def schema(fig, trial):
    panel(fig, 302, 361, "d", "scverse API and audited outputs")
    for x, entry, call in (
        (302, "AnnData", "fit_anndata(adata)"),
        (434, "SpatialData", "fit_spatialdata(sdata)"),
    ):
        rect(fig, x, 379, 126, 40, "#e6f4f1")
        label(fig, x + 63, 391, entry, 9.5, bold=True, align="center", color=TEAL)
        label(fig, x + 63, 406, call, 8.3, mono=True, align="center")
        line(fig, x + 63, 419, x + 63, 427, TEAL, 0.85)
    line(fig, 365, 427, 497, 427, TEAL, 0.85)
    fig.add_artist(
        FancyArrowPatch(
            (431 / W, 1 - 426 / H),
            (431 / W, 1 - 438 / H),
            arrowstyle="-|>",
            color=TEAL,
            lw=0.9,
            mutation_scale=8,
            transform=fig.transFigure,
        )
    )
    label(fig, 431, 445, "Annotated AnnData", 9.5, align="center", bold=True)
    for y, key, name in (
        (465, "obsm", "X_smfvi_gf"),
        (480, "", "X_smfvi_gf_bio"),
        (498, "layers", "smfvi_gf_reconstructed"),
        (516, "uns", "smfvi_gf"),
    ):
        label(fig, 304, y, key, 8.5, mono=True, bold=True, color=TEAL)
        label(fig, 355, y, name, 8.6, mono=True)
    label(fig, 560, 498, "optional", 8, color=GRAY, align="right")
    line(fig, 302, 531, 560, 531)
    mantissa, power = f"{trial['c2nl_max_abs_error']:.2e}".split("e")
    label(
        fig,
        302,
        545,
        rf"C2-NL max |mean| = $\mathbf{{{float(mantissa):.2f}\times10^{{{int(power)}}}}}$",
        8.6,
        bold=True,
    )
    label(
        fig,
        302,
        561,
        rf"{trial['c2nl_rows']:,} rows checked   ·   C1 {trial['c1']['status']}   ·   $\Delta_{{\rm ID}}$ audit",
        8.4,
        color=GRAY,
    )


def main():
    stats, rows = measurements()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": "#91a7af",
            "axes.linewidth": 0.65,
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "smfvi-gf-m4b",
            "savefig.facecolor": "white",
        }
    )
    fig = plt.figure(figsize=(W / 72, H / 72), dpi=150, layout="none")
    scaling(fig, stats, rows)
    scaling(fig, stats, rows, True)
    outcomes(fig, stats, rows)
    trial = rows[GF, 250000]
    breakdown(fig, trial)
    schema(fig, trial)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(TARGET.with_suffix(".png"), dpi=300)
    fig.savefig(TARGET.with_suffix(".pdf"), dpi=300, metadata={"CreationDate": None})
    svg = TARGET.with_suffix(".svg")
    fig.savefig(svg, dpi=300, metadata={"Date": None})
    svg.write_text("\n".join(row.rstrip() for row in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
