#!/usr/bin/env python3
"""Generate the four M2 figures from scored files only. No model is fitted here."""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
os.environ.setdefault("SOURCE_DATE_EPOCH", "1798675200")

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smfvi_ft.m2.protocol import MUX, RESULTS, ROOT
from smfvi_ft.m2.evaluation import (EXTERNAL, GF, ORIGINAL, RIDGE, PATIENT_GF, JOINT_GF, MAIN)

INK = "#142f38"
SUB = "#4a636c"
GRID = "#d5e0df"
GREEN = "#006856"
RUST = "#b55327"
BLUE = "#365d99"
LIGHT = "#e2f1eb"
OFF = "#f4f7f6"
FIG = ROOT / "results/figures"
NAMES = {
    GF: "SMFVI-GF", JOINT_GF: "SMFVI-GF · C1", PATIENT_GF: "SMFVI-GF · 48 slides",
    ORIGINAL: "Original SMFVI*", RIDGE: "Spatial ridge", "SpatialGlue_3M": "SpatialGlue 3M",
    "Unintegrated_PCA": "Unintegrated PCA", "scVI_IDW8": "scVI + IDW8", "MEFISTO_GP": "MEFISTO GP",
    "Support_Gene_Mean": "Support mean", "Support_Spatial_IDW8": "Support IDW8",
    "Support_Spatial_Ridge": "Support ridge",
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "font.weight": "normal",
    "xtick.color": SUB, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": GRID, "svg.fonttype": "none", "pdf.fonttype": 42,
    "svg.hashsalt": "smfvi-m2", "savefig.facecolor": "white",
})


def label(key):
    return NAMES.get(key, key)


def csv(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def rule(fig, x, y, x2, y2, color=GRID, width=1):
    fig.add_artist(Line2D([x, x2], [y, y2], transform=fig.transFigure,
                          linewidth=width, color=color, zorder=-1))


def canvas(code, title, sub, height=8.45):
    fig = plt.figure(figsize=(12.7, height), facecolor="white")
    fig.text(.043, .952, f"SMFVI-GF     /     {code}     ·     OFFICIAL BENCHMARKS",
             fontsize=9.4, color=GREEN, weight="bold")
    rule(fig, .043, .934, .957, .934, INK, 1.15)
    fig.text(.043, .883, title, fontsize=21, fontfamily="DejaVu Serif", color=INK)
    fig.text(.043, .845, sub, fontsize=10.6, color=SUB)
    return fig


def export(fig, stem, alt):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for ext in ("png", "svg", "pdf"):
        metadata = {"Title": alt}
        if ext == "pdf":
            metadata.update(CreationDate=None, ModDate=None)
        if ext == "svg":
            metadata["Date"] = None
        path = FIG / f"m2_{stem}.{ext}"
        fig.savefig(path, dpi=300, metadata=metadata)
        if ext == "svg":
            content = "\n".join(line.rstrip() for line in path.read_text().splitlines())
            # Preserve editable labels on machines without Matplotlib's bundled fonts.
            content = content.replace("font-family: 'DejaVu Sans'", "font-family: 'DejaVu Sans', Arial, sans-serif")
            content = content.replace("font-family: 'DejaVu Serif'", "font-family: 'DejaVu Serif', Georgia, serif")
            path.write_text(content.rstrip() + "\n")
    plt.close(fig)


def footer(fig, line1, line2):
    rule(fig, .043, .09, .957, .09)
    fig.text(.043, .059, line1, color=SUB, fontsize=9.6)
    fig.text(.043, .031, line2, color=SUB, fontsize=9.6)


def text_table(fig, data, methods, cols, titles, formats, x, top, dy, *,
               highlighted=(GF,), colors=None, font=10.5):
    for i, (cx, header) in enumerate(zip(x, ["Method"] + titles, strict=True)):
        fig.text(cx, top, header, ha="center" if i else "left", va="center", fontsize=9.8,
                 fontweight="bold", color=SUB)
    rule(fig, .043, top-dy*.52, .957, top-dy*.52, GRID)
    for j, m in enumerate(methods):
        y = top - (j+1)*dy
        color = GREEN if m in highlighted else INK
        if m in highlighted or j % 2 == 1:
            shade = LIGHT if m in highlighted else OFF
            fig.add_artist(Rectangle((.043, y-dy*.47), .914, dy*.94, transform=fig.transFigure,
                                     facecolor=shade, edgecolor="none", zorder=-2))
        weight = "bold" if m in highlighted else "normal"
        fig.text(x[0], y, label(m), va="center", fontsize=font, weight=weight, color=color)
        for col, fmt, xx in zip(cols, formats, x[1:], strict=True):
            value = data.loc[m, col]
            colcolor = colors(col, value, color) if colors else color
            txt = fmt(value) if np.isfinite(value) else "—"
            fig.text(xx, y, txt, ha="center", va="center", weight=weight, fontsize=font, color=colcolor)


def reconstruction():
    df = csv("paired_summary")
    df = df[(df.cohort == "untouched_12_all") & (df.weighting == "matched")].set_index("family")
    tests = csv("paired_tests").set_index(["metric", "family"])
    fig = canvas("M2A", "RNA reconstruction across 12 untouched sections",
                 "Seven spatial CITE-seq sections, four DBiT sections and one E13 embryo. Each section contributes equally.")
    cols = ["RMSE ↓", "Spatial r ↑", "Within-tile r ↑", "Fine r ↑"]
    text_table(fig, df, [GF, *EXTERNAL, ORIGINAL, RIDGE], MAIN, cols, ["{:.4f}".format]*4,
               [.058, .36, .526, .694, .872], .794, .0365)
    fig.text(.043, .435, "Paired advantage of SMFVI-GF", fontsize=13.2, weight="bold")
    fig.text(.043, .403, "Intervals use 10,000 section resamples. Positive values favor GF. Filled dots pass the 20-test Holm correction.",
             fontsize=9.8, color=SUB)
    for j, (key, title) in enumerate(zip(MAIN, cols, strict=True)):
        ax = fig.add_axes([.235+.184*j, .16, .157, .185])
        ax.axvline(0, color="#7d9394", lw=.95, ls="--")
        ax.set_ylim(4.55, -.55)
        ax.set_yticks(np.arange(5), list(EXTERNAL) if not j else [])
        for y in range(5):
            ax.axhline(y, color="#eef2f1", lw=.7, zorder=0)
        for i, m in enumerate(EXTERNAL):
            row = tests.loc[(key, m)]
            d = row.gf_minus_method
            lo, hi = row.ci95_low, row.ci95_high
            if key == "rmse":
                d, lo, hi = -d, -hi, -lo
            color = GREEN if d > 0 else RUST
            ax.plot([lo, hi], [i, i], color=color, lw=1.9, solid_capstyle="round")
            ax.scatter(d, i, s=38, facecolor=color if row.p_holm < .05 else "white",
                       edgecolor=color, linewidth=1.4, zorder=3)
        heading = "RMSE (asinh scale)" if key == "rmse" else title.rsplit(" ", 1)[0]
        ax.set_title(heading, fontsize=10, fontweight="bold", pad=8)
        ax.margins(x=.12)
        if key == "rmse":
            # One large stress-test contrast would otherwise conceal the other intervals.
            ax.set_xscale("asinh", linear_width=.015)
            ax.set_xticks([0., .02, .1, .8], ["0", "0.02", "0.10", "0.80"])
            ax.minorticks_off()
            ax.set_xlim(-.004, 1.06)
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.tick_params(axis="y", length=0, labelsize=9.4, pad=10)
        ax.tick_params(axis="x", color=GRID, length=3, labelsize=8.4)
    footer(fig, "SpatialGlue and MISO use ridge. totalVI is a stress test. The embryo uses SpatialGlue 3M and MultiVI. * Matched local reference.",
           "MEFISTO has 124 matched fits for RMSE. One is spatially constant, so the correlation contrasts use 123 fits on both sides.")
    export(fig, "reconstruction", "M2A. Matched section-level reconstruction means and paired intervals")


def marker_maps():
    scores = csv("markers")
    scores = scores[scores.tissue == MUX].set_index(["gene", "model"])
    summary = csv("paired_sections")
    df = summary[summary.tissue == MUX].set_index("model")
    methods = ["truth", GF, "SpaMosaic", "SpatialGlue_3M", "MISO", "MultiVI", "MEFISTO"]
    fig = canvas("M2B", "Spatial RNA patterns in the E13 embryo",
                 "GSE263333  ·  2,133 spots with H3K4me3 and H3K27me3 as observed inputs. Captions give out-of-fold spatial r.", 9.25)
    with np.load(RESULTS / "marker_maps.npz", allow_pickle=False) as z:
        xx, yy = z[MUX+"__xy"].astype(int).T
        x0, step, w = .124, .1207, .108
        h = w * fig.get_figwidth()/fig.get_figheight()
        for j, m in enumerate(methods):
            fig.text(x0+j*step+w/2, .794, "Measured" if m == "truth" else label(m), ha="center",
                     fontsize=10, weight="bold", color=GREEN if m == GF else INK)
        for i, gene in enumerate(("Myh3", "Ttn", "Map2")):
            y = .622 - i*.192
            prefix = MUX + "__" + gene + "__"
            upper = np.quantile(z[prefix+"truth"], .99)
            fig.text(.042, y+h*.6, gene, fontstyle="italic", fontsize=12.5, weight="bold")
            fig.text(.042, y+h*.42, f"0 – {upper:.1f}", fontsize=8.6, color=SUB)
            ramp = fig.add_axes([.042, y+h*.30, .057, .009])
            ramp.imshow(np.arange(256)[None, :], aspect="auto", cmap="viridis")
            ramp.set_axis_off()
            for j, m in enumerate(methods):
                x = x0+j*step
                ax = fig.add_axes([x, y, w, h])
                mat = np.full((50, 50), np.nan)
                mat[yy, xx] = z[prefix+m]
                ax.imshow(mat, origin="lower", cmap="viridis", vmin=0, vmax=upper, interpolation="none")
                ax.set_axis_off()
                if m != "truth":
                    fig.text(x+w/2, y-.0175, f"r = {scores.loc[(gene,m), 'r']:.3f}", ha="center",
                             color=GREEN if m == GF else INK, fontsize=9.2)
        for i, (key, title) in enumerate((("fine_energy_ratio", "Fine energy ratio"),
                                           ("fine_h1_w1", "Coupled H₁ W₁ ↓"))):
            y = .164 - i*.04
            fig.text(.043, y, title, fontsize=10, color=SUB, weight="bold")
            for j, m in enumerate(methods[1:], start=1):
                fig.text(x0+j*step+w/2, y, f"{df.loc[m, key]:.3f}", ha="center", fontsize=10,
                         weight="bold" if m == GF else "normal", color=GREEN if m == GF else INK)
    footer(fig, "Each gene shares a color scale from zero to the measured 99th percentile in log(1 + CP10K). Correlations use unclipped values.",
           "Maps use seed 17 across five folds. Energy uses all 25 matched runs. Coupled H₁ uses the 15 cached fold and seed combinations.")
    export(fig, "marker_maps", "M2B. Five-fold observed and predicted E13 embryo RNA maps")


def integration():
    data = csv("integration_summary")
    fig = canvas("M2C", "Biology, batch correction and the cost of mixing",
                 "Separate fully observed experiments. The local scIB-style scores average five seeds. The labels are derived from the data.",
                 9.35)
    sets = [("DBiT", "Mouse embryo", "4 DBiT sections  ·  1,400 spots"),
            ("Osteo", "Osteosarcoma", "14 sections  ·  7 donors  ·  2,100 spots"),
            ("HumanCITE", "Four human organs", "4 CITE-seq sections  ·  1,400 spots")]
    for i, (name, title, sub) in enumerate(sets):
        x = .043 + .309*i
        frame = data[data.dataset == name].set_index("model")
        methods = [JOINT_GF, "SpaMosaic", "SpatialGlue", "MISO", "scVI" if name == "Osteo" else "totalVI",
                   "MEFISTO", ORIGINAL, "Unintegrated_PCA"]
        fig.text(x, .785, title, weight="bold", fontsize=13)
        fig.text(x, .755, sub, fontsize=9.3, color=SUB)
        ax = fig.add_axes([x+.04, .475, .235, .23])
        ax.set_xlim(.04, .76)
        ax.set_ylim(.25, .46)
        ax.set_yticks([.25, .30, .35, .40, .45])
        ax.set_xticks([.1, .3, .5, .7])
        ax.tick_params(length=0, pad=5, labelsize=8.6)
        ax.set_xlabel("Batch correction", fontsize=9.5)
        if i == 0:
            ax.set_ylabel("Biology score", labelpad=4, fontsize=9.5)
        ax.grid(color="#e5eae9", linewidth=.8)
        ax.set_axisbelow(True)
        ref = frame.loc["Unintegrated_PCA", "bio_score"]
        ax.axhline(.9*ref, color=SUB, lw=1, ls="--")
        fig.text(x, .387, "Embedding", color=SUB, fontsize=9, weight="bold")
        for xoff, head in zip((.159, .213, .268), ("Bio", "Batch", "Pass"), strict=True):
            fig.text(x+xoff, .387, head, ha="center", color=SUB, fontsize=9, weight="bold")
        rule(fig, x, .374, x+.291, .374)
        for j, model in enumerate(methods):
            row = frame.loc[model]
            color = GREEN if model == JOINT_GF else (SUB if model in (ORIGINAL, "Unintegrated_PCA") else BLUE)
            if model in ("scVI", "totalVI"):
                color = "#117fa2"
            k = int(row.guardrail_passes)
            mark = ("D", "o", "s", "^", "v", "p", "P", "h")[j]
            ink = color if k == 5 else "white"
            ax.scatter(row.batch_score, row.bio_score, s=56 if not j else 39, marker=mark,
                       linewidth=1.45, facecolors=ink, edgecolors=color, zorder=10 if not j else 5)
            y = .351-.0315*j
            fig.add_artist(Line2D([x+.004], [y+.0045], marker=mark, markersize=6,
                                  markeredgecolor=color, markeredgewidth=1.25, markerfacecolor=ink,
                                  linestyle="none", transform=fig.transFigure))
            fig.text(x+.016, y, label(model), color=color, fontsize=9.15, weight="bold" if not j else "normal")
            for col, dx in (("bio_score", .159), ("batch_score", .213)):
                fig.text(x+dx, y, f"{row[col]:.3f}", ha="center", fontsize=9.15)
            fig.text(x+.268, y, f"{k}/5", ha="center", color=GREEN if k == 5 else RUST, fontsize=9.15)
        if i < 2:
            rule(fig, x+.30, .121, x+.30, .803)
    footer(fig, "The dashed line marks 90% of the PCA biology mean. Passing also requires 85% marker R² retention in the human organs.",
           "Solid symbols pass on every seed. Green diamonds represent GF. Blue symbols use official code. * Original SMFVI is a local reference.")
    export(fig, "integration", "M2C. Biology and batch scores in independent fully observed cohorts")


def patients():
    summary = csv("patient_summary")
    donors = csv("patient_donors")
    fig = canvas("M2D", "Spatial prediction across 18 osteosarcoma donors",
                 "The two protocols use the same 25 sections. Each donor has equal weight after averaging seeds and then serial sections.",
                 9.8)
    order = [PATIENT_GF, "scVI_IDW8", "MEFISTO_GP", "Support_Spatial_IDW8",
             "Support_Spatial_Ridge", "Support_Gene_Mean"]
    for i, (p, title) in enumerate((("contiguous", "Contiguous holdout"), ("tile_holdout", "Tile holdout"))):
        x = .043 + i*.472
        df = summary[summary.protocol == p].set_index("model")
        fig.text(x, .782, title, fontsize=14.5, weight="bold")
        for dx, head in zip((0, .228, .311, .399), ("Method", "RMSE ↓", "Spatial r ↑", "Var. ratio"), strict=True):
            fig.text(x+dx, .735, head, ha="center" if dx else "left", fontsize=9.4, color=SUB, weight="bold")
        rule(fig, x, .72, x+.44, .72)
        for j, key in enumerate(order):
            y = .692 - j*.038
            cc = GREEN if not j else INK
            wt = "bold" if not j else "normal"
            fig.text(x, y, label(key), weight=wt, color=cc, fontsize=10.5)
            for col, dx in (("rmse", .228), ("gene_pearson_macro", .311), ("var_ratio", .399)):
                val = df.loc[key, col]
                fig.text(x+dx, y, f"{val:.4f}" if np.isfinite(val) else "—", ha="center",
                         color=cc, weight=wt, fontsize=10.5)
        gp = df.loc["MEFISTO_GP"]
        fig.text(x, .461, f"Spatial r uses {int(gp.n_runs_r)} of {int(gp.n_runs)} GP runs. Constant predictions still count for RMSE.",
                 fontsize=8.65, color=SUB)
        fig.text(x, .415, "Donor RMSE differences", fontsize=12.2, weight="bold")
        sub = donors[donors.protocol == p].pivot(index="donor_group", columns="model", values="rmse")
        for key, color, marker, y0, limits, ticks in (
                ("scVI_IDW8", BLUE, "o", .296, (-.03, .345), [0., .15, .30]),
                ("MEFISTO_GP", RUST, "s", .162, (-.021, .021), [-.015, 0., .015])):
            y = sub[key] - sub[PATIENT_GF]
            fig.text(x, y0+.090, label(key) + " minus GF", color=color, fontsize=9.8, weight="bold")
            fig.text(x+.435, y0+.090, f"Mean {y.mean():+.4f}   ·   GF wins {(y > 0).sum()}/18",
                     ha="right", color=SUB, fontsize=9.5)
            ax = fig.add_axes([x+.052, y0, .381, .080])
            ax.axhline(0, color=SUB, ls="--", lw=1)
            ax.scatter(np.arange(1, len(sub)+1), y, c=color, s=22, marker=marker,
                       linewidth=.55, edgecolors="white", zorder=4)
            ax.set_ylim(*limits)
            ax.set_yticks(ticks)
            ax.set_xlim(.5, len(sub)+.5)
            ax.tick_params(labelsize=8.1, length=0, pad=4)
            ax.set_xticks(np.arange(1, len(sub)+1), [d.split("_")[-1] for d in sub.index])
            if key == "MEFISTO_GP":
                ax.set_xlabel("Study donor", fontsize=9.2)
            else:
                ax.set_xticklabels([])
            ax.grid(axis="y", color="#e8edec")
            ax.set_axisbelow(True)
            ax.spines["bottom"].set_visible(False)
    rule(fig, .498, .112, .498, .803)
    footer(fig, "Positive differences favor GF. Each method has its own vertical scale. Both protocols use the same scale for a given method.",
           "GF uses external training slides. scVI interpolates support posteriors. MEFISTO fits a separate spatial GP per section.")
    export(fig, "patients", "M2D. Equal-patient reconstruction and donor-level differences")


if __name__ == "__main__":
    reconstruction()
    marker_maps()
    integration()
    patients()
