#!/usr/bin/env python3
"""Generate Publication-Grade Figure 1 (Vector SVG + PDF + 300-DPI PNG):
Unified Mathematical Mechanism — Continuous Gauge Non-Identifiability & Scale-Selective
Topological Collapse -> Gauge-Fixed Multi-Scale SMFVI (SMFVI-GF).
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
FIG_DIR = PROJ_ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 10.0,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    })


def add_box(ax, x, y, w, h, title, body="", fc="#f8fafc", ec="#334155", title_color="#0f172a", lw=1.4, r=0.02, title_fs=8.5, body_fs=7.1, title_y=0.78, body_y=0.38):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    if body:
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontweight="bold", fontsize=title_fs, color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * body_y, body, ha="center", va="center", fontsize=body_fs, color="#334155", zorder=4, linespacing=1.22)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontweight="bold", fontsize=title_fs, color=title_color, zorder=4)


def add_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.5, rad=0.0, ls="-", ms=11):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=5,
    )
    ax.add_patch(arr)


def build_fig1():
    set_pub_style()
    fig = plt.figure(figsize=(14.6, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.18], width_ratios=[1.02, 1.0], hspace=0.18, wspace=0.12, left=0.025, right=0.975, top=0.92, bottom=0.03)

    fig.suptitle(
        "Figure 1 | Unifying Conflicting Spatial Multi-Omics Objectives via Continuous Gauge Theory & Multiscale Feature Topology",
        fontsize=12.2, fontweight="bold", color="#0f172a", y=0.968,
    )

    # =========================================================================
    # PANEL A: Pillar 1 — Continuous Gauge Non-Identifiability Orbit
    # =========================================================================
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 1); axA.set_ylim(0, 1); axA.axis("off")
    axA.text(0.0, 0.98, "A   Mechanism 1: Continuous & Nonlinear Gauge Theory (Thms 1, NL-1–9)", fontsize=9.5, fontweight="bold", color="#991b1b", va="top")

    add_box(axA, 0.015, 0.50, 0.355, 0.37,
            "Observed Equivalence Fiber",
            "Every θ' ∈ O_ε(θ) reproduces\nIDENTICAL observed predictions\nf_θ'(z_bio, z_tech, c) ≈ f_θ(z_bio, z_tech, c)\nwithin ε on train + validation",
            fc="#eff6ff", ec="#1d4ed8", title_color="#1e3a8a", title_fs=8.2, body_fs=7.1, title_y=0.80, body_y=0.38)

    # Continuous gauge manifold ellipse
    ell = Ellipse((0.72, 0.68), 0.51, 0.37, angle=0, facecolor="#fef2f2", edgecolor="#dc2626", lw=1.6, ls="--", zorder=2)
    axA.add_patch(ell)
    axA.text(0.72, 0.90, "Gauge Orbits:  G_tech ⋉ G_shift ⋉ G_mix,  G_nl,  G_diff", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991b1b")

    # Well-separated orbit points using scatter (true circular markers!)
    pts = [
        (0.53, 0.65, "θ₀ (Fit)", 0.0, -0.038, "top"),
        (0.715, 0.795, "θ(K, Q):  −K·b shift", 0.0, 0.025, "bottom"),
        (0.895, 0.65, "θ(δ, r)\n−δ − r(z−c₀)", -0.055, -0.038, "top"),
    ]
    for px, py, lbl, dx, dy, va in pts:
        axA.scatter([px], [py], s=55, color="#dc2626", edgecolor="white", linewidth=1.2, zorder=5)
        axA.text(px + dx, py + dy, lbl, ha="center", va=va, fontsize=6.9, color="#7f1d1d", fontweight="bold", zorder=6)

    axA.annotate("", xy=(0.880, 0.65), xytext=(0.545, 0.65),
                 arrowprops=dict(arrowstyle="<->", color="#b91c1c", lw=1.8), zorder=4)
    axA.text(0.712, 0.710, "Identifiability Gap  Δ_ID(θ; ε)", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#dc2626", lw=0.9), zorder=6)

    add_arrow(axA, 0.378, 0.68, 0.458, 0.68, color="#1d4ed8", lw=1.7)
    axA.text(0.418, 0.745, "c → c₀\n(neutral)", ha="center", va="center", fontsize=7.0, color="#1e40af", fontweight="bold")

    add_box(axA, 0.015, 0.04, 0.465, 0.39,
            "Confounding Paradox (Pillar 2)",
            "• Nuisance conditioning cuts obs RMSE\n  0.883 → 0.516, YET widens Δ_ID > 10×\n• Neutral bio RMSE worsens +6.8%\n• Post-hoc avg improves contrast but\n  degrades gene means in 9/9 cases",
            fc="#fff7ed", ec="#ea580c", title_color="#9a3412", title_fs=8.3, body_fs=7.0, title_y=0.83, body_y=0.40)
    add_box(axA, 0.505, 0.04, 0.48, 0.39,
            "Heterogeneous Scaling Drift (Pillar 3)",
            "• Targeted FISH (300 genes) vs Visium (20k)\n  creates 3–5× per-gene gauge offsets\n• Unanchored G_shift widens orbit +20%\n• Naive expansion degrades 18-patient\n  RMSE by +0.309 (48.7% pure mean bias)",
            fc="#fef2f2", ec="#dc2626", title_color="#991b1b", title_fs=8.3, body_fs=7.0, title_y=0.83, body_y=0.40)

    # =========================================================================
    # PANEL B: Pillar 2 — Scale-Selective Topological Collapse
    # =========================================================================
    axB = fig.add_subplot(gs[0, 1])
    axB.set_xlim(0, 1); axB.set_ylim(0, 1); axB.axis("off")
    axB.text(0.0, 0.98, "B   Mechanism 2: Scale-Selective Topological Collapse T(σ, δ)", fontsize=10.2, fontweight="bold", color="#1e3a8a", va="top")

    ax_spec = axB.inset_axes([0.08, 0.47, 0.88, 0.43])
    freqs = np.linspace(0.05, 1.0, 200)
    true_spec = 0.82 * np.exp(-2.3 * freqs) + 0.34 * np.exp(-((freqs - 0.68) ** 2) / 0.030) + 0.05
    mse_spec = 0.80 * np.exp(-2.5 * freqs) + 0.035 * np.exp(-((freqs - 0.68) ** 2) / 0.030) + 0.015
    gf_spec = 0.81 * np.exp(-2.3 * freqs) + 0.29 * np.exp(-((freqs - 0.68) ** 2) / 0.032) + 0.042

    ax_spec.fill_between(freqs, mse_spec, true_spec, where=(freqs > 0.35), color="#fecaca", alpha=0.55, label="Fine-Scale Collapse (84–96% energy lost)")
    ax_spec.plot(freqs, true_spec, color="#0f172a", lw=2.0, label="True Tissue Biology (Macro + Micro-Niches)")
    ax_spec.plot(freqs, mse_spec, color="#dc2626", lw=1.8, ls="--", label="Monolithic MSE/ELBO SMFVI (Coarse Lock-In)")
    ax_spec.plot(freqs, gf_spec, color="#059669", lw=1.9, label="SMFVI-GF (Two-Band + Spectral Topology Loss)")
    ax_spec.axvline(0.35, color="#64748b", ls=":", lw=1.1)
    ax_spec.text(0.19, 1.15, "Macro Domains\n(σ = 200–500 µm)\nRMSE locks in here", ha="center", va="top", fontsize=7.0, color="#334155")
    ax_spec.text(0.68, 1.15, "Cellular Micro-Niches (σ = 20–60 µm)\nH₁ loops, germinal centers, pulp edges", ha="center", va="top", fontsize=7.0, color="#991b1b", fontweight="bold")
    ax_spec.set_xlabel("Spatial Graph Frequency λ (inverse diffusion scale 1/σ)", fontsize=8.0)
    ax_spec.set_ylabel("Spectral Energy", fontsize=8.0)
    ax_spec.set_xlim(0.05, 1.0); ax_spec.set_ylim(0, 1.23)
    ax_spec.spines["top"].set_visible(False); ax_spec.spines["right"].set_visible(False)
    ax_spec.legend(loc="lower left", fontsize=6.4, frameon=True, framealpha=0.94, ncol=2)

    add_box(axB, 0.015, 0.04, 0.465, 0.30,
            "Why Unordered H₀ Fails (Sanity Control)",
            "Point-cloud H₀ ignores coordinates (s_i):\nwithin-tile spot shuffling yields W₁(H₀) = 0.0000\nidentically while destroying tissue anatomy.",
            fc="#f1f5f9", ec="#64748b", title_color="#334155", title_fs=8.2, body_fs=7.0, title_y=0.80, body_y=0.37)
    add_box(axB, 0.505, 0.04, 0.48, 0.30,
            "Spatially Coupled Topology T(σ, δ)",
            "Geodesic & diffusion metric d_{σ,δ}((s_i,x_i),(s_j,x_j))\n+ coupled H₀/H₁ Wasserstein + spectral dim D_s(τ)\n+ band energy ρ_fine immediately detect collapse.",
            fc="#eff6ff", ec="#2563eb", title_color="#1e3a8a", title_fs=8.2, body_fs=7.0, title_y=0.80, body_y=0.37)

    # =========================================================================
    # PANEL C (Full Bottom Row): Proposed Solution — SMFVI-GF Architecture
    # =========================================================================
    axC = fig.add_subplot(gs[1, :])
    axC.set_xlim(0, 1); axC.set_ylim(0, 1); axC.axis("off")
    axC.text(0.0, 0.98, "C   Proposed Solution: Gauge-Fixed, Multi-Scale SMFVI (SMFVI-GF) — Exact Identifiability (Theorem 2, Lean 4 Verified) + Scale Preservation",
             fontsize=10.2, fontweight="bold", color="#065f46", va="top")

    outer = FancyBboxPatch((0.008, 0.04), 0.984, 0.88, boxstyle="round,pad=0.008,rounding_size=0.018",
                           facecolor="#f0fdf4", edgecolor="#059669", lw=1.5, zorder=1)
    axC.add_patch(outer)

    # Column 1: Inputs
    add_box(axC, 0.025, 0.65, 0.175, 0.22,
            "Physical Coordinates s",
            "Unified physical mm ruler\nd_phys = (d/d_nn)·pitch_µm\n(10–100 µm grids aligned)",
            fc="#ffffff", ec="#0284c7", title_color="#0369a1", title_fs=8.2, body_fs=7.0, title_y=0.79, body_y=0.35)
    add_box(axC, 0.025, 0.37, 0.175, 0.22,
            "Paired Modalities / Support",
            "Focal + 1-ring neighbor\nprotein / histones / support\nwith panel mask m_obs",
            fc="#ffffff", ec="#059669", title_color="#065f46", title_fs=8.2, body_fs=7.0, title_y=0.79, body_y=0.35)
    add_box(axC, 0.025, 0.09, 0.175, 0.22,
            "Technical Covariates c",
            "Batch, platform, slide,\nlibrary depth, QC\n(zero-centered tables)",
            fc="#ffffff", ec="#d97706", title_color="#92400e", title_fs=8.2, body_fs=7.0, title_y=0.79, body_y=0.35)

    # Column 2: Two-Band Bio Field + Zero-Mean Gauge Tech Branch
    add_box(axC, 0.245, 0.65, 0.225, 0.22,
            "Coarse Macro Field f_coarse(s)",
            "Low-freq Fourier γ_low(s) +\nmulti-scale kernels (0.2–1.5 mm)\n→ z_coarse (macro domains)",
            fc="#ecfeff", ec="#0284c7", title_color="#075985", title_fs=8.2, body_fs=7.0, title_y=0.79, body_y=0.35)
    add_box(axC, 0.245, 0.37, 0.225, 0.22,
            "Fine Micro-Niche Field f_fine(s, m)",
            "Coupled spatial-feature diffusion P_{σ,δ}(m)\n+ PoE (focal + diffused modality)\n→ z_fine (cellular micro-niches)",
            fc="#d1fae5", ec="#059669", title_color="#065f46", title_fs=8.1, body_fs=6.9, title_y=0.79, body_y=0.35)
    add_box(axC, 0.245, 0.09, 0.225, 0.22,
            "Zero-Mean Gauge Tech Branch",
            "Zero-bias μ_t(h) (b = 0) +\nlinear-skip ZeroMeanGaugeHead:\nE_c[Δ_tech(z, c)] ≡ 0  (C2 / C2-NL)",
            fc="#fef3c7", ec="#d97706", title_color="#92400e", title_fs=8.2, body_fs=7.0, title_y=0.79, body_y=0.35)

    # Column 3: Top = Gauge-Fixed Readout, Bottom = Independence Penalty (ZERO arrow collisions!)
    add_box(axC, 0.515, 0.45, 0.205, 0.42,
            "Gauge-Fixed Readout",
            "Observed:\n  x̂(s,c) = f_bio(s) + g_tech(c)\nNeutral (c₀):\n  x̂_bio(s) = f_bio(s) + 0\n\nSection-Anchored Atlas:\n  x̂(q) = μ_sec + σ_sec·δ̂(q)\n  (shift/scale equivariant)",
            fc="#ffffff", ec="#059669", title_color="#065f46", lw=1.7, title_fs=8.4, body_fs=7.0, title_y=0.88, body_y=0.43)

    add_box(axC, 0.515, 0.09, 0.205, 0.28,
            "Independence Penalty (C3)",
            "HSIC(z_bio, z_tech)\n+ CrossCov(f_bio, g_tech)\nDecouples biology from\nconfounded batch/platform\n(eliminates G_mix)",
            fc="#f5f3ff", ec="#7c3aed", title_color="#5b21b6", title_fs=8.2, body_fs=6.9, title_y=0.84, body_y=0.40)

    # Column 4: Objective + Verified Outcomes
    add_box(axC, 0.76, 0.55, 0.215, 0.32,
            "Multiscale Topology Objective",
            "L = L_ELBO + λ_HP‖(I−P_σ)e‖²\n    + λ_var‖σ_HP(x̂)−σ_HP(x)‖²\n    + λ_HSIC HSIC(z_bio, z_tech)\nPreserves H₀, H₁ & fine ρ_fine\nwithout coarse lock-in",
            fc="#eff6ff", ec="#2563eb", title_color="#1e3a8a", title_fs=8.2, body_fs=6.9, title_y=0.84, body_y=0.41)

    add_box(axC, 0.76, 0.09, 0.215, 0.41,
            "Proved & Verified Gains (M1)",
            "1. Δ_ID shrunk 89–93% to floor\n   (18 Lean 4.15 theorems, 0 sorry)\n2. Regime B Nonlinear Confounding:\n   #1 overall (-24.2% bio vs Ridge)\n3. 18-Patient Drift Eliminated:\n   +0.309 → 0 deg., monotonic gain\n4. #1 on Untouched 12 Real Tissues\n   & C1-Satisfied Replicate scIB",
            fc="#ecfdf5", ec="#047857", title_color="#064e3b", lw=1.7, title_fs=8.3, body_fs=6.8, title_y=0.88, body_y=0.43)

    # Clean, collision-free arrows
    add_arrow(axC, 0.205, 0.76, 0.240, 0.76, color="#0284c7")
    add_arrow(axC, 0.205, 0.70, 0.240, 0.53, color="#0284c7", rad=0.14)
    add_arrow(axC, 0.205, 0.48, 0.240, 0.48, color="#059669")
    add_arrow(axC, 0.205, 0.20, 0.240, 0.20, color="#d97706")

    add_arrow(axC, 0.475, 0.76, 0.510, 0.72, color="#0284c7")
    add_arrow(axC, 0.475, 0.50, 0.510, 0.62, color="#059669")
    # Route tech branch cleanly up the gutter (x=0.492) into Gauge-Fixed Readout
    add_arrow(axC, 0.475, 0.25, 0.510, 0.50, color="#d97706", rad=-0.12)
    # Dashed purple arrows from fine bio & tech into Independence Penalty
    add_arrow(axC, 0.475, 0.41, 0.510, 0.27, color="#7c3aed", lw=1.3, ls="--")
    add_arrow(axC, 0.475, 0.16, 0.510, 0.18, color="#7c3aed", lw=1.3, ls="--")

    add_arrow(axC, 0.725, 0.69, 0.755, 0.69, color="#2563eb")
    add_arrow(axC, 0.725, 0.23, 0.755, 0.58, color="#7c3aed", lw=1.3, ls="--", rad=0.18)
    add_arrow(axC, 0.868, 0.545, 0.868, 0.505, color="#047857")

    for ext in ("svg", "pdf", "png"):
        out_p = FIG_DIR / f"fig1_unified_framework.{ext}"
        fig.savefig(out_p, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print("Saved polished Figure 1 ->", FIG_DIR / "fig1_unified_framework.{svg,pdf,png}")


if __name__ == "__main__":
    build_fig1()
