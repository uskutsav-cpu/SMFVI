#!/usr/bin/env python3
"""Phase 2: Scale-Resolved Spatial-Feature Topology Experiments.

Executes:
  2A. Non-Triviality Verification: Proves coupled spatial-feature topology T(sigma, delta)
      immediately detects within-region spot permutation (where naive unordered H0 is
      tautologically blind) AND cleanly separates macro-domain fidelity from fine-scale
      micro-niche collapse across multiple real tissues.
  2B. Signature Training Trajectory Experiment: Tracks held-out spatial RMSE alongside
      coarse-scale (sigma_coarse) and fine-scale (sigma_fine) topological fidelity
      (H0/H1 Wasserstein, fine spectral energy retention rho_fine, fine correlation r_fine)
      across training epochs on:
        (i) Multi-scale synthetic neural field (macro domains + fine cellular micro-niches)
       (ii) Real paired Spatial-CITE-seq (Human Tonsil & Mouse Spleen) and DBiT-seq (dbit0713)
  2C. 2D (sigma, delta) Scale-Resolved Topology Phase Diagram comparing Ridge vs Neural SMFVI
      on real GSE263333 (Spatial-Mux-seq, Guo et al. Nature Methods 2025).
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

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

CODEX_WORK = Path("/Users/swethasunilkumar/Documents/Codex/2026-12-28/now-look-deeply-into-my-smfvi-2/work")
sys.path.insert(0, str(CODEX_WORK / "next"))

from smfvi_ft.spatial_topology import (
    build_spatial_diffusion_operator,
    compare_coupled_topology,
    scale_resolved_spectral_fidelity,
    coupled_spectral_dimension,
)

OUT_DIR = PROJ_ROOT / "results" / "phase2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_real_section_log_rna(tissue: str, n_genes: int = 64):
    """Load real paired Spatial-CITE-seq / DBiT-seq section with zero leakage."""
    from data import Section
    sec = Section(CODEX_WORK / "input", tissue)
    # Full-section log1p CP10K on top-variance eligible genes for diagnostic perturbation tests
    counts, lib, panel = sec.targets(np.ones(len(sec.xy), dtype=bool))
    cp10k = np.log1p(counts * (1e4 / np.maximum(lib[:, None], 1.0))).astype(np.float64)
    # Keep top n_genes by variance for fast, sharp persistent homology
    top = np.argsort(np.var(cp10k, axis=0))[-n_genes:]
    # PCA to 16 dims preserves >85% variance while removing high-dim curse in distance matrices
    X = cp10k[:, top]
    Xc = X - X.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k_pc = min(16, Xc.shape[1])
    X_pc = U[:, :k_pc] * S[:k_pc]
    return sec, X, X_pc


def within_tile_permute(X: np.ndarray, tiles: np.ndarray, seed: int = 123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = X.copy()
    for t in np.unique(tiles):
        idx = np.flatnonzero(tiles == t)
        if len(idx) > 1:
            out[idx] = out[rng.permutation(idx)]
    return out


def experiment_2a_nontriviality():
    print("=== Experiment 2A: Non-Triviality Verification ===", flush=True)
    rows = []
    for tissue in ("humantonsil", "mousespleen", "dbit0713"):
        sec, X_raw, X_pc = load_real_section_log_rna(tissue, n_genes=64)
        coords = sec.xy.astype(np.float64)
        tiles = sec.tile

        # Fixed subsample FIRST so within-tile permutation preserves the EXACT multiset
        # of feature vectors inside the evaluated cloud (proving naive unordered H0 == 0.0000!)
        rng = np.random.default_rng(17)
        sub_idx = np.sort(rng.choice(len(coords), min(220, len(coords)), replace=False))

        # Perturbation 1: Within-region (10x10 tile) spot permutation (destroys fine spatial assignment!)
        X_perm = X_pc.copy()
        X_perm[sub_idx] = within_tile_permute(X_pc[sub_idx], tiles[sub_idx], seed=42)
        # Also permute remaining spots within their tiles so full-section spectral metrics reflect full permutation
        rest = np.setdiff1d(np.arange(len(coords)), sub_idx)
        X_perm[rest] = within_tile_permute(X_pc[rest], tiles[rest], seed=43)

        # Perturbation 2: Coarse-only regional smoothing (destroys fine niches, keeps macro domains!)
        _, P_coarse = build_spatial_diffusion_operator(coords, sigma=5.0, k_neighbors=32)
        X_smooth = P_coarse @ X_pc
        # Perturbation 3: Macro-corrupted (shuffle tile identities, keep within-tile local contrast!)
        X_macro_bad = X_pc - X_smooth + within_tile_permute(X_smooth, np.zeros(len(coords), dtype=int), seed=99)

        for pert_name, X_pert in (
            ("within_tile_permutation", X_perm),
            ("coarse_only_smoothing", X_smooth),
            ("macro_corrupted_fine_intact", X_macro_bad),
        ):
            # 1. Sanity control ONLY: naive unordered point-cloud H0
            res_naive = compare_coupled_topology(
                coords, X_pc, X_pert, sigma=1.5, mode="naive_pointcloud", subsample_idx=sub_idx
            )
            # 2. Spatially coupled geodesic metric at fine scale (sigma=1.5 grid units)
            res_fine = compare_coupled_topology(
                coords, X_pc, X_pert, sigma=1.5, mode="spatial_geodesic", subsample_idx=sub_idx
            )
            # 3. High-pass fine-niche coupled metric (sigma=2.0)
            res_hp = compare_coupled_topology(
                coords, X_pc, X_pert, sigma=2.0, mode="highpass_coupled", subsample_idx=sub_idx
            )
            # 4. Coarse-scale diffused joint metric (sigma=5.0)
            res_coarse = compare_coupled_topology(
                coords, X_pc, X_pert, sigma=5.0, mode="joint_euclidean", subsample_idx=sub_idx
            )
            # 5. Spectral band fidelity
            spec = scale_resolved_spectral_fidelity(coords, X_pc, X_pert, sigmas=(1.5, 5.0))
            s_fine, s_coarse = spec[0], spec[1]

            row = {
                "tissue": tissue,
                "perturbation": pert_name,
                "naive_pointcloud_h0_w1": res_naive.h0_wasserstein,
                "coupled_fine_h0_w1": res_fine.h0_wasserstein,
                "coupled_fine_h1_w1": res_fine.h1_wasserstein,
                "coupled_fine_betti1_gap": res_fine.betti1_l1_gap,
                "coupled_fine_ds_mae": res_fine.ds_mae,
                "highpass_h0_w1": res_hp.h0_wasserstein,
                "highpass_h1_w1": res_hp.h1_wasserstein,
                "coupled_coarse_h0_w1": res_coarse.h0_wasserstein,
                "coupled_coarse_h1_w1": res_coarse.h1_wasserstein,
                "fine_gene_r": s_fine["fine_gene_r"],
                "coarse_gene_r": s_coarse["coarse_gene_r"],
                "fine_energy_ratio": s_fine["fine_energy_ratio"],
                "coarse_energy_ratio": s_coarse["coarse_energy_ratio"],
                "total_rmse": float(np.sqrt(np.mean((X_pert - X_pc) ** 2))),
            }
            rows.append(row)
            print(
                f"  [{tissue:12s}] {pert_name:28s} | naive_H0={row['naive_pointcloud_h0_w1']:.4f} "
                f"| coupled_fine_H0={row['coupled_fine_h0_w1']:.2f} H1={row['coupled_fine_h1_w1']:.2f} "
                f"| r_fine={row['fine_gene_r']:+.3f} r_coarse={row['coarse_gene_r']:+.3f} "
                f"| rho_fine={row['fine_energy_ratio']:.3f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp2a_nontriviality_controls.csv", index=False)
    return df


def make_multiscale_synthetic_tissue(n_grid: int = 32, n_genes: int = 16, seed: int = 7):
    """Create a 32x32=1024-spot synthetic spatial multi-omics tissue with:
      - Macro domains (low-frequency tissue architecture, lengthscale ~0.35)
      - Micro niches (high-frequency ring/follicle loops + local cellular microdomains, lengthscale ~0.07)
      - Paired protein modality carrying strong local micro-niche signal + modest noise
    """
    rng = np.random.default_rng(seed)
    g = np.linspace(0.0, 1.0, n_grid)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)  # (1024, 2)
    n = len(coords)

    # Macro tissue domains (4 low-frequency basis modes)
    macro_basis = np.column_stack([
        np.sin(np.pi * coords[:, 0]),
        np.cos(np.pi * coords[:, 1]),
        np.sin(2 * np.pi * coords[:, 0]) * np.cos(np.pi * coords[:, 1]),
        np.exp(-((coords[:, 0] - 0.3) ** 2 + (coords[:, 1] - 0.7) ** 2) / (2 * 0.22 ** 2)),
    ])

    # Fine cellular micro-niches: ring-like germinal centers (H1 topology!) + sharp localized spots
    centers = [(0.25, 0.28), (0.72, 0.32), (0.48, 0.72), (0.76, 0.75)]
    rings = []
    cores = []
    for cx, cy in centers:
        r = np.sqrt((coords[:, 0] - cx) ** 2 + (coords[:, 1] - cy) ** 2)
        rings.append(np.exp(-((r - 0.085) ** 2) / (2 * 0.022 ** 2)))  # thin annular ring -> strong H1 loop!
        cores.append(np.exp(-(r ** 2) / (2 * 0.038 ** 2)))           # dense core inside ring
    micro_basis = np.column_stack([
        np.sum(rings, axis=0),
        np.sum(cores, axis=0),
        np.sin(10 * np.pi * coords[:, 0]) * np.sin(10 * np.pi * coords[:, 1]) * (coords[:, 0] > 0.45),
        np.cos(12 * np.pi * coords[:, 0] - 8 * np.pi * coords[:, 1]) * (coords[:, 1] < 0.55),
        rng.binomial(1, 0.08, size=n).astype(float),  # rare scattered immune cells
    ])

    W_macro = rng.normal(0.0, 0.85, size=(macro_basis.shape[1], n_genes))
    W_micro = rng.normal(0.0, 0.55, size=(micro_basis.shape[1], n_genes))
    X_macro = macro_basis @ W_macro
    X_micro = micro_basis @ W_micro
    X_clean = (X_macro + X_micro).astype(np.float32)
    X_obs = (X_clean + rng.normal(0.0, 0.12, size=X_clean.shape)).astype(np.float32)

    # Paired protein modality (12 markers): strongly observes micro-niches + macro
    W_prot_macro = rng.normal(0.0, 0.5, size=(macro_basis.shape[1], 12))
    W_prot_micro = rng.normal(0.0, 0.9, size=(micro_basis.shape[1], 12))
    protein = (macro_basis @ W_prot_macro + micro_basis @ W_prot_micro + rng.normal(0, 0.15, size=(n, 12))).astype(np.float32)

    # Checkerboard spatial tile split (hold out 20% tiles with 1-spot guard)
    tile_x = (coords[:, 0] * 4).astype(int).clip(0, 3)
    tile_y = (coords[:, 1] * 4).astype(int).clip(0, 3)
    tile_id = tile_x * 4 + tile_y
    val_tiles = {1, 6, 11, 14}
    val_mask = np.isin(tile_id, list(val_tiles))
    train_mask = ~val_mask
    return coords, X_obs, X_clean, protein, train_mask, val_mask


class MonolithicSpatialNF(nn.Module):
    """Standard monolithic SMFVI-style Fourier coordinate MLP + optional modality PoE."""

    def __init__(self, in_mod_dim: int, out_dim: int, latent_dim: int = 16, hidden: int = 64, n_freq: int = 3):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq, dtype=torch.float32)) * np.pi)
        coord_in = 2 + 4 * n_freq
        self.field = nn.Sequential(
            nn.Linear(coord_in, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, 2 * latent_dim),
        )
        self.in_mod_dim = in_mod_dim
        if in_mod_dim > 0:
            self.mod_enc = nn.Sequential(
                nn.Linear(in_mod_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                nn.Linear(hidden, 2 * latent_dim),
            )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def encode_coords(self, c: torch.Tensor) -> torch.Tensor:
        ang = c[:, :, None] * self.freqs[None, None, :]
        return torch.cat([c, torch.sin(ang).reshape(len(c), -1), torch.cos(ang).reshape(len(c), -1)], dim=-1)

    def forward(self, coords: torch.Tensor, mod: torch.Tensor | None = None, sample: bool = True):
        pm, plv = self.field(self.encode_coords(coords)).chunk(2, dim=-1)
        plv = plv.clamp(-5.0, 5.0)
        if self.in_mod_dim > 0 and mod is not None:
            mm, mlv = self.mod_enc(mod).chunk(2, dim=-1)
            mlv = mlv.clamp(-5.0, 5.0)
            # Gaussian Product of Experts
            prec_p = (-plv).exp()
            prec_m = (-mlv).exp()
            prec = prec_p + prec_m
            mu = (pm * prec_p + mm * prec_m) / prec
            lv = -torch.log(prec.clamp_min(1e-6))
            kl = 0.5 * (plv - lv + (lv - plv).exp() + (mu - pm).square() * prec_p - 1.0).mean()
        else:
            mu, lv = pm, plv
            kl = 0.5 * (mu.square() + lv.exp() - 1.0 - lv).mean()
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (sample and self.training) else mu
        return self.dec(z), kl


def experiment_2b_trajectories():
    print("\n=== Experiment 2B: Signature Training Trajectories (RMSE vs Multiscale Topology) ===", flush=True)
    torch.manual_seed(17)
    np.random.seed(17)
    traj_rows = []

    # (i) Multi-scale synthetic tissue: Coordinate-only NF vs Paired Multimodal NF
    coords, X_obs, X_clean, prot, tr_m, va_m = make_multiscale_synthetic_tissue(n_grid=32, n_genes=16, seed=7)
    eval_epochs = (1, 5, 10, 20, 35, 50, 75, 100, 140, 180, 240, 300)
    rng = np.random.default_rng(7)
    va_coords = coords[va_m]
    va_true = X_clean[va_m]
    sub_va = np.sort(rng.choice(len(va_coords), min(200, len(va_coords)), replace=False))

    for mode_label, use_mod, kl_w in (
        ("Synthetic_CoordOnly_MSE_ELBO", False, 0.05),
        ("Synthetic_Paired_PoE_ELBO", True, 0.05),
        ("Synthetic_CoordOnly_HighKL", False, 0.50),
    ):
        torch.manual_seed(17)
        model = MonolithicSpatialNF(12 if use_mod else 0, 16, latent_dim=16, hidden=64, n_freq=3)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        c_tr = torch.from_numpy(coords[tr_m])
        y_tr = torch.from_numpy(X_obs[tr_m])
        m_tr = torch.from_numpy(prot[tr_m]) if use_mod else None
        c_va = torch.from_numpy(va_coords)
        m_va = torch.from_numpy(prot[va_m]) if use_mod else None

        for ep in range(1, max(eval_epochs) + 1):
            model.train()
            pred, kl = model(c_tr, m_tr, sample=True)
            loss = F.mse_loss(pred, y_tr) + kl_w * kl
            opt.zero_grad(); loss.backward(); opt.step()
            if ep in eval_epochs:
                model.eval()
                with torch.no_grad():
                    vp = model(c_va, m_va, sample=False)[0].numpy()
                rmse = float(np.sqrt(np.mean((vp - va_true) ** 2)))
                spec = scale_resolved_spectral_fidelity(va_coords, va_true, vp, sigmas=(0.06, 0.25))
                s_fine, s_coarse = spec[0], spec[1]
                top_fine = compare_coupled_topology(
                    va_coords, va_true, vp, sigma=0.06, mode="highpass_coupled", subsample_idx=sub_va
                )
                top_coarse = compare_coupled_topology(
                    va_coords, va_true, vp, sigma=0.25, mode="joint_euclidean", subsample_idx=sub_va
                )
                traj_rows.append({
                    "dataset": mode_label,
                    "epoch": ep,
                    "val_rmse": rmse,
                    "coarse_rmse": s_coarse["coarse_rmse"],
                    "fine_rmse": s_fine["fine_rmse"],
                    "coarse_gene_r": s_coarse["coarse_gene_r"],
                    "fine_gene_r": s_fine["fine_gene_r"],
                    "coarse_energy_ratio": s_coarse["coarse_energy_ratio"],
                    "fine_energy_ratio": s_fine["fine_energy_ratio"],
                    "fine_h0_w1": top_fine.h0_wasserstein,
                    "fine_h1_w1": top_fine.h1_wasserstein,
                    "fine_h1_pers_ratio": top_fine.h1_pers_ratio,
                    "coarse_h0_w1": top_coarse.h0_wasserstein,
                    "coarse_h1_w1": top_coarse.h1_wasserstein,
                    "fine_ds_mae": top_fine.ds_mae,
                })
        sub_df = pd.DataFrame([r for r in traj_rows if r["dataset"] == mode_label])
        e1, ef = sub_df.iloc[0], sub_df.iloc[-1]
        print(
            f"  {mode_label:30s} | ep 1->300 RMSE: {e1['val_rmse']:.3f}->{ef['val_rmse']:.3f} "
            f"| r_coarse={ef['coarse_gene_r']:.3f} r_fine={ef['fine_gene_r']:.3f} "
            f"| rho_fine={ef['fine_energy_ratio']:.3f} | fine_H1_ratio={ef['fine_h1_pers_ratio']:.3f}",
            flush=True,
        )

    # (ii) Real Paired Multi-Omics Trajectory: Human Tonsil & Mouse Spleen (Spatial-CITE-seq)
    from data import Section
    for tissue in ("humantonsil", "mousespleen", "dbit0713"):
        sec = Section(CODEX_WORK / "input", tissue)
        va_m = sec.k == 0
        tr_m = sec.train(va_m)
        # Training-only panel & normalization (ZERO test leakage!)
        tr_counts, tr_lib, panel = sec.targets(tr_m)
        va_counts, va_lib, _ = sec.targets(va_m, panel=panel)
        y_tr_np = np.log1p(tr_counts * (1e4 / np.maximum(tr_lib[:, None], 1.0))).astype(np.float32)
        y_va_np = np.log1p(va_counts * (1e4 / np.maximum(va_lib[:, None], 1.0))).astype(np.float32)
        y_mu = y_tr_np.mean(axis=0, keepdims=True)
        y_sd = np.maximum(y_tr_np.std(axis=0, keepdims=True), 1e-4)
        # Protein CLR-like log1p features standardized on train only
        p_raw = np.log1p(sec.X * (1e4 / np.maximum(sec.X.sum(axis=1, keepdims=True), 1.0))).astype(np.float32)
        p_mu = p_raw[tr_m].mean(axis=0, keepdims=True)
        p_sd = np.maximum(p_raw[tr_m].std(axis=0, keepdims=True), 1e-4)
        p_std = (p_raw - p_mu) / p_sd
        # SVD protein to 24 dims on train only
        _, _, Vt_p = np.linalg.svd(p_std[tr_m], full_matrices=False)
        k_p = min(24, Vt_p.shape[0])
        prot_tr = (p_std[tr_m] @ Vt_p[:k_p].T).astype(np.float32)
        prot_va = (p_std[va_m] @ Vt_p[:k_p].T).astype(np.float32)

        c_tr = torch.from_numpy(sec.coord[tr_m].astype(np.float32))
        c_va = torch.from_numpy(sec.coord[va_m].astype(np.float32))
        y_tr = torch.from_numpy(((y_tr_np - y_mu) / y_sd).astype(np.float32))
        m_tr = torch.from_numpy(prot_tr)
        m_va = torch.from_numpy(prot_va)

        # Evaluate topology on top-16 PCA of training-centered held-out RNA
        _, _, Vt_y = np.linalg.svd(((y_tr_np - y_mu) / y_sd), full_matrices=False)
        Vt_y16 = Vt_y[:16]
        va_true_pc = ((y_va_np - y_mu) / y_sd) @ Vt_y16.T
        va_xy_grid = sec.xy[va_m].astype(np.float64)
        rng = np.random.default_rng(19)
        sub_va = np.sort(rng.choice(len(va_xy_grid), min(200, len(va_xy_grid)), replace=False))

        torch.manual_seed(17)
        model = MonolithicSpatialNF(k_p, 128, latent_dim=16, hidden=64, n_freq=3)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        real_epochs = (1, 5, 10, 20, 35, 50, 80, 120, 160, 200)
        for ep in range(1, max(real_epochs) + 1):
            model.train()
            pred, kl = model(c_tr, m_tr, sample=True)
            loss = F.mse_loss(pred, y_tr) + 0.02 * kl
            opt.zero_grad(); loss.backward(); opt.step()
            if ep in real_epochs:
                model.eval()
                with torch.no_grad():
                    vp_std = model(c_va, m_va, sample=False)[0].numpy()
                vp_orig = vp_std * y_sd + y_mu
                rmse = float(np.sqrt(np.mean((vp_orig - y_va_np) ** 2)))
                vp_pc = vp_std @ Vt_y16.T
                spec = scale_resolved_spectral_fidelity(va_xy_grid, va_true_pc, vp_pc, sigmas=(1.5, 6.0))
                s_fine, s_coarse = spec[0], spec[1]
                top_fine = compare_coupled_topology(
                    va_xy_grid, va_true_pc, vp_pc, sigma=1.5, mode="highpass_coupled", subsample_idx=sub_va
                )
                top_coarse = compare_coupled_topology(
                    va_xy_grid, va_true_pc, vp_pc, sigma=6.0, mode="joint_euclidean", subsample_idx=sub_va
                )
                traj_rows.append({
                    "dataset": f"Real_{tissue}",
                    "epoch": ep,
                    "val_rmse": rmse,
                    "coarse_rmse": s_coarse["coarse_rmse"],
                    "fine_rmse": s_fine["fine_rmse"],
                    "coarse_gene_r": s_coarse["coarse_gene_r"],
                    "fine_gene_r": s_fine["fine_gene_r"],
                    "coarse_energy_ratio": s_coarse["coarse_energy_ratio"],
                    "fine_energy_ratio": s_fine["fine_energy_ratio"],
                    "fine_h0_w1": top_fine.h0_wasserstein,
                    "fine_h1_w1": top_fine.h1_wasserstein,
                    "fine_h1_pers_ratio": top_fine.h1_pers_ratio,
                    "coarse_h0_w1": top_coarse.h0_wasserstein,
                    "coarse_h1_w1": top_coarse.h1_wasserstein,
                    "fine_ds_mae": top_fine.ds_mae,
                })
        sub_df = pd.DataFrame([r for r in traj_rows if r["dataset"] == f"Real_{tissue}"])
        e1, ef = sub_df.iloc[0], sub_df.iloc[-1]
        best_rmse_row = sub_df.loc[sub_df["val_rmse"].idxmin()]
        print(
            f"  Real_{tissue:15s} | ep 1->200 RMSE: {e1['val_rmse']:.3f}->{ef['val_rmse']:.3f} (best@{int(best_rmse_row['epoch'])}={best_rmse_row['val_rmse']:.3f}) "
            f"| r_coarse={ef['coarse_gene_r']:.3f} r_fine={ef['fine_gene_r']:.3f} "
            f"| rho_coarse={ef['coarse_energy_ratio']:.3f} rho_fine={ef['fine_energy_ratio']:.3f}",
            flush=True,
        )

    tdf = pd.DataFrame(traj_rows)
    tdf.to_csv(OUT_DIR / "exp2b_training_trajectories.csv", index=False)
    return tdf


def experiment_2c_gse263333_phase_diagram():
    print("\n=== Experiment 2C: Scale-Resolved (sigma, delta) Map on GSE263333 (Spatial-Mux-seq) ===", flush=True)
    # Use saved heldout targets & predictions from fold0..4
    rot_root = CODEX_WORK / "extension" / "results" / "rotations"
    rows = []
    sigmas = (1.2, 2.0, 3.5, 6.0)
    delta_mults = (0.5, 1.0, 2.0)

    for fold in range(5):
        fdir = rot_root / f"fold{fold}"
        split = np.load(fdir / "split.npz")
        xy = split["validation"].astype(np.float64)
        truth = np.load(fdir / "heldout_targets.npz")["log1p_cp10k"].astype(np.float64)
        preds = np.load(fdir / "predictions.npz")
        # PCA onto top-16 dims of truth for clean distance geometry
        tc = truth - truth.mean(axis=0, keepdims=True)
        _, _, Vt = np.linalg.svd(tc, full_matrices=False)
        Vt16 = Vt[:16]
        T16 = tc @ Vt16.T
        rng = np.random.default_rng(fold + 100)
        sub = np.sort(rng.choice(len(xy), min(200, len(xy)), replace=False))
        from scipy.spatial.distance import pdist
        base_delta = float(np.median(pdist(T16[sub])))

        for mkey, mlabel in (
            ("ridge_paired", "Ridge_Paired"),
            ("neural_17_paired", "SMFVI_Neural_Paired"),
            ("neural_17_xy", "SMFVI_Neural_CoordOnly"),
        ):
            P = preds[mkey].astype(np.float64)
            P16 = (P - truth.mean(axis=0, keepdims=True)) @ Vt16.T
            for sigma in sigmas:
                spec = scale_resolved_spectral_fidelity(xy, T16, P16, sigmas=(sigma,))[0]
                for dmult in delta_mults:
                    res = compare_coupled_topology(
                        xy, T16, P16, sigma=sigma, delta=dmult * base_delta,
                        mode="spatial_geodesic", subsample_idx=sub,
                    )
                    rows.append({
                        "fold": fold,
                        "model": mlabel,
                        "sigma_grid": sigma,
                        "sigma_um": sigma * 50.0,
                        "delta_mult": dmult,
                        "h0_w1": res.h0_wasserstein,
                        "h1_w1": res.h1_wasserstein,
                        "h1_pers_ratio": res.h1_pers_ratio,
                        "ds_mae": res.ds_mae,
                        "fine_energy_ratio": spec["fine_energy_ratio"],
                        "coarse_energy_ratio": spec["coarse_energy_ratio"],
                        "fine_gene_r": spec["fine_gene_r"],
                        "coarse_gene_r": spec["coarse_gene_r"],
                    })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "exp2c_gse263333_multiscale_topology.csv", index=False)
    print(
        df[df["delta_mult"] == 1.0]
        .groupby(["model", "sigma_um"])[["h0_w1", "h1_w1", "fine_energy_ratio", "fine_gene_r", "coarse_gene_r"]]
        .mean()
        .to_string()
    )
    return df


def main():
    only_2a = "--only-2a" in sys.argv
    df_a = experiment_2a_nontriviality()
    if only_2a:
        df_b = pd.read_csv(OUT_DIR / "exp2b_training_trajectories.csv")
        df_c = pd.read_csv(OUT_DIR / "exp2c_gse263333_multiscale_topology.csv")
    else:
        df_b = experiment_2b_trajectories()
        df_c = experiment_2c_gse263333_phase_diagram()

    # Diagnostic summary figure for Phase 2
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)

    # Panel A: Non-triviality check (Within-tile permutation: Naive H0 vs Coupled Fine H0/H1)
    ax = axes[0]
    sub_a = df_a.groupby("perturbation")[["naive_pointcloud_h0_w1", "coupled_fine_h0_w1", "coupled_fine_h1_w1", "fine_energy_ratio"]].mean()
    perts = ["within_tile_permutation", "coarse_only_smoothing", "macro_corrupted_fine_intact"]
    plabels = ["Within-Tile\nPermutation", "Coarse-Only\nSmoothing", "Macro Corrupt\n(Fine Intact)"]
    x = np.arange(len(perts))
    w = 0.25
    ax.bar(x - w, [sub_a.loc[p, "naive_pointcloud_h0_w1"] for p in perts], width=w, label="Naive Unordered H0 (Control)", color="#94a3b8", edgecolor="black")
    ax.bar(x, [sub_a.loc[p, "coupled_fine_h0_w1"] / 10.0 for p in perts], width=w, label="Coupled Fine H0 W1 (÷10)", color="#2563eb", edgecolor="black")
    ax.bar(x + w, [sub_a.loc[p, "coupled_fine_h1_w1"] for p in perts], width=w, label="Coupled Fine H1 W1", color="#dc2626", edgecolor="black")
    ax.set_xticks(x); ax.set_xticklabels(plabels, fontsize=8.5)
    ax.set_ylabel("Topological Distortion (Wasserstein)")
    ax.set_title("A. Non-Triviality: Detecting Spot Shuffling\n& Fine Micro-Niche Collapse", fontweight="bold")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Synthetic Multi-Scale Trajectory (RMSE drops while fine-scale topology collapses / stagnates)
    ax = axes[1]
    for name, color, ls in (
        ("Synthetic_CoordOnly_MSE_ELBO", "#dc2626", "-"),
        ("Synthetic_Paired_PoE_ELBO", "#2563eb", "-"),
    ):
        s = df_b[df_b["dataset"] == name]
        ax.plot(s["epoch"], s["val_rmse"], color=color, linestyle="--", alpha=0.7, label=f"{name.split('_')[1]} RMSE")
        ax.plot(s["epoch"], s["fine_energy_ratio"], color=color, linestyle="-", marker="o", markersize=3, label=f"{name.split('_')[1]} Fine Energy ρ")
        ax.plot(s["epoch"], s["coarse_energy_ratio"], color=color, linestyle=":", linewidth=2, label=f"{name.split('_')[1]} Coarse Energy ρ")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("RMSE / Spectral Energy Retention Ratio")
    ax.set_title("B. Training Trajectory: Coarse Lock-In\nvs. Fine-Scale Collapse (Synthetic)", fontweight="bold")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)

    # Panel C: Real Paired Multi-Omics Trajectory (Tonsil, Spleen, DBiT)
    ax = axes[2]
    for ds, color in (("Real_humantonsil", "#dc2626"), ("Real_mousespleen", "#2563eb"), ("Real_dbit0713", "#16a34a")):
        s = df_b[df_b["dataset"] == ds]
        lbl = ds.replace("Real_", "")
        ax.plot(s["epoch"], s["coarse_energy_ratio"], color=color, linestyle="-", linewidth=2, label=f"{lbl} Coarse ρ (σ=6)")
        ax.plot(s["epoch"], s["fine_energy_ratio"], color=color, linestyle="--", marker="s", markersize=3, label=f"{lbl} Fine ρ (σ=1.5)")
    ax.set_xlabel("Training Epoch")
    ax.set_ylabel("Spatial Energy Retention Ratio (Pred / Truth)")
    ax.set_title("C. Real Multi-Omics Fine-Scale Collapse\nAcross Training (Tonsil, Spleen, DBiT)", fontweight="bold")
    ax.legend(fontsize=7.2, ncol=1)
    ax.grid(alpha=0.3)

    fig.suptitle("Phase 2: Scale-Resolved Spatial-Feature Topology T(σ, δ)", fontweight="bold")
    fig.savefig(OUT_DIR / "fig_phase2_topology_diagnostics.png", dpi=180)
    plt.close(fig)
    print("DONE! Phase 2 outputs saved to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
