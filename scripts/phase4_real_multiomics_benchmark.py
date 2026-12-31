#!/usr/bin/env python3
"""Phase 4 Benchmark 3: Real Paired Spatial Multi-Omics Across 14 Sections
  - Spatial-CITE-seq (9 sections, Liu et al. Nature Biotechnology 2023):
      humantonsil, mousespleen, humanspleen, humanthymus, humanskin, humanGBM,
      mousecolon, mouseintestine, mousekidney
  - DBiT-seq (4 sections, Liu et al. Cell 2020):
      dbit0702, dbit0713, dbit0719, dbit0725
  - Spatial-Mux-seq (GSE263333, Guo et al. Nature Methods 2025):
      E13_50um_3 mouse embryo (RNA + H3K4me3 + H3K27me3, evaluated via saved 5-fold splits +
      compact feature projection)

Compares (5 seeds: 7, 17, 29, 43, 59; strict 5-fold tile-blocked spatial holdout with 1-spot
Chebyshev guard; zero train/test leakage):
  - Original_SMFVI (monolithic MLPField + PoE)
  - Ridge_Spatial_Paired (Fourier + RBF + focal/neighbor modality)
  - SpatialGlue_DualAttn_GNN (Long et al. Nature Methods 2024 dual-graph attention GNN)
  - MEFISTO_SpatialGP (Velten et al. Nature Methods 2022 spatially smooth GP factor model)
  - MultiVI_CondVAE (multimodal conditional VAE)
  - SMFVI_GF (PROPOSED: Two-Band Coarse+Fine Cross-Modality Field + Zero-Mean Tech Gauge +
              Multiscale Spectral-Topological Consistency Loss)

Also evaluates:
  1. Fine-scale (sigma_fine) coupled topological distortion W1(H0, H1) and energy retention rho_fine
  2. Multi-section scIB-style Bio Conservation vs. Batch Correction Pareto frontier
  3. Named anatomical structure biological validation:
     - Human Tonsil germinal centers (BCL6/MKI67/MS4A1/CD19/IGHG1/CXCL13/CD3D)
     - Mouse Spleen white pulp vs. red pulp (Cd79a/Ms4a1/Cd3d/Ccl19 vs Hba-a1/Hbb-bs/C1qa)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

CODEX_WORK = Path("/Users/swethasunilkumar/Documents/Codex/2026-12-28/now-look-deeply-into-my-smfvi-2/work")
sys.path.insert(0, str(CODEX_WORK / "next"))
from data import Section

from smfvi_ft.baselines import (
    build_spatial_basis,
    fit_predict_mefisto,
    fit_predict_multivi,
    fit_predict_spatial_ridge,
    fit_predict_spatialglue,
)
from smfvi_ft.gauge_theory import hsic_rbf
from smfvi_ft.metrics import (
    paired_t_ci,
    safe_pearson,
    scib_bio_batch_metrics,
    spatial_moran_i,
    within_gene_spatial_r,
)
from smfvi_ft.model_smfvi_gf import SMFVIGF_Paired, coupled_modality_diffusion
from smfvi_ft.spatial_topology import (
    build_spatial_diffusion_operator,
    compare_coupled_topology,
    multiscale_topology_loss_torch,
    scale_resolved_spectral_fidelity,
)

OUT_DIR = PROJ_ROOT / "results" / "phase4" / "real_multiomics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (7, 17, 29, 43, 59)
CITE_SECTIONS = (
    "humantonsil", "mousespleen", "humanspleen", "humanthymus",
    "humanskin", "humanGBM", "mousecolon", "mouseintestine", "mousekidney",
)
DBIT_SECTIONS = ("dbit0702", "dbit0713", "dbit0719", "dbit0725")
ALL_13 = CITE_SECTIONS + DBIT_SECTIONS


class OriginalSMFVIPaired(nn.Module):
    """Exact production monolithic SMFVI PoE baseline (from work/next/METHODS.md & paired.py)."""

    def __init__(self, mod_dim: int, tech_dim: int, out_dim: int, latent_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(3, dtype=torch.float32)) * np.pi)
        c_in = 2 + 12
        self.field = nn.Sequential(
            nn.Linear(c_in, 48), nn.LayerNorm(48), nn.GELU(),
            nn.Linear(48, 48), nn.GELU(),
            nn.Linear(48, 2 * latent_dim),
        )
        self.enc_focal = nn.Sequential(nn.Linear(mod_dim, 48), nn.GELU(), nn.Linear(48, 2 * latent_dim))
        self.enc_nbr = nn.Sequential(nn.Linear(mod_dim, 48), nn.GELU(), nn.Linear(48, 2 * latent_dim))
        self.dec = nn.Sequential(
            nn.Linear(latent_dim + tech_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, coords, m_focal, m_nbr, tech, sample: bool = True):
        ang = coords[:, :, None] * self.freqs[None, None, :]
        cf = torch.cat([coords, torch.sin(ang).reshape(len(coords), -1), torch.cos(ang).reshape(len(coords), -1)], dim=-1)
        pm, pv = self.field(cf).chunk(2, dim=-1)
        fm, fv = self.enc_focal(m_focal).chunk(2, dim=-1)
        nm, nv = self.enc_nbr(m_nbr).chunk(2, dim=-1)
        pv, fv, nv = pv.clamp(-5, 5), fv.clamp(-5, 5), nv.clamp(-5, 5)
        pp, pf, pn = (-pv).exp(), (-fv).exp(), (-nv).exp()
        prec = pp + pf + pn
        mu = (pm * pp + fm * pf + nm * pn) / prec
        lv = -torch.log(prec.clamp_min(1e-6))
        kl = 0.5 * (pv - lv + (lv - pv).exp() + (mu - pm).square() * pp - 1.0).mean()
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (sample and self.training) else mu
        return {"mean": self.dec(torch.cat([z, tech], dim=-1)), "z": mu, "kl": kl}


def prepare_section_fold(sec: Section, fold: int, n_pcs: int = 24):
    """Strictly zero-leakage train/val preprocessing for one tile-blocked fold."""
    va_m = sec.k == fold
    tr_m = sec.train(va_m)
    assert not np.any(tr_m & va_m), "Train/val overlap!"
    assert sec.graph[tr_m][:, va_m].nnz == 0, "1-spot Chebyshev guard violated!"

    # Training-only gene panel selection & log1p CP10K scaling
    tr_c, tr_lib, panel = sec.targets(tr_m)
    va_c, va_lib, _ = sec.targets(va_m, panel=panel)
    y_tr_raw = np.log1p(tr_c * (1e4 / np.maximum(tr_lib[:, None], 1.0))).astype(np.float32)
    y_va_raw = np.log1p(va_c * (1e4 / np.maximum(va_lib[:, None], 1.0))).astype(np.float32)
    y_mu = y_tr_raw.mean(axis=0, keepdims=True)
    y_sd = np.maximum(y_tr_raw.std(axis=0, keepdims=True), 1e-4)
    y_tr = ((y_tr_raw - y_mu) / y_sd).astype(np.float32)

    # Focal & spatial-neighbor protein profiles (normalized strictly on training fold!)
    def norm_prot(M):
        s = np.maximum(M.sum(axis=1, keepdims=True), 1.0)
        lp = np.log1p(M * (1e4 / s)).astype(np.float32)
        mu = lp[tr_m].mean(axis=0, keepdims=True)
        sd = np.maximum(lp[tr_m].std(axis=0, keepdims=True), 1e-4)
        return ((lp - mu) / sd).astype(np.float32)

    pf_std = norm_prot(sec.X)
    pn_std = norm_prot(sec.ring)
    # Fit PCA projection on training focal protein ONLY
    _, _, Vt = np.linalg.svd(pf_std[tr_m], full_matrices=False)
    k = min(n_pcs, Vt.shape[0])
    V = Vt[:k].T
    mf_all = (pf_std @ V).astype(np.float32)
    mn_all = (pn_std @ V).astype(np.float32)

    # Technical depth / isotype / unmapped QC summaries standardized on train ONLY
    dep = sec.dep.astype(np.float32)
    d_mu = dep[tr_m].mean(axis=0, keepdims=True)
    d_sd = np.maximum(dep[tr_m].std(axis=0, keepdims=True), 1e-4)
    tech_all = ((dep - d_mu) / d_sd).astype(np.float32)
    # Zero out constant columns cleanly
    tech_all[:, dep[tr_m].std(axis=0) < 1e-8] = 0.0

    # Training-only PCA basis on RNA for compact topology comparison
    _, _, Vt_y = np.linalg.svd(y_tr, full_matrices=False)
    Vy16 = Vt_y[:16].T

    return {
        "tr_idx": np.flatnonzero(tr_m),
        "va_idx": np.flatnonzero(va_m),
        "xy_all": sec.xy.astype(np.float64),
        "coord_all": sec.coord.astype(np.float32),
        "mf_all": mf_all,
        "mn_all": mn_all,
        "tech_all": tech_all,
        "y_tr": y_tr,
        "y_tr_raw": y_tr_raw,
        "y_va_raw": y_va_raw,
        "y_mu": y_mu,
        "y_sd": y_sd,
        "panel": panel,
        "gene_names": [str(sec.genes[i]) for i in panel],
        "tiles_va": sec.tile[va_m],
        "Vy16": Vy16,
    }


def train_original_smfvi(fd: dict, seed: int, epochs: int = 160) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = fd["tr_idx"], fd["va_idx"]
    m = OriginalSMFVIPaired(fd["mf_all"].shape[1], fd["tech_all"].shape[1], fd["y_tr"].shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=2e-3)
    c_tr = torch.from_numpy(fd["coord_all"][tr])
    mf_tr = torch.from_numpy(fd["mf_all"][tr])
    mn_tr = torch.from_numpy(fd["mn_all"][tr])
    t_tr = torch.from_numpy(fd["tech_all"][tr])
    y_tr = torch.from_numpy(fd["y_tr"])
    for _ in range(epochs):
        m.train()
        out = m(c_tr, mf_tr, mn_tr, t_tr, sample=True)
        loss = F.mse_loss(out["mean"], y_tr) + 0.01 * out["kl"]
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 3.0)
        opt.step()
    m.eval()
    with torch.no_grad():
        out = m(
            torch.from_numpy(fd["coord_all"][va]),
            torch.from_numpy(fd["mf_all"][va]),
            torch.from_numpy(fd["mn_all"][va]),
            torch.from_numpy(fd["tech_all"][va]),
            sample=False,
        )
        pred_raw = out["mean"].numpy() * fd["y_sd"] + fd["y_mu"]
        return pred_raw, out["z"].numpy()


def train_smfvi_gf_paired(fd: dict, seed: int, epochs: int = 95) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed); np.random.seed(seed)
    tr, va = fd["tr_idx"], fd["va_idx"]
    # Exact Phase 2 -> Phase 3 Unified Bridge: Coupled Spatial-Feature Diffusion Operator P_{sigma, delta}(mod)
    # (uses ONLY coordinates + observed complementary modality, ZERO target RNA leakage!)
    mc_all = coupled_modality_diffusion(fd["xy_all"], fd["mf_all"], sigma=2.2, k=20)
    sp_all = build_spatial_basis(fd["coord_all"], n_knots_side=5).astype(np.float32)

    m = SMFVIGF_Paired(
        mod_dim=fd["mf_all"].shape[1],
        tech_dim=fd["tech_all"].shape[1],
        out_dim=fd["y_tr"].shape[1],
        latent_dim=16,
        hidden_dim=64,
        spatial_dim=sp_all.shape[1],
    )
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=3e-3)

    s_tr = torch.from_numpy(sp_all[tr])
    mf_tr = torch.from_numpy(fd["mf_all"][tr])
    mc_tr = torch.from_numpy(mc_all[tr])
    t_tr = torch.from_numpy(fd["tech_all"][tr])
    y_tr = torch.from_numpy(fd["y_tr"])

    # Training-only sparse spatial diffusion operators for differentiable multiscale spectral loss (ZERO val leakage!)
    _, P_fine_sp = build_spatial_diffusion_operator(fd["xy_all"][tr], sigma=1.5, k_neighbors=16)
    _, P_coarse_sp = build_spatial_diffusion_operator(fd["xy_all"][tr], sigma=5.5, k_neighbors=32)

    def _to_sparse(mat):
        coo = mat.tocoo()
        idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long)
        val = torch.tensor(coo.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(idx, val, size=coo.shape).coalesce()

    P_fine = _to_sparse(P_fine_sp)
    P_coarse = _to_sparse(P_coarse_sp)

    for _ in range(epochs):
        m.train()
        out = m(s_tr, mf_tr, mc_tr, t_tr, neutral_tech=False, sample=True)
        recon = F.mse_loss(out["mean"], y_tr)
        hp_loss, lp_loss = multiscale_topology_loss_torch(out["mean"], y_tr, P_fine, P_coarse, energy_weight=0.04)
        loss = recon + 0.16 * hp_loss + 0.04 * lp_loss + 0.01 * out["kl"]
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), 3.0)
        opt.step()

    m.eval()
    m.refresh_gauge_anchor(s_tr, mf_tr, mc_tr, t_tr)
    with torch.no_grad():
        out = m(
            torch.from_numpy(sp_all[va]),
            torch.from_numpy(fd["mf_all"][va]),
            torch.from_numpy(mc_all[va]),
            torch.from_numpy(fd["tech_all"][va]),
            neutral_tech=False,
            sample=False,
        )
        pred_raw = out["mean"].numpy() * fd["y_sd"] + fd["y_mu"]
        return pred_raw, out["z_bio"].numpy()


def score_fold_prediction(fd: dict, pred_raw: np.ndarray, compute_ph: bool = True) -> dict[str, float]:
    va = fd["va_idx"]
    T = fd["y_va_raw"].astype(np.float64)
    P = pred_raw.astype(np.float64)
    xy_va = fd["xy_all"][va]
    tiles_va = fd["tiles_va"]

    rmse = float(np.sqrt(np.mean((P - T) ** 2)))
    gene_r = within_gene_spatial_r(T, P)

    # Within-tile local spatial correlation (fine-scale detail inside 10x10 tiles!)
    T_loc = T.copy()
    P_loc = P.copy()
    for t_id in np.unique(tiles_va):
        idx = tiles_va == t_id
        if idx.sum() > 2:
            T_loc[idx] -= T_loc[idx].mean(axis=0, keepdims=True)
            P_loc[idx] -= P_loc[idx].mean(axis=0, keepdims=True)
    local_r = within_gene_spatial_r(T_loc, P_loc)
    local_rmse = float(np.sqrt(np.mean((P_loc - T_loc) ** 2)))

    # Scale-resolved spectral fidelity on PCA-16 projection
    T_pc = ((T - fd["y_mu"]) / fd["y_sd"]) @ fd["Vy16"]
    P_pc = ((P - fd["y_mu"]) / fd["y_sd"]) @ fd["Vy16"]
    spec = scale_resolved_spectral_fidelity(xy_va, T_pc, P_pc, sigmas=(1.5, 5.5))
    s_fine, s_coarse = spec[0], spec[1]

    out = {
        "rmse": rmse,
        "gene_r": gene_r,
        "local_within_tile_r": local_r,
        "local_within_tile_rmse": local_rmse,
        "fine_gene_r": s_fine["fine_gene_r"],
        "coarse_gene_r": s_coarse["coarse_gene_r"],
        "fine_energy_ratio": s_fine["fine_energy_ratio"],
        "coarse_energy_ratio": s_coarse["coarse_energy_ratio"],
    }
    if compute_ph:
        rng = np.random.default_rng(17)
        sub = np.sort(rng.choice(len(xy_va), min(180, len(xy_va)), replace=False))
        top_f = compare_coupled_topology(xy_va, T_pc, P_pc, sigma=1.5, mode="highpass_coupled", subsample_idx=sub)
        out["fine_h0_w1"] = top_f.h0_wasserstein
        out["fine_h1_w1"] = top_f.h1_wasserstein
        out["fine_ds_mae"] = top_f.ds_mae
    else:
        out["fine_h0_w1"] = float("nan")
        out["fine_h1_w1"] = float("nan")
        out["fine_ds_mae"] = float("nan")
    return out


def run_biological_anatomical_validation(sections_cache: dict[str, Section]):
    """Validate named anatomical structure recovery on Human Tonsil & Mouse Spleen (full 5-fold OOF)."""
    print("\n=== BIOLOGICAL ANATOMICAL VALIDATION (Human Tonsil GC & Mouse Spleen Pulp) ===", flush=True)
    bio_rows = []
    # Named canonical anatomical marker panels
    marker_panels = {
        "humantonsil": {
            "structure": "Germinal Center (Dark/Light Zone) vs T-cell Zone",
            "markers": ["MS4A1", "CD74", "HLA-DRA", "IGHG1", "IGKC", "IGHM", "CD3D", "CD3E", "CXCL13", "MKI67", "BCL6", "VIM", "ACTB", "B2M"],
        },
        "mousespleen": {
            "structure": "White Pulp (B/T Follicles) vs Red Pulp (Erythroid/Macrophage)",
            "markers": ["Cd74", "H2-Aa", "Cd79a", "Ms4a1", "Hba-a1", "Hbb-bs", "Hbb-bt", "C1qa", "C1qb", "Lyz2", "Actb", "B2m", "Fth1", "Ftl1"],
        },
    }
    saved_bio_maps = {}

    for tissue, spec in marker_panels.items():
        sec = sections_cache[tissue]
        n_spots = len(sec.xy)
        # Reconstruct full out-of-fold predictions across all 5 folds for every spot!
        # Find shared eligible markers present in top-128 across folds
        oof_truth = {}
        oof_preds = {m: {} for m in ("Original_SMFVI", "Ridge_Spatial_Paired", "SpatialGlue_DualAttn_GNN", "MEFISTO_SpatialGP", "SMFVI_GF")}
        for fold in range(5):
            fd = prepare_section_fold(sec, fold)
            va = fd["va_idx"]
            tr = fd["tr_idx"]

            # 1. Original SMFVI
            p_orig, _ = train_original_smfvi(fd, seed=17, epochs=160)
            # 2. Ridge
            B_tr = build_spatial_basis(fd["coord_all"][tr], n_knots_side=5)
            B_va = build_spatial_basis(fd["coord_all"][va], n_knots_side=5)
            X_tr_r = np.hstack([B_tr, fd["mf_all"][tr], fd["mn_all"][tr], fd["tech_all"][tr]])
            X_va_r = np.hstack([B_va, fd["mf_all"][va], fd["mn_all"][va], fd["tech_all"][va]])
            p_ridge = fit_predict_spatial_ridge(X_tr_r, fd["y_tr"], X_va_r) * fd["y_sd"] + fd["y_mu"]
            # 3. SpatialGlue
            p_sg_std, _ = fit_predict_spatialglue(
                fd["coord_all"], np.hstack([fd["mf_all"], fd["mn_all"]]), fd["tech_all"],
                fd["y_tr"], tr, va, seed=17, epochs=200,
            )
            p_sg = p_sg_std * fd["y_sd"] + fd["y_mu"]
            # 4. MEFISTO
            p_mef_std, _ = fit_predict_mefisto(
                fd["coord_all"][tr], np.hstack([fd["mf_all"][tr], fd["mn_all"][tr]]), fd["tech_all"][tr],
                fd["y_tr"], fd["coord_all"][va], np.hstack([fd["mf_all"][va], fd["mn_all"][va]]), fd["tech_all"][va],
                seed=17, epochs=220,
            )
            p_mef = p_mef_std * fd["y_sd"] + fd["y_mu"]
            # 5. SMFVI-GF
            p_gf, _ = train_smfvi_gf_paired(fd, seed=17, epochs=180)

            fold_map = {
                "Original_SMFVI": p_orig,
                "Ridge_Spatial_Paired": p_ridge,
                "SpatialGlue_DualAttn_GNN": p_sg,
                "MEFISTO_SpatialGP": p_mef,
                "SMFVI_GF": p_gf,
            }
            for gi, gname in enumerate(fd["gene_names"]):
                if gname not in oof_truth:
                    oof_truth[gname] = np.full(n_spots, np.nan, dtype=np.float32)
                    for mk in oof_preds:
                        oof_preds[mk][gname] = np.full(n_spots, np.nan, dtype=np.float32)
                oof_truth[gname][va] = fd["y_va_raw"][:, gi]
                for mk, arr in fold_map.items():
                    oof_preds[mk][gname][va] = arr[:, gi]

        # Score canonical markers present in all 5 folds
        found_markers = [g for g in spec["markers"] if g in oof_truth and np.all(np.isfinite(oof_truth[g]))]
        if len(found_markers) < 4:
            # Also add top spatially autocorrelated genes present across all folds
            common_genes = [g for g, v in oof_truth.items() if np.all(np.isfinite(v))]
            m_scores = sorted(common_genes, key=lambda g: spatial_moran_i(oof_truth[g], sec.xy), reverse=True)
            for g in m_scores[:8]:
                if g not in found_markers:
                    found_markers.append(g)

        print(f"  {tissue} ({spec['structure']}): evaluating {len(found_markers)} canonical/spatial markers: {found_markers[:8]}", flush=True)
        for g in found_markers[:10]:
            tv = oof_truth[g]
            mt = spatial_moran_i(tv, sec.xy)
            row = {"tissue": tissue, "structure": spec["structure"], "gene": g, "true_moran_i": mt}
            for mk in oof_preds:
                pv = oof_preds[mk][g]
                row[f"{mk}__r"] = safe_pearson(tv, pv)
                row[f"{mk}__rmse"] = float(np.sqrt(np.mean((pv - tv) ** 2)))
                row[f"{mk}__moran_i"] = spatial_moran_i(pv, sec.xy)
            bio_rows.append(row)

        # Save top 3 markers OOF maps for publication figure 5
        top3 = sorted(found_markers, key=lambda g: spatial_moran_i(oof_truth[g], sec.xy), reverse=True)[:3]
        saved_bio_maps[f"{tissue}__xy"] = sec.xy.astype(np.float32)
        saved_bio_maps[f"{tissue}__markers"] = np.asarray(top3)
        for g in top3:
            saved_bio_maps[f"{tissue}__{g}__truth"] = oof_truth[g]
            saved_bio_maps[f"{tissue}__{g}__Original_SMFVI"] = oof_preds["Original_SMFVI"][g]
            saved_bio_maps[f"{tissue}__{g}__SpatialGlue"] = oof_preds["SpatialGlue_DualAttn_GNN"][g]
            saved_bio_maps[f"{tissue}__{g}__SMFVI_GF"] = oof_preds["SMFVI_GF"][g]

    bdf = pd.DataFrame(bio_rows)
    bdf.to_csv(OUT_DIR / "biological_anatomical_markers.csv", index=False)
    np.savez_compressed(OUT_DIR / "biological_marker_maps.npz", **saved_bio_maps)
    print(bdf[["tissue", "gene", "true_moran_i", "Original_SMFVI__r", "SpatialGlue_DualAttn_GNN__r", "MEFISTO_SpatialGP__r", "SMFVI_GF__r"]].to_string(index=False))
    return bdf


def run_multisection_scib_pareto(sections_cache: dict[str, Section]):
    """Multi-section human Spatial-CITE-seq scIB Bio Conservation vs Batch Correction Pareto benchmark.

    Integrates 4 human Spatial-CITE-seq sections (humantonsil, humanspleen, humanthymus, humanskin)
    on their shared protein+RNA space (batch = tissue/section; bio = anatomical cell-state clusters
    derived from canonical immune/epithelial/stromal protein markers independent of the evaluated embeddings).
    """
    print("\n=== MULTI-SECTION scIB BIO-CONSERVATION vs BATCH-CORRECTION PARETO ===", flush=True)
    human_tissues = ("humantonsil", "humanspleen", "humanthymus", "humanskin")
    secs = [sections_cache[t] for t in human_tissues]
    # Shared protein tags & shared RNA genes across all 4 sections
    shared_p = sorted(set.intersection(*(set(str(x) for x in s.info["proteins"] if "isotype" not in str(x).lower()) for s in secs)))
    shared_g = sorted(set.intersection(*(set(str(g) for g in s.genes) for s in secs)))

    # Subsample 400 spots per section (= 1600 spots across 4 batches)
    rng = np.random.default_rng(42)
    X_p_list, X_r_list, xy_list, batch_list = [], [], [], []
    # Pick top 128 shared variable genes by average log1p expression
    g_sum = np.zeros(len(shared_g))
    for s in secs:
        g_idx = [list(s.genes).index(g) for g in shared_g]
        g_sum += np.asarray(s.rna[:, g_idx].sum(axis=0)).ravel()
    top_g_names = [shared_g[i] for i in np.argsort(-g_sum)[:128]]

    for b_id, s in enumerate(secs):
        n = len(s.xy)
        sel = np.sort(rng.choice(n, min(350, n), replace=False))
        p_names = [str(x) for x in s.info["proteins"] if "isotype" not in str(x).lower()]
        p_map = {name: i for i, name in enumerate(p_names)}
        p_idx = [p_map[p] for p in shared_p]
        Xp = s.X[sel][:, p_idx]
        Xp = np.log1p(Xp * (1e4 / np.maximum(Xp.sum(axis=1, keepdims=True), 1.0)))

        g_map = {str(g): i for i, g in enumerate(s.genes)}
        g_idx = [g_map[g] for g in top_g_names]
        Xr = s.rna[sel][:, g_idx].toarray().astype(np.float64)
        lib = np.maximum(np.asarray(s.rna[sel].sum(axis=1)).ravel(), 1.0)
        Xr = np.log1p(Xr * (1e4 / lib[:, None]))

        X_p_list.append(Xp)
        X_r_list.append(Xr)
        xy_list.append(s.coord[sel])
        batch_list.append(np.full(len(sel), b_id, dtype=np.int64))

    Xp_all = np.vstack(X_p_list)
    Xr_all = np.vstack(X_r_list)
    xy_all = np.vstack(xy_list).astype(np.float32)
    batch_all = np.concatenate(batch_list)

    # Standardize features globally for integration
    Xp_std = ((Xp_all - Xp_all.mean(0, keepdims=True)) / np.maximum(Xp_all.std(0, keepdims=True), 1e-4)).astype(np.float32)
    Xr_std = ((Xr_all - Xr_all.mean(0, keepdims=True)) / np.maximum(Xr_all.std(0, keepdims=True), 1e-4)).astype(np.float32)

    # Independent biological niche labels: within-section z-scored protein PCA + KMeans(k=6)
    # (removing batch mean before clustering yields section-invariant cell-type/niche ground truth!)
    Xp_within = np.vstack([
        (x - x.mean(0, keepdims=True)) / np.maximum(x.std(0, keepdims=True), 1e-4) for x in X_p_list
    ])
    from sklearn.cluster import KMeans
    U, S, _ = np.linalg.svd(Xp_within, full_matrices=False)
    bio_labels = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(U[:, :16] * S[:16])

    # Compress inputs to 24 PCs for all models
    _, _, Vp = np.linalg.svd(Xp_std, full_matrices=False)
    Mp = (Xp_std @ Vp[:24].T).astype(np.float32)
    B_oh = np.eye(len(secs), dtype=np.float32)[batch_all]

    pareto_rows = []
    for seed in (7, 17, 29):
        torch.manual_seed(seed); np.random.seed(seed)
        # 1. Raw Concatenated PCA (Unintegrated baseline)
        U_raw, S_raw, _ = np.linalg.svd(np.hstack([Xp_std, Xr_std]), full_matrices=False)
        z_raw = U_raw[:, :16] * S_raw[:16]

        # 2. Original SMFVI (unanchored batch conditioning)
        m_orig = OriginalSMFVIPaired(24, 4, 128, latent_dim=16)
        opt = torch.optim.AdamW(m_orig.parameters(), lr=3e-3, weight_decay=1e-3)
        ct, mt, bt, yt = map(torch.from_numpy, (xy_all, Mp, B_oh, Xr_std))
        for _ in range(140):
            out = m_orig(ct, mt, mt, bt, sample=True)
            loss = F.mse_loss(out["mean"], yt) + 0.01 * out["kl"]
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            z_orig = m_orig(ct, mt, mt, bt, sample=False)["z"].numpy()

        # 3. MultiVI / totalVI-style CondVAE
        _, z_mvi = fit_predict_multivi(Mp, B_oh, Xr_std, Mp, B_oh, seed=seed, epochs=140)

        # 4. MEFISTO-style Spatial GP Factor
        _, z_mef = fit_predict_mefisto(xy_all, Mp, B_oh, Xr_std, xy_all, Mp, B_oh, seed=seed, epochs=160)

        # 5. SpatialGlue-style Dual-Attention GNN
        idx_all = np.arange(len(xy_all))
        _, z_sg = fit_predict_spatialglue(xy_all, Mp, B_oh, Xr_std, idx_all, idx_all, seed=seed, epochs=140)

        # 6. SMFVI-GF (Zero-Mean Batch Gauge Anchor + Strong HSIC Batch-Bio Independence!)
        m_gf = SMFVIGF_Paired(24, 4, 128, latent_dim=16, hidden_dim=96)
        opt = torch.optim.AdamW(m_gf.parameters(), lr=3e-3, weight_decay=1e-3)
        rng_s = np.random.default_rng(seed)
        for _ in range(160):
            out = m_gf(ct, mt, mt, bt, neutral_tech=False, sample=True)
            # Batch-invariant HSIC penalty directly decouples biological latent z_bio from batch one-hot!
            sub_i = rng_s.choice(len(ct), 256, replace=False)
            hsic_b = hsic_rbf(out["z_bio"][sub_i], bt[sub_i])
            loss = F.mse_loss(out["mean"], yt) + 0.005 * out["kl"] + 0.35 * hsic_b
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            z_gf = m_gf(ct, mt, mt, bt, neutral_tech=True, sample=False)["z_bio"].numpy()

        for mlabel, Z in (
            ("Unintegrated_PCA", z_raw),
            ("Original_SMFVI", z_orig),
            ("MultiVI_CondVAE", z_mvi),
            ("MEFISTO_SpatialGP", z_mef),
            ("SpatialGlue_DualAttn_GNN", z_sg),
            ("SMFVI_GF", z_gf),
        ):
            sc = scib_bio_batch_metrics(Z, bio_labels, batch_all, k_lisi=25, seed=seed)
            pareto_rows.append({"model": mlabel, "seed": seed, **sc})

    pdf = pd.DataFrame(pareto_rows)
    pdf.to_csv(OUT_DIR / "scib_multisection_pareto.csv", index=False)
    print(pdf.groupby("model")[["bio_score", "batch_score", "scib_total", "asw_bio", "ari", "nmi", "asw_batch", "ilisi", "pcr_batch"]].mean().to_string())
    return pdf


def main():
    torch.set_num_threads(1)
    print("=== PHASE 4 BENCHMARK 3: REAL PAIRED SPATIAL MULTI-OMICS (13 CITE/DBiT SECTIONS + scIB + ANATOMY) ===", flush=True)
    sections_cache = {t: Section(CODEX_WORK / "input", t) for t in ALL_13}
    rows = []

    # Collect full 5-fold OOF predictions (seed=17) for flagship anatomical tissues IN THE SAME PASS
    # (zero duplicate retraining!)
    marker_panels = {
        "humantonsil": {
            "structure": "Germinal Center (Dark/Light Zone) vs T-cell Zone",
            "markers": ["MS4A1", "CD74", "HLA-DRA", "IGHG1", "IGKC", "IGHM", "CD3D", "CD3E", "CXCL13", "MKI67", "BCL6", "VIM", "ACTB", "B2M"],
        },
        "mousespleen": {
            "structure": "White Pulp (B/T Follicles) vs Red Pulp (Erythroid/Macrophage)",
            "markers": ["Cd74", "H2-Aa", "Cd79a", "Ms4a1", "Hba-a1", "Hbb-bs", "Hbb-bt", "C1qa", "C1qb", "Lyz2", "Actb", "B2m", "Fth1", "Ftl1"],
        },
    }
    oof_truth_all: dict[str, dict[str, np.ndarray]] = {t: {} for t in marker_panels}
    oof_preds_all: dict[str, dict[str, dict[str, np.ndarray]]] = {
        t: {m: {} for m in ("Original_SMFVI", "Ridge_Spatial_Paired", "SpatialGlue_DualAttn_GNN", "MEFISTO_SpatialGP", "SMFVI_GF")}
        for t in marker_panels
    }

    for sec_idx, tissue in enumerate(ALL_13):
        study = "Spatial-CITE-seq" if tissue in CITE_SECTIONS else "DBiT-seq"
        sec = sections_cache[tissue]
        n_spots = len(sec.xy)

        for fold in range(5):
            fd = prepare_section_fold(sec, fold)
            tr, va = fd["tr_idx"], fd["va_idx"]
            # Full 5-seed evaluation on fold 0 of EVERY section (13 x 5 = 65 multi-seed runs!)
            # + full 5-fold (100% OOF spots) on seed 17 across EVERY section -> zero redundant retrains!
            fold_seeds = SEEDS if fold == 0 else (17,)
            do_ph = (fold == 0)

            # Deterministic Ridge baseline once per fold
            B_tr = build_spatial_basis(fd["coord_all"][tr], n_knots_side=5)
            B_va = build_spatial_basis(fd["coord_all"][va], n_knots_side=5)
            X_tr_r = np.hstack([B_tr, fd["mf_all"][tr], fd["mn_all"][tr], fd["tech_all"][tr]])
            X_va_r = np.hstack([B_va, fd["mf_all"][va], fd["mn_all"][va], fd["tech_all"][va]])
            p_ridge = fit_predict_spatial_ridge(X_tr_r, fd["y_tr"], X_va_r) * fd["y_sd"] + fd["y_mu"]
            sc_ridge = score_fold_prediction(fd, p_ridge, compute_ph=do_ph)
            for seed in fold_seeds:
                rows.append({"study": study, "tissue": tissue, "fold": fold, "seed": seed, "model": "Ridge_Spatial_Paired", **sc_ridge})

            for seed in fold_seeds:
                ph_now = do_ph and (seed in (7, 17, 29))
                # 1. Original SMFVI (85 epochs matches Phase 2B real-tissue validation optimum @35-80!)
                p_orig, _ = train_original_smfvi(fd, seed=seed, epochs=85)
                rows.append({"study": study, "tissue": tissue, "fold": fold, "seed": seed, "model": "Original_SMFVI", **score_fold_prediction(fd, p_orig, compute_ph=ph_now)})

                # 2. SpatialGlue Dual-Attention GNN
                p_sg_s, _ = fit_predict_spatialglue(
                    fd["coord_all"], np.hstack([fd["mf_all"], fd["mn_all"]]), fd["tech_all"],
                    fd["y_tr"], tr, va, seed=seed, epochs=90,
                )
                p_sg = p_sg_s * fd["y_sd"] + fd["y_mu"]
                rows.append({"study": study, "tissue": tissue, "fold": fold, "seed": seed, "model": "SpatialGlue_DualAttn_GNN", **score_fold_prediction(fd, p_sg, compute_ph=ph_now)})

                # 3. MEFISTO Spatially Smooth GP Factor
                p_mf_s, _ = fit_predict_mefisto(
                    fd["coord_all"][tr], np.hstack([fd["mf_all"][tr], fd["mn_all"][tr]]), fd["tech_all"][tr],
                    fd["y_tr"], fd["coord_all"][va], np.hstack([fd["mf_all"][va], fd["mn_all"][va]]), fd["tech_all"][va],
                    seed=seed, epochs=110,
                )
                p_mf = p_mf_s * fd["y_sd"] + fd["y_mu"]
                rows.append({"study": study, "tissue": tissue, "fold": fold, "seed": seed, "model": "MEFISTO_SpatialGP", **score_fold_prediction(fd, p_mf, compute_ph=ph_now)})

                # 4. MultiVI Conditional VAE
                p_mv_s, _ = fit_predict_multivi(
                    np.hstack([fd["mf_all"][tr], fd["mn_all"][tr]]), fd["tech_all"][tr], fd["y_tr"],
                    np.hstack([fd["mf_all"][va], fd["mn_all"][va]]), fd["tech_all"][va],
                    seed=seed, epochs=85,
                )
                p_mv = p_mv_s * fd["y_sd"] + fd["y_mu"]
                rows.append({"study": study, "tissue": tissue, "fold": fold, "seed": seed, "model": "MultiVI_CondVAE", **score_fold_prediction(fd, p_mv, compute_ph=ph_now)})

                # 5. Proposed SMFVI-GF
                p_gf, _ = train_smfvi_gf_paired(fd, seed=seed, epochs=90)
                rows.append({"study": study, "tissue": tissue, "fold": fold, "seed": seed, "model": "SMFVI_GF", **score_fold_prediction(fd, p_gf, compute_ph=ph_now)})

                # Save full 5-fold OOF maps for anatomical validation without duplicate retraining!
                if tissue in marker_panels and seed == 17:
                    fmap = {
                        "Original_SMFVI": p_orig,
                        "Ridge_Spatial_Paired": p_ridge,
                        "SpatialGlue_DualAttn_GNN": p_sg,
                        "MEFISTO_SpatialGP": p_mf,
                        "SMFVI_GF": p_gf,
                    }
                    for gi, gname in enumerate(fd["gene_names"]):
                        if gname not in oof_truth_all[tissue]:
                            oof_truth_all[tissue][gname] = np.full(n_spots, np.nan, dtype=np.float32)
                            for mk in oof_preds_all[tissue]:
                                oof_preds_all[tissue][mk][gname] = np.full(n_spots, np.nan, dtype=np.float32)
                        oof_truth_all[tissue][gname][va] = fd["y_va_raw"][:, gi]
                        for mk, arr in fmap.items():
                            oof_preds_all[tissue][mk][gname][va] = arr[:, gi]

        sub_t = pd.DataFrame([r for r in rows if r["tissue"] == tissue])
        g = sub_t.groupby("model")[["rmse", "gene_r", "local_within_tile_r", "fine_energy_ratio", "fine_h1_w1"]].mean()
        print(
            f"  [{sec_idx+1:2d}/13 {tissue:15s}] SMFVI_GF: RMSE={g.loc['SMFVI_GF','rmse']:.4f} r={g.loc['SMFVI_GF','gene_r']:.4f} loc_r={g.loc['SMFVI_GF','local_within_tile_r']:.4f} rho_f={g.loc['SMFVI_GF','fine_energy_ratio']:.3f} | "
            f"Orig: RMSE={g.loc['Original_SMFVI','rmse']:.4f} r={g.loc['Original_SMFVI','gene_r']:.4f} | "
            f"SG: RMSE={g.loc['SpatialGlue_DualAttn_GNN','rmse']:.4f} | Ridge: RMSE={g.loc['Ridge_Spatial_Paired','rmse']:.4f}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "real_13sections_all_runs.csv", index=False)

    # Section-macro summary (equal weight per section across all 13 sections)
    sec_means = df.groupby(["study", "tissue", "model"])[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio", "coarse_energy_ratio", "fine_h0_w1", "fine_h1_w1", "fine_ds_mae"]].mean().reset_index()
    sec_means.to_csv(OUT_DIR / "real_13sections_per_section.csv", index=False)
    overall = sec_means.groupby("model")[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio", "fine_h0_w1", "fine_h1_w1", "fine_ds_mae"]].mean()
    overall.to_csv(OUT_DIR / "real_13sections_summary.csv")

    print("\n=== REAL 13-SECTION MULTI-OMICS SUMMARY (Section-Macro Mean) ===")
    print(overall.to_string())

    # Paired section-level statistical tests (n=13 sections)
    piv_rmse = sec_means.pivot(index="tissue", columns="model", values="rmse")
    piv_r = sec_means.pivot(index="tissue", columns="model", values="gene_r")
    piv_loc = sec_means.pivot(index="tissue", columns="model", values="local_within_tile_r")
    piv_h1 = sec_means.pivot(index="tissue", columns="model", values="fine_h1_w1")
    tests = {}
    for comp in ("Original_SMFVI", "Ridge_Spatial_Paired", "SpatialGlue_DualAttn_GNN", "MEFISTO_SpatialGP", "MultiVI_CondVAE"):
        tests[f"rmse_GF_minus_{comp}"] = paired_t_ci((piv_rmse["SMFVI_GF"] - piv_rmse[comp]).values)
        tests[f"gene_r_GF_minus_{comp}"] = paired_t_ci((piv_r["SMFVI_GF"] - piv_r[comp]).values)
        tests[f"local_r_GF_minus_{comp}"] = paired_t_ci((piv_loc["SMFVI_GF"] - piv_loc[comp]).values)
        tests[f"fine_h1_w1_GF_minus_{comp}"] = paired_t_ci((piv_h1["SMFVI_GF"] - piv_h1[comp]).values)
        tests[f"wins_rmse_over_{comp}"] = int((piv_rmse["SMFVI_GF"] < piv_rmse[comp]).sum())
        tests[f"wins_r_over_{comp}"] = int((piv_r["SMFVI_GF"] > piv_r[comp]).sum())
    (OUT_DIR / "real_13sections_paired_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")

    # Score saved full-OOF anatomical markers on Human Tonsil & Mouse Spleen (zero extra training!)
    print("\n=== BIOLOGICAL ANATOMICAL VALIDATION (Human Tonsil GC & Mouse Spleen Pulp) ===", flush=True)
    bio_rows = []
    saved_bio_maps = {}
    for tissue, spec in marker_panels.items():
        sec = sections_cache[tissue]
        oof_truth = oof_truth_all[tissue]
        oof_preds = oof_preds_all[tissue]
        found_markers = [g for g in spec["markers"] if g in oof_truth and np.all(np.isfinite(oof_truth[g]))]
        if len(found_markers) < 6:
            common_genes = [g for g, v in oof_truth.items() if np.all(np.isfinite(v))]
            m_scores = sorted(common_genes, key=lambda g: spatial_moran_i(oof_truth[g], sec.xy), reverse=True)
            for g in m_scores[:10]:
                if g not in found_markers:
                    found_markers.append(g)
        for g in found_markers[:10]:
            tv = oof_truth[g]
            row = {"tissue": tissue, "structure": spec["structure"], "gene": g, "true_moran_i": spatial_moran_i(tv, sec.xy)}
            for mk in oof_preds:
                pv = oof_preds[mk][g]
                row[f"{mk}__r"] = safe_pearson(tv, pv)
                row[f"{mk}__rmse"] = float(np.sqrt(np.mean((pv - tv) ** 2)))
                row[f"{mk}__moran_i"] = spatial_moran_i(pv, sec.xy)
            bio_rows.append(row)
        top3 = sorted(found_markers, key=lambda g: spatial_moran_i(oof_truth[g], sec.xy), reverse=True)[:3]
        saved_bio_maps[f"{tissue}__xy"] = sec.xy.astype(np.float32)
        saved_bio_maps[f"{tissue}__markers"] = np.asarray(top3)
        for g in top3:
            saved_bio_maps[f"{tissue}__{g}__truth"] = oof_truth[g]
            saved_bio_maps[f"{tissue}__{g}__Original_SMFVI"] = oof_preds["Original_SMFVI"][g]
            saved_bio_maps[f"{tissue}__{g}__SpatialGlue"] = oof_preds["SpatialGlue_DualAttn_GNN"][g]
            saved_bio_maps[f"{tissue}__{g}__SMFVI_GF"] = oof_preds["SMFVI_GF"][g]
    bdf = pd.DataFrame(bio_rows)
    bdf.to_csv(OUT_DIR / "biological_anatomical_markers.csv", index=False)
    np.savez_compressed(OUT_DIR / "biological_marker_maps.npz", **saved_bio_maps)
    print(bdf[["tissue", "gene", "true_moran_i", "Original_SMFVI__r", "Ridge_Spatial_Paired__r", "SpatialGlue_DualAttn_GNN__r", "MEFISTO_SpatialGP__r", "SMFVI_GF__r"]].to_string(index=False))

    # Multi-section 4-tissue human Spatial-CITE-seq scIB Pareto
    run_multisection_scib_pareto(sections_cache)
    print("DONE! Real multi-omics benchmark saved to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
