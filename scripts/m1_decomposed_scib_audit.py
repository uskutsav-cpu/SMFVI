#!/usr/bin/env python3
"""Milestone 1 — Task 5: Decomposed scIB Evaluation (Same-Tissue Replicates + Cross-Organ Guardrail).

Resolves the M1 scIB vulnerability where 4-organ human integration (`humantonsil`, `humanspleen`,
`humanthymus`, `humanskin`) reported high `iLISI = 0.799` / `pcr = 0.999` despite organ identity
being confounded with batch (violating Theorem 2 Condition C1).

Evaluates 3 real multi-section cohorts across 5 seeds `(7, 17, 29, 43, 59)`, ALWAYS decomposing
Bio Conservation (`asw_bio`, `ari`, `nmi`, `clisi`, `bio_score`) SEPARATELY from Batch Correction
(`asw_batch`, `ilisi`, `pcr_batch`, `batch_score`) and enforcing an explicit Over-Correction Guardrail:

  Cohort A (Same-Tissue Multimodal Replicates — C1 HOLDS):
    DBiT-seq E10 Mouse Embryo (4 sections: dbit0702, dbit0713, dbit0719, dbit0725; 22 shared proteins
    + top-128 shared variable genes; 350 spots/section = 1,400 spots).

  Cohort B (Same-Tissue Paired-Donor Serial Replicates — C1 HOLDS STRONGLY):
    GSE293065 Human Osteosarcoma Visium FFPE (all 7 paired multi-section donors = 14 sections,
    7 replicate-A vs 7 replicate-B sections from the SAME patients' tumors; 501 shared genes;
    150 spots/section = 2,100 spots). Evaluates both replicate-pair mixing (rep_A vs rep_B) and
    full 14-section mixing alongside biological tumor-niche conservation.

  Cohort C (Cross-Organ Confounded Stress Test — C1 VIOLATED; Over-Correction Guardrail):
    4-Organ Human Spatial-CITE-seq (`humantonsil`, `humanspleen`, `humanthymus`, `humanskin`;
    282 shared proteins + 128 shared genes; 350 spots/organ = 1,400 spots).
    Computes explicit Organ-Identity Preservation guardrails (`organ_knn_purity`, `organ_asw`, and
    canonical organ-specific marker panel R^2 on KRT10/KRT14/KRT5/DSP, IGKC/IGHG1/MS4A1/CD74,
    CD1A/CD4/CD8A, HBB/HBA1/HBA2/CD163/MARCO) to expose and guard against biological over-correction!
"""

from __future__ import annotations

import os
for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_v] = "1"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, silhouette_score
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

CODEX_WORK = Path("/Users/swethasunilkumar/Documents/Codex/2026-12-28/now-look-deeply-into-my-smfvi-2/work")
sys.path.insert(0, str(CODEX_WORK / "next"))
from data import Section

from smfvi_ft.baselines import fit_predict_mefisto, fit_predict_multivi, fit_predict_spatialglue
from smfvi_ft.gauge_theory import hsic_rbf
from smfvi_ft.metrics import paired_t_ci, scib_bio_batch_metrics
from smfvi_ft.model_smfvi_gf import SMFVIGF_Paired

OUT_DIR = PROJ_ROOT / "results" / "m1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEEDS = (7, 17, 29, 43, 59)

ORGAN_MARKERS = [
    "KRT10", "KRT14", "KRT5", "DSP",          # Skin epidermal / keratinocyte
    "IGKC", "IGHG1", "MS4A1", "CD74",         # Tonsil / B-cell germinal center
    "CD1A", "CD4", "CD8A",                    # Thymus T-cell development
    "HBB", "HBA1", "HBA2", "CD163", "MARCO",  # Spleen erythroid red pulp / macrophage
]


class _OriginalSMFVIIntegration(nn.Module):
    """Matched local implementation of unanchored monolithic SMFVI PoE for integration."""

    def __init__(self, mod_dim: int, tech_dim: int, out_dim: int, latent_dim: int = 16, hidden: int = 64):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(3, dtype=torch.float32)) * np.pi)
        self.field = nn.Sequential(
            nn.Linear(14, 48), nn.LayerNorm(48), nn.GELU(),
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


def estimate_unsupervised_c1_overlap(
    X_features: np.ndarray, batch_labels: np.ndarray, *, k_top: int = 5, threshold: float = 0.52, span: float = 0.28
) -> dict[str, np.ndarray | float]:
    """Unsupervised Condition-C1 Cross-Batch Biological Support-Overlap Estimator (ZERO bio label leakage!).

    For each spot i in batch b_i, compares its top-k cross-batch cosine similarity (b_j != b_i)
    against its top-k within-batch cosine similarity (b_j == b_i, j != i) on L2-normalized features:
        r_i = mean_top5_cross_cos(i) / max(mean_top5_within_cos(i), 1e-4)
        w_i^{C1} = clip((r_i - threshold) / span, 0, 1)

    - Same-tissue replicates (C1 satisfied): high cross/within cosine ratio -> high w_i^{C1},
      identifying genuine cross-batch biological anchor neighbors `anchor_idx[i]` (top-3 in other batches).
    - Cross-organ confounded cohorts (C1 violated): organ-unique compartments (e.g., skin keratinocytes,
      thymic cortex) exhibit low cross/within ratio -> w_i^{C1} = 0 (ZERO over-correction pull!).
    """
    X = np.asarray(X_features, dtype=np.float64)
    b = np.asarray(batch_labels)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    S = Xn @ Xn.T
    same = (b[:, None] == b[None, :])

    S_cross = np.where(same, -2.0, S)
    top_k_idx = np.argpartition(S_cross, -k_top, axis=1)[:, -k_top:]
    top_k_vals = np.take_along_axis(S_cross, top_k_idx, axis=1)
    # Sort top-k descending so anchor_idx[:, :3] are the exact top-3 cross-batch biological anchors
    order = np.argsort(-top_k_vals, axis=1)
    top_k_idx = np.take_along_axis(top_k_idx, order, axis=1)
    top_k_vals = np.take_along_axis(top_k_vals, order, axis=1)
    cross_top = top_k_vals.mean(axis=1)

    S_in = np.where((~same) | np.eye(len(b), dtype=bool), -2.0, S)
    in_vals = np.partition(S_in, -k_top, axis=1)[:, -k_top:]
    in_top = np.maximum(in_vals.mean(axis=1), 1e-4)

    ratio = cross_top / in_top
    w_c1 = np.clip((ratio - threshold) / span, 0.0, 1.0).astype(np.float32)
    return {
        "ratio": ratio.astype(np.float32),
        "weights": w_c1,
        "anchor_idx": top_k_idx[:, :3].astype(np.int64),
        "median_ratio": float(np.median(ratio)),
        "active_fraction": float(np.mean(w_c1 > 0.0)),
        "mean_weight": float(np.mean(w_c1)),
    }


def c1_guardrailed_alignment_loss(
    z_bio: torch.Tensor,
    batch_oh: torch.Tensor,
    w_c1: torch.Tensor,
    anchor_idx: torch.Tensor,
    rng: np.random.Generator,
) -> torch.Tensor:
    """C1-Aware Shared-Support Conditional Alignment & HSIC Loss:
    Aligns each C1-overlapping spot i toward its cross-batch biological anchors (weighted by w_i^{C1}),
    and applies gentle HSIC ONLY on high-overlap C1-shared spots (w_i^{C1} > 0.35), leaving
    organ-unique compartments (w_i^{C1} == 0) completely unperturbed!"""
    w_sum = w_c1.sum()
    if float(w_sum) < 1.0:
        return z_bio.new_zeros(())
    # 1. Weighted cross-batch biological-anchor alignment (preserves within-batch bio clusters!)
    z_anc = z_bio[anchor_idx].mean(dim=1).detach()
    align_mse = (w_c1 * (z_bio - z_anc).square().mean(dim=-1)).sum() / w_sum.clamp_min(1.0)

    # 2. Gentle HSIC restricted STRICTLY to spots with strong C1 cross-batch support (w_i > 0.35)
    high_idx = torch.nonzero(w_c1 > 0.35, as_tuple=False).squeeze(-1).numpy()
    if len(high_idx) >= 32:
        sub = rng.choice(high_idx, min(192, len(high_idx)), replace=False)
        sub_t = torch.from_numpy(sub.astype(np.int64))
        mean_w = float(w_c1.mean())
        hsic_part = (0.04 * mean_w) * hsic_rbf(z_bio[sub_t], batch_oh[sub_t])
    else:
        hsic_part = z_bio.new_zeros(())
    return 0.65 * align_mse + hsic_part


def organ_preservation_metrics(
    Z: np.ndarray, organ_labels: np.ndarray, marker_matrix: np.ndarray, k: int = 25
) -> dict[str, float]:
    """Cross-organ over-correction guardrail diagnostics."""
    Z64 = np.asarray(Z, dtype=np.float64)
    org = np.asarray(organ_labels)
    n = len(Z64)
    kk = min(k, n - 1)
    nbrs = cKDTree(Z64).query(Z64, k=kk + 1)[1][:, 1:]
    purity = float(np.mean(org[nbrs] == org[:, None]))
    organ_asw = float((silhouette_score(Z64, org) + 1.0) / 2.0)

    # Cross-validated (5-fold deterministic) linear R^2 predicting canonical organ-specific gene markers from Z
    rng = np.random.default_rng(42)
    perm = rng.permutation(n)
    folds = np.array_split(perm, 5)
    preds = np.zeros_like(marker_matrix, dtype=np.float64)
    for fi in range(5):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        reg = Ridge(alpha=10.0)
        reg.fit(Z64[tr], marker_matrix[tr])
        preds[va] = reg.predict(Z64[va])
    r2s = []
    for g in range(marker_matrix.shape[1]):
        if np.std(marker_matrix[:, g]) > 1e-6:
            r2s.append(float(max(0.0, r2_score(marker_matrix[:, g], preds[:, g]))))
    marker_r2 = float(np.mean(r2s)) if r2s else 0.0
    return {
        "organ_knn_purity": purity,
        "organ_asw": organ_asw,
        "organ_marker_r2": marker_r2,
    }


def run_cohort_benchmark(
    cohort_name: str,
    c1_status: str,
    xy_all: np.ndarray,
    Mp: np.ndarray,
    Xr_std: np.ndarray,
    B_oh: np.ndarray,
    bio_labels: np.ndarray,
    batch_labels: np.ndarray,
    *,
    c1_input_features: np.ndarray,
    extra_eval_fn=None,
    hsic_lambdas: tuple[float, ...] = (0.0, 0.015, 0.04, 0.12, 0.35),
) -> pd.DataFrame:
    """Run all matched baselines + SMFVI-GF HSIC sweep + C1-Aware Conditional HSIC across 5 seeds."""
    print(f"\n--- Running Decomposed scIB Cohort: {cohort_name} ({c1_status}, N={len(xy_all)}, batches={B_oh.shape[1]}) ---", flush=True)
    c1_info = estimate_unsupervised_c1_overlap(c1_input_features, batch_labels)
    mean_c1_overlap = float(c1_info["mean_weight"])
    w_c1_t = torch.from_numpy(c1_info["weights"])
    anc_t = torch.from_numpy(c1_info["anchor_idx"])
    print(
        f"  Unsupervised C1 overlap diagnostic: median_cross/in_cos={c1_info['median_ratio']:.3f}, "
        f"active_frac={c1_info['active_fraction']:.2f}, mean_w_c1={mean_c1_overlap:.3f}",
        flush=True,
    )

    ct = torch.from_numpy(xy_all.astype(np.float32))
    mt = torch.from_numpy(Mp.astype(np.float32))
    bt = torch.from_numpy(B_oh.astype(np.float32))
    yt = torch.from_numpy(Xr_std.astype(np.float32))

    # Deterministic Unintegrated PCA baseline
    U_raw, S_raw, _ = np.linalg.svd(np.hstack([Mp, Xr_std]), full_matrices=False)
    z_raw = U_raw[:, :16] * S_raw[:16]

    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)

        # 1. Unintegrated PCA
        sc_raw = scib_bio_batch_metrics(z_raw, bio_labels, batch_labels, k_lisi=25, seed=seed)
        ext_raw = extra_eval_fn(z_raw) if extra_eval_fn else {}
        base_bio = sc_raw["bio_score"]
        base_m_r2 = ext_raw.get("organ_marker_r2", float("nan"))

        def _record(mlabel: str, Z: np.ndarray, lam_val: float = float("nan")):
            sc = scib_bio_batch_metrics(Z, bio_labels, batch_labels, k_lisi=25, seed=seed)
            ext = extra_eval_fn(Z) if extra_eval_fn else {}
            bio_ret = sc["bio_score"] / max(base_bio, 1e-8)
            bio_delta = sc["bio_score"] - base_bio
            guard_bio = bio_ret >= 0.90
            if extra_eval_fn and np.isfinite(base_m_r2) and base_m_r2 > 1e-6:
                m_ret = ext["organ_marker_r2"] / base_m_r2
                guard_all = bool(guard_bio and (m_ret >= 0.85))
                ext["organ_marker_r2_retention"] = float(m_ret)
            else:
                guard_all = bool(guard_bio)
            rows.append({
                "cohort": cohort_name,
                "c1_regime": c1_status,
                "mean_c1_overlap_est": mean_c1_overlap,
                "model": mlabel,
                "lambda_hsic": lam_val,
                "seed": seed,
                **sc,
                "bio_retention": float(bio_ret),
                "bio_delta_vs_uninteg": float(bio_delta),
                "guardrail_pass": guard_all,
                **ext,
            })

        _record("Unintegrated_PCA", z_raw)

        # 2. Original SMFVI (matched local impl.)
        m_orig = _OriginalSMFVIIntegration(Mp.shape[1], B_oh.shape[1], Xr_std.shape[1], latent_dim=16)
        opt = torch.optim.AdamW(m_orig.parameters(), lr=3e-3, weight_decay=1e-3)
        for _ in range(130):
            out = m_orig(ct, mt, mt, bt, sample=True)
            loss = F.mse_loss(out["mean"], yt) + 0.01 * out["kl"]
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        with torch.no_grad():
            z_orig = m_orig(ct, mt, mt, bt, sample=False)["z"].numpy()
        _record("Original_SMFVI", z_orig)

        # 3. MultiVI CondVAE (matched local impl.)
        _, z_mvi = fit_predict_multivi(Mp, B_oh, Xr_std, Mp, B_oh, seed=seed, epochs=130)
        _record("MultiVI_CondVAE", z_mvi)

        # 4. MEFISTO Spatial GP (matched local impl.)
        _, z_mef = fit_predict_mefisto(xy_all, Mp, B_oh, Xr_std, xy_all, Mp, B_oh, seed=seed, epochs=150)
        _record("MEFISTO_SpatialGP", z_mef)

        # 5. SpatialGlue Dual-Attention GNN (matched local impl.)
        idx_all = np.arange(len(xy_all))
        _, z_sg = fit_predict_spatialglue(xy_all, Mp, B_oh, Xr_std, idx_all, idx_all, seed=seed, epochs=130)
        _record("SpatialGlue_DualAttn_GNN", z_sg)

        # 6. SMFVI-GF Global HSIC Sweep (exposes C1-satisfied gain vs C1-violated over-correction!)
        for lam in hsic_lambdas:
            torch.manual_seed(seed); np.random.seed(seed)
            m_gf = SMFVIGF_Paired(Mp.shape[1], B_oh.shape[1], Xr_std.shape[1], latent_dim=16, hidden_dim=96)
            opt = torch.optim.AdamW(m_gf.parameters(), lr=3e-3, weight_decay=1e-3)
            rng_s = np.random.default_rng(seed)
            for _ in range(150):
                out = m_gf(ct, mt, mt, bt, neutral_tech=False, sample=True)
                loss = F.mse_loss(out["mean"], yt) + 0.005 * out["kl"]
                if lam > 0.0:
                    sub_i = rng_s.choice(len(ct), min(256, len(ct)), replace=False)
                    loss = loss + lam * hsic_rbf(out["z_bio"][sub_i], bt[sub_i])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            m_gf.eval()
            with torch.no_grad():
                z_gf = m_gf(ct, mt, mt, bt, neutral_tech=True, sample=False)["z_bio"].numpy()
            _record(f"SMFVI_GF_GlobalHSIC_{lam:g}", z_gf, lam_val=lam)

        # 7. Proposed C1-Aware Shared-Support Guardrailed SMFVI-GF (`SMFVI_GF_C1_Guardrailed`)
        torch.manual_seed(seed); np.random.seed(seed)
        m_c1 = SMFVIGF_Paired(Mp.shape[1], B_oh.shape[1], Xr_std.shape[1], latent_dim=16, hidden_dim=96)
        opt = torch.optim.AdamW(m_c1.parameters(), lr=3e-3, weight_decay=1e-3)
        rng_s = np.random.default_rng(seed + 1000)
        for _ in range(150):
            out = m_c1(ct, mt, mt, bt, neutral_tech=False, sample=True)
            c1_pen = c1_guardrailed_alignment_loss(out["z_bio"], bt, w_c1_t, anc_t, rng_s)
            loss = F.mse_loss(out["mean"], yt) + 0.005 * out["kl"] + c1_pen
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        m_c1.eval()
        with torch.no_grad():
            z_c1 = m_c1(ct, mt, mt, bt, neutral_tech=True, sample=False)["z_bio"].numpy()
        _record("SMFVI_GF_C1_Guardrailed", z_c1, lam_val=mean_c1_overlap)

    df = pd.DataFrame(rows)
    show_cols = ["bio_score", "batch_score", "scib_total", "bio_retention", "ilisi", "pcr_batch", "ari", "nmi", "guardrail_pass"]
    if extra_eval_fn is not None:
        show_cols += ["organ_knn_purity", "organ_marker_r2", "organ_marker_r2_retention"]
    print(df.groupby("model")[show_cols].mean().sort_values("batch_score", ascending=False).to_string())
    return df


def build_cohort_a_dbit_replicates():
    """Cohort A: Same-Tissue E10 Mouse Embryo DBiT-seq Replicates (4 sections, 22 shared proteins + RNA)."""
    tissues = ("dbit0702", "dbit0713", "dbit0719", "dbit0725")
    secs = [Section(CODEX_WORK / "input", t) for t in tissues]
    shared_p = sorted(set.intersection(*(set(str(x) for x in s.info["proteins"]) for s in secs)))
    shared_g = sorted(set.intersection(*(set(str(g) for g in s.genes) for s in secs)))

    g_sum = np.zeros(len(shared_g))
    for s in secs:
        g_map = {str(g): i for i, g in enumerate(s.genes)}
        g_idx = [g_map[g] for g in shared_g]
        g_sum += np.asarray(s.rna[:, g_idx].sum(axis=0)).ravel()
    top_g = [shared_g[i] for i in np.argsort(-g_sum)[:128]]

    rng = np.random.default_rng(42)
    Xp_list, Xr_list, xy_list, b_list = [], [], [], []
    for bid, s in enumerate(secs):
        n = len(s.xy)
        sel = np.sort(rng.choice(n, min(350, n), replace=False))
        p_map = {str(x): i for i, x in enumerate(s.info["proteins"])}
        Xp = s.X[sel][:, [p_map[p] for p in shared_p]]
        Xp = np.log1p(Xp * (1e4 / np.maximum(Xp.sum(axis=1, keepdims=True), 1.0)))

        g_map = {str(g): i for i, g in enumerate(s.genes)}
        Xr = s.rna[sel][:, [g_map[g] for g in top_g]].toarray().astype(np.float64)
        lib = np.maximum(np.asarray(s.rna[sel].sum(axis=1)).ravel(), 1.0)
        Xr = np.log1p(Xr * (1e4 / lib[:, None]))

        Xp_list.append(Xp); Xr_list.append(Xr)
        xy_list.append(s.coord[sel])
        b_list.append(np.full(len(sel), bid, dtype=np.int64))

    Xp_all = np.vstack(Xp_list)
    Xr_all = np.vstack(Xr_list)
    xy_all = np.vstack(xy_list).astype(np.float32)
    batch_all = np.concatenate(b_list)

    Xp_std = ((Xp_all - Xp_all.mean(0, keepdims=True)) / np.maximum(Xp_all.std(0, keepdims=True), 1e-4)).astype(np.float32)
    Xr_std = ((Xr_all - Xr_all.mean(0, keepdims=True)) / np.maximum(Xr_all.std(0, keepdims=True), 1e-4)).astype(np.float32)

    # Independent biological tissue-niche labels from within-section z-scored multimodal profiles (zero batch mean bias!)
    X_within = np.vstack([
        np.hstack([
            (xp - xp.mean(0, keepdims=True)) / np.maximum(xp.std(0, keepdims=True), 1e-4),
            (xr - xr.mean(0, keepdims=True)) / np.maximum(xr.std(0, keepdims=True), 1e-4),
        ])
        for xp, xr in zip(Xp_list, Xr_list)
    ])
    Uw, Sw, _ = np.linalg.svd(X_within, full_matrices=False)
    bio_labels = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(Uw[:, :16] * Sw[:16])

    B_oh = np.eye(len(secs), dtype=np.float32)[batch_all]
    return xy_all, Xp_std, Xr_std, B_oh, bio_labels, batch_all, np.hstack([Xp_std, Xr_std])


def build_cohort_b_gse293065_replicates():
    """Cohort B: Same-Tissue Paired-Donor Osteosarcoma Visium FFPE Replicates (7 donors x 2 serial sections = 14 sections)."""
    manifest = json.loads((PROJ_ROOT / "data" / "gse293065_compact" / "manifest.json").read_text())
    by_donor: dict[str, list[dict]] = {}
    for s in manifest["sections"]:
        by_donor.setdefault(s["donor_group"], []).append(s)
    paired_donors = sorted([d for d, lst in by_donor.items() if len(lst) == 2])
    assert len(paired_donors) == 7

    rng = np.random.default_rng(42)
    X_list, xy_list, sec_batch_list, rep_batch_list, donor_list = [], [], [], [], []
    common_obs = None
    loaded = []
    for d_idx, donor in enumerate(paired_donors):
        for r_idx, s in enumerate(sorted(by_donor[donor], key=lambda x: x["sample_accession"])):
            npz = np.load(s["npz"], allow_pickle=False)
            obs = npz["observed_mask"].astype(bool)
            common_obs = obs if common_obs is None else (common_obs & obs)
            loaded.append((d_idx, r_idx, npz))

    g_idx = np.flatnonzero(common_obs)
    for sec_id, (d_idx, r_idx, npz) in enumerate(loaded):
        coords = npz["coords"].astype(np.float64)
        libs = np.maximum(npz["libraries"].astype(np.float64), 1.0)
        counts = npz["counts_512"][:, g_idx].astype(np.float64)
        n = len(coords)
        sel = np.sort(rng.choice(n, min(150, n), replace=False))
        X_expr = np.log1p(counts[sel] * (1e4 / libs[sel, None]))
        c_sub = coords[sel]
        c_norm = (c_sub - c_sub.min(0, keepdims=True)) / np.maximum(np.ptp(c_sub, axis=0, keepdims=True), 1e-6)
        X_list.append(X_expr)
        xy_list.append(c_norm)
        sec_batch_list.append(np.full(len(sel), sec_id, dtype=np.int64))
        rep_batch_list.append(np.full(len(sel), r_idx, dtype=np.int64))
        donor_list.append(np.full(len(sel), d_idx, dtype=np.int64))

    X_all = np.vstack(X_list)
    xy_all = np.vstack(xy_list).astype(np.float32)
    sec_batch = np.concatenate(sec_batch_list)

    # Top 128 highest-variance genes across the 14 osteosarcoma sections
    top128 = np.argsort(-X_all.var(axis=0))[:128]
    Xr_raw = X_all[:, top128]
    Xr_std = ((Xr_raw - Xr_raw.mean(0, keepdims=True)) / np.maximum(Xr_raw.std(0, keepdims=True), 1e-4)).astype(np.float32)

    # Split genes into complementary input view (24 PCs of remaining 373 genes) & target view (top 128)
    other_g = np.setdiff1d(np.arange(X_all.shape[1]), top128)
    Xo_raw = X_all[:, other_g]
    Xo_std = ((Xo_raw - Xo_raw.mean(0, keepdims=True)) / np.maximum(Xo_raw.std(0, keepdims=True), 1e-4)).astype(np.float32)
    _, _, Vo = np.linalg.svd(Xo_std, full_matrices=False)
    Mp = (Xo_std @ Vo[:24].T).astype(np.float32)

    # Independent biological tumor-microenvironment labels (within-section standardized PCA + KMeans k=6)
    X_within = np.vstack([
        (x - x.mean(0, keepdims=True)) / np.maximum(x.std(0, keepdims=True), 1e-4) for x in X_list
    ])
    Uw, Sw, _ = np.linalg.svd(X_within, full_matrices=False)
    bio_labels = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(Uw[:, :16] * Sw[:16])

    B_oh = np.eye(len(loaded), dtype=np.float32)[sec_batch]
    return xy_all, Mp, Xr_std, B_oh, bio_labels, sec_batch, np.hstack([Mp, Xr_std])


def build_cohort_c_cross_organ_human():
    """Cohort C: 4-Organ Human Spatial-CITE-seq Cross-Organ Confounded Stress Test (C1 VIOLATED)."""
    human_tissues = ("humantonsil", "humanspleen", "humanthymus", "humanskin")
    secs = [Section(CODEX_WORK / "input", t) for t in human_tissues]
    shared_p = sorted(set.intersection(*(set(str(x) for x in s.info["proteins"] if "isotype" not in str(x).lower()) for s in secs)))
    shared_g = sorted(set.intersection(*(set(str(g) for g in s.genes) for s in secs)))

    g_sum = np.zeros(len(shared_g))
    for s in secs:
        g_map = {str(g): i for i, g in enumerate(s.genes)}
        g_idx = [g_map[g] for g in shared_g]
        g_sum += np.asarray(s.rna[:, g_idx].sum(axis=0)).ravel()
    top_g = [shared_g[i] for i in np.argsort(-g_sum)[:128]]
    present_organ_markers = [g for g in ORGAN_MARKERS if g in shared_g]

    rng = np.random.default_rng(42)
    Xp_list, Xr_list, Xm_list, xy_list, b_list = [], [], [], [], []
    for bid, s in enumerate(secs):
        n = len(s.xy)
        sel = np.sort(rng.choice(n, min(350, n), replace=False))
        p_names = [str(x) for x in s.info["proteins"] if "isotype" not in str(x).lower()]
        p_map = {name: i for i, name in enumerate(p_names)}
        Xp = s.X[sel][:, [p_map[p] for p in shared_p]]
        Xp = np.log1p(Xp * (1e4 / np.maximum(Xp.sum(axis=1, keepdims=True), 1.0)))

        g_map = {str(g): i for i, g in enumerate(s.genes)}
        lib = np.maximum(np.asarray(s.rna[sel].sum(axis=1)).ravel(), 1.0)
        Xr = s.rna[sel][:, [g_map[g] for g in top_g]].toarray().astype(np.float64)
        Xr = np.log1p(Xr * (1e4 / lib[:, None]))
        Xm = s.rna[sel][:, [g_map[g] for g in present_organ_markers]].toarray().astype(np.float64)
        Xm = np.log1p(Xm * (1e4 / lib[:, None]))

        Xp_list.append(Xp); Xr_list.append(Xr); Xm_list.append(Xm)
        xy_list.append(s.coord[sel])
        b_list.append(np.full(len(sel), bid, dtype=np.int64))

    Xp_all = np.vstack(Xp_list)
    Xr_all = np.vstack(Xr_list)
    Xm_all = np.vstack(Xm_list)
    xy_all = np.vstack(xy_list).astype(np.float32)
    batch_all = np.concatenate(b_list)

    Xp_std = ((Xp_all - Xp_all.mean(0, keepdims=True)) / np.maximum(Xp_all.std(0, keepdims=True), 1e-4)).astype(np.float32)
    Xr_std = ((Xr_all - Xr_all.mean(0, keepdims=True)) / np.maximum(Xr_all.std(0, keepdims=True), 1e-4)).astype(np.float32)
    Xm_std = ((Xm_all - Xm_all.mean(0, keepdims=True)) / np.maximum(Xm_all.std(0, keepdims=True), 1e-4)).astype(np.float64)

    # Shared cell-state labels (within-organ z-scored protein PCA + KMeans k=6, matching Phase 4)
    Xp_within = np.vstack([
        (x - x.mean(0, keepdims=True)) / np.maximum(x.std(0, keepdims=True), 1e-4) for x in Xp_list
    ])
    U, S, _ = np.linalg.svd(Xp_within, full_matrices=False)
    bio_labels = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(U[:, :16] * S[:16])

    _, _, Vp = np.linalg.svd(Xp_std, full_matrices=False)
    Mp = (Xp_std @ Vp[:24].T).astype(np.float32)
    B_oh = np.eye(len(secs), dtype=np.float32)[batch_all]

    extra_fn = lambda Z: organ_preservation_metrics(Z, batch_all, Xm_std, k=25)
    return xy_all, Mp, Xr_std, B_oh, bio_labels, batch_all, np.hstack([Xp_std, Xr_std]), extra_fn, present_organ_markers


def main() -> None:
    print("=== M1 TASK 5: DECOMPOSED scIB (SAME-TISSUE REPLICATES + CROSS-ORGAN OVER-CORRECTION GUARDRAIL) ===", flush=True)

    # Cohort A: Same-Tissue DBiT-seq E10 Mouse Embryo Replicates
    xy_a, mp_a, xr_a, b_a, bio_a, bl_a, c1_a = build_cohort_a_dbit_replicates()
    df_a = run_cohort_benchmark(
        "SameTissue_DBiT_E10Embryo_4Rep", "C1_SATISFIED_SAME_TISSUE",
        xy_a, mp_a, xr_a, b_a, bio_a, bl_a, c1_input_features=c1_a,
    )
    df_a.to_csv(OUT_DIR / "scib_same_tissue_dbit_replicates.csv", index=False)

    # Cohort B: Same-Tissue Paired-Donor GSE293065 Osteosarcoma Replicates
    xy_b, mp_b, xr_b, b_b, bio_b, bl_b, c1_b = build_cohort_b_gse293065_replicates()
    df_b = run_cohort_benchmark(
        "SameTissue_GSE293065_Osteo_14Rep", "C1_SATISFIED_SAME_TISSUE",
        xy_b, mp_b, xr_b, b_b, bio_b, bl_b, c1_input_features=c1_b,
    )
    df_b.to_csv(OUT_DIR / "scib_same_tissue_gse293065_replicates.csv", index=False)

    # Cohort C: 4-Organ Human Cross-Organ Confounded Stress Test + Guardrail
    xy_c, mp_c, xr_c, b_c, bio_c, bl_c, c1_c, extra_c, organ_markers = build_cohort_c_cross_organ_human()
    df_c = run_cohort_benchmark(
        "CrossOrgan_HumanCITE_4Organs", "C1_VIOLATED_CROSS_ORGAN",
        xy_c, mp_c, xr_c, b_c, bio_c, bl_c, c1_input_features=c1_c, extra_eval_fn=extra_c,
    )
    df_c.to_csv(OUT_DIR / "scib_cross_organ_guardrail.csv", index=False)

    # Compile structured summary JSON with paired statistical tests
    summary = {
        "organ_markers_evaluated": organ_markers,
        "guardrail_criteria": {
            "bio_retention_min": 0.90,
            "cross_organ_marker_r2_retention_min": 0.85,
        },
        "cohorts": {},
    }
    for cname, cdf in (
        ("SameTissue_DBiT_E10Embryo_4Rep", df_a),
        ("SameTissue_GSE293065_Osteo_14Rep", df_b),
        ("CrossOrgan_HumanCITE_4Organs", df_c),
    ):
        agg = cdf.groupby("model")[
            [c for c in ("bio_score", "batch_score", "scib_total", "asw_bio", "ari", "nmi", "clisi", "asw_batch", "ilisi", "pcr_batch", "bio_retention", "guardrail_pass", "organ_knn_purity", "organ_asw", "organ_marker_r2", "organ_marker_r2_retention") if c in cdf.columns]
        ].mean()
        # Paired seed-level tests: CondHSIC_C1 vs Original_SMFVI and GlobalHSIC_0.35
        piv_bio = cdf.pivot(index="seed", columns="model", values="bio_score")
        piv_bat = cdf.pivot(index="seed", columns="model", values="batch_score")
        piv_tot = cdf.pivot(index="seed", columns="model", values="scib_total")
        paired = {}
        for cand in ("SMFVI_GF_C1_Guardrailed", "SMFVI_GF_GlobalHSIC_0.04", "SMFVI_GF_GlobalHSIC_0.35"):
            for ref in ("Original_SMFVI", "Unintegrated_PCA", "MEFISTO_SpatialGP"):
                if cand in piv_bio.columns and ref in piv_bio.columns:
                    paired[f"{cand}_minus_{ref}__bio"] = paired_t_ci((piv_bio[cand] - piv_bio[ref]).values)
                    paired[f"{cand}_minus_{ref}__batch"] = paired_t_ci((piv_bat[cand] - piv_bat[ref]).values)
                    paired[f"{cand}_minus_{ref}__total"] = paired_t_ci((piv_tot[cand] - piv_tot[ref]).values)
        summary["cohorts"][cname] = {
            "mean_c1_overlap_est": float(cdf["mean_c1_overlap_est"].iloc[0]),
            "model_means": agg.to_dict(orient="index"),
            "paired_tests": paired,
        }

    (OUT_DIR / "scib_decomposed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE! Saved Decomposed scIB & Cross-Organ Guardrail Audit to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
