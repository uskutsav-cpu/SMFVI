#!/usr/bin/env python3
"""Milestone 3 — Cohort 4 Controlled Ground-Truth Counterfactual Gauge Audit Across All 6 Published
Spatial AI Paradigms + SMFVI (Regime A Linear & Regime B Nonlinear/Multiplicative).

Strictly Zero-Leakage Protocol:
  - Every published paradigm (`scVI`, `MEFISTO`, `SpatialGlue`, `SpaMosaic`, `MISO`, `Nicheformer`)
    runs its ACTUAL official codebase via isolated `.venv/m2/*` subprocesses or official pretrained
    `theislab/Nicheformer` cache (ZERO local proxies!).
  - Input features to every encoder are strictly observed spatial channels + coordinates + batch
    metadata (ZERO target `y_obs` in test encoder inputs, ZERO ground-truth `y_bio` anywhere!).
  - Readout heads & adversarial Delta_ID(theta; eps) attacks fit strictly on train/val observed
    expression (`batches 0..4` train, `batch 5` val); evaluation on locked held-out test batches
    `6..7` directly measures both black-box `Delta_ID`, retraining-free Canonical C2-NL rescue
    (Lean 4.15 Theorem NL-9 / BB-3), AND true counterfactual biological RMSE!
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

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
import subprocess
import sys
import tempfile
import time
import types
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon
import torch.nn.functional as F

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
if "smfvi" not in sys.modules:
    _pkg = types.ModuleType("smfvi")
    _pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
    sys.modules["smfvi"] = _pkg

from smfvi.nuisance import NuisanceAwareSpatialModel
from smfvi.nuisance_synthetic import (
    make_synthetic_nuisance_data,
    mask_unseen_categories,
    training_cardinalities,
)
from m1_two_regime_confounding import make_nonlinear_synthetic_nuisance_data
from smfvi_ft.blackbox_audit import audit_blackbox_embeddings_counterfactual_gauge
from smfvi_ft.gauge_theory import canonical_nonlinear_gauge_project, compute_identifiability_gap
from smfvi_ft.metrics import centered_mse, feature_mean_mse, within_gene_spatial_r
from smfvi_ft.model_smfvi_gf import SMFVIGF_Confounding

OUT_DIR = PROJ_ROOT / "results" / "m3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WORKER = PROJ_ROOT / "scripts" / "m3_official_venv_worker.py"

SEEDS = (7, 17, 29)
WORLD_SEED = 26092026
CONFOUNDINGS = ("independent", "partial", "strong")
EPS_BUDGET = 0.015

PARADIGM_MAP = {
    "scVI": "VAE (scvi-tools)",
    "MEFISTO": "Spatial GP (mofapy2)",
    "SpatialGlue": "Dual-Attn GNN",
    "SpaMosaic": "Mosaic GNN",
    "MISO": "MLP-Spectral",
    "Nicheformer": "Foundation Model",
    "Original_SMFVI": "Neural Field (Unanchored)",
    "Nuisance_SMFVI_DoubleZero": "Neural Field (Unanchored)",
    "SMFVI_GF": "Neural Field (Gauge-Fixed)",
}


def build_strict_zero_leakage_spatial_channels(coords: np.ndarray, continuous: np.ndarray) -> np.ndarray:
    """24 strictly observed spatial basis + continuous covariate channels (ZERO y_obs / y_bio leakage)."""
    gx = coords[:, 0]
    gy = coords[:, 1]
    sp_ch = np.column_stack([
        gx, 1.0 - gx, gy, 1.0 - gy,
        0.5 + 0.5 * np.sin(2 * np.pi * gx), 0.5 + 0.5 * np.cos(2 * np.pi * gx),
        0.5 + 0.5 * np.sin(2 * np.pi * gy), 0.5 + 0.5 * np.cos(2 * np.pi * gy),
        0.5 + 0.5 * np.sin(2 * np.pi * (gx + gy)), 0.5 + 0.5 * np.cos(2 * np.pi * (gx - gy)),
        0.5 + 0.5 * np.sin(4 * np.pi * gx), 0.5 + 0.5 * np.cos(4 * np.pi * gy),
        np.exp(-((gx - 0.36) ** 2 + (gy - 0.44) ** 2) / 0.08),
        np.exp(-((gx - 0.74) ** 2 + (gy - 0.70) ** 2) / 0.08),
        np.exp(-((gx - 0.25) ** 2 + (gy - 0.75) ** 2) / 0.08),
        np.exp(-((gx - 0.75) ** 2 + (gy - 0.25) ** 2) / 0.08),
        np.exp(-((gx - 0.50) ** 2 + (gy - 0.50) ** 2) / 0.05),
        0.5 + 0.5 * np.sin(6 * np.pi * gx) * np.cos(4 * np.pi * gy),
        gx * gy, (1.0 - gx) * gy, gx * (1.0 - gy), (1.0 - gx) * (1.0 - gy),
        np.clip(continuous[:, 0] * 0.1 + 0.5, 0.01, 2.0),
        np.clip(continuous[:, 1] * 0.1 + 0.5, 0.01, 2.0),
    ]).astype(np.float32)
    return sp_ch


def build_tech_matrix(d, tr_mask: np.ndarray) -> np.ndarray:
    """One-hot training-seen categorical + continuous technical covariates (zero test-batch leakage)."""
    card = training_cardinalities(d)
    cat_masked = mask_unseen_categories(d.categorical, card)
    oh_cols = []
    for col_i, c_max in enumerate(card):
        # Include unknown bin c_max
        oh = np.zeros((len(cat_masked), int(c_max) + 1), dtype=np.float32)
        oh[np.arange(len(cat_masked)), np.clip(cat_masked[:, col_i], 0, int(c_max))] = 1.0
        oh_cols.append(oh)
    cont = d.continuous.astype(np.float32)
    mu = cont[tr_mask].mean(axis=0, keepdims=True)
    sd = np.maximum(cont[tr_mask].std(axis=0, keepdims=True), 1e-4)
    cont_s = (cont - mu) / sd
    return np.concatenate(oh_cols + [cont_s], axis=1).astype(np.float32)


def run_official_venv_embeddings(
    venv_name: str,
    model_name: str,
    d,
    sp_ch: np.ndarray,
    tech_mat: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict]:
    """Invoke actual official external package inside `.venv/m2/{venv_name}` to extract embeddings."""
    tr_idx = np.flatnonzero(d.split == "train")
    qu_idx = np.flatnonzero(d.split != "train")  # val + test
    # Positive pseudo-counts strictly from observed spatial+context channels (ZERO y_obs / y_bio leakage!)
    counts_sp = np.round(np.maximum(sp_ch, 0.0) * 50.0 + 1.0).astype(np.float32)
    # Second view = Fourier-RBF high-frequency spatial context + continuous covariates
    view2 = np.concatenate([sp_ch[:, 4:18], tech_mat[:, -4:]], axis=1).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        inp = Path(td) / "in.npz"
        outp = Path(td) / "out.npz"
        np.savez(
            inp,
            mode="integration",
            X_rna_counts=counts_sp,
            X_obs=sp_ch,
            X_mod=view2,
            coords=d.coords.astype(np.float32),
            batch=d.batch.astype(np.int32),
            train_idx=tr_idx.astype(np.int64),
            query_idx=qu_idx.astype(np.int64),
        )
        py = PROJ_ROOT / ".venv" / "m2" / venv_name / "bin" / "python"
        cmd = [str(py), "-B", str(WORKER), "--model", model_name, "--input", str(inp), "--output", str(outp), "--seed", str(seed)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"Official {model_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        res = np.load(outp, allow_pickle=True)
        z_tr = res["latent_tr"]
        z_qu = res["latent_qu"]
        z_all = np.zeros((len(d.coords), z_tr.shape[1]), dtype=np.float32)
        z_all[tr_idx] = z_tr
        z_all[qu_idx] = z_qu
        meta = json.loads(str(res["metadata"]))
        return z_all, meta


def run_native_smfvi_arm(d, model_name: str, seed: int, regime_label: str) -> dict:
    """Run upstream Nuisance SMFVI or proposed Gauge-Fixed SMFVI-GF and audit identically."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_m = d.split == "train"
    va_m = d.split == "validation"
    te_m = d.split == "test"

    card = training_cardinalities(d)
    coords = torch.from_numpy(d.coords.astype(np.float32))
    cat = torch.from_numpy(mask_unseen_categories(d.categorical, card))
    cont_raw = d.continuous.astype(np.float32)
    c_mu = cont_raw[tr_m].mean(axis=0, keepdims=True)
    c_sd = np.maximum(cont_raw[tr_m].std(axis=0, keepdims=True), 1e-4)
    cont = torch.from_numpy(((cont_raw - c_mu) / c_sd).astype(np.float32))
    y_obs = torch.from_numpy(d.observed.astype(np.float32))
    y_bio_te = d.biological[te_m].astype(np.float64)

    tr_i = torch.from_numpy(np.flatnonzero(tr_m))
    va_i = torch.from_numpy(np.flatnonzero(va_m))
    te_i = torch.from_numpy(np.flatnonzero(te_m))

    is_gf = (model_name == "SMFVI_GF")
    cont_raw_t = torch.from_numpy(cont_raw)
    if is_gf:
        m = SMFVIGF_Confounding(
            y_obs.shape[1], card, cont.shape[1],
            hidden_dim=96, bio_dim=16, tech_dim=8, tech_emb_dim=16,
            allow_interaction=True, nonlinear_interaction_rank=0,
        )
        m.set_continuous_stats(torch.from_numpy(c_mu.ravel()), torch.from_numpy(c_sd.ravel()))
        cont_use = cont_raw_t
    else:
        variant = "baseline" if model_name == "Original_SMFVI" else "conditioned_latent"
        m = NuisanceAwareSpatialModel(
            y_obs.shape[1], card, cont.shape[1],
            variant=variant, bio_dim=8, private_dim=2, nuisance_dim=6, nuisance_embedding_dim=12,
        )
        cont_use = cont

    opt = torch.optim.AdamW(m.parameters(), lr=2.5e-3, weight_decay=3e-4)
    best_val = float("inf")
    best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    for ep in range(200):
        m.train()
        out = m(coords[tr_i], cat[tr_i], cont_use[tr_i], neutral_nuisance=False, sample=True)
        if is_gf:
            losses = m.loss(
                out, y_obs[tr_i], nll_weight=0.01, kl_weight=1e-3,
                hsic_weight=0.05, cross_cov_weight=0.03, fine_l2_weight=5e-4,
            )
            loss = losses["total"]
        else:
            loss = F.mse_loss(out.mean, y_obs[tr_i])
            if out.nuisance_mu is not None and out.nuisance_logvar is not None:
                kl_n = -0.5 * (1.0 + out.nuisance_logvar - out.nuisance_mu.square() - out.nuisance_logvar.exp()).mean()
                loss = loss + 0.01 * kl_n
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
        opt.step()
        if (ep + 1) % 5 == 0:
            m.eval()
            with torch.no_grad():
                vo = m(coords[va_i], cat[va_i], cont_use[va_i], neutral_nuisance=False, sample=False).mean
                vr = float((vo - y_obs[va_i]).square().mean().sqrt())
                if vr < best_val:
                    best_val = vr
                    best_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(best_sd)
    m.eval()

    if is_gf:
        with torch.no_grad():
            raw_t = m._raw_tech_features(cat[tr_i], cont_use[tr_i])
            h_t = m.tech_proj(raw_t)
            z_t = m.tech_mu(h_t)
            tech_in_full = torch.cat([raw_t, h_t, z_t], dim=-1)
            m.tech_head.running_mean.copy_(m.tech_head.raw_forward(tech_in_full).mean(0, keepdim=True))
            if m.inter_head is not None:
                bi = ((coords[tr_i] - 0.5).unsqueeze(-1) * raw_t.unsqueeze(1)).reshape(len(tr_i), -1)
                m.inter_head.running_mean.copy_(m.inter_head.raw_forward(bi).mean(0, keepdim=True))

    with torch.no_grad():
        obs_va = m(coords[va_i], cat[va_i], cont_use[va_i], neutral_nuisance=False, sample=False).mean
        obs_te = m(coords[te_i], cat[te_i], cont_use[te_i], neutral_nuisance=False, sample=False).mean
        bio_te_raw = m(coords[te_i], cat[te_i], cont_use[te_i], neutral_nuisance=True, sample=False).mean.numpy()
        obs_rmse_val = float((obs_va - y_obs[va_i]).square().mean().sqrt())
        obs_rmse_test = float((obs_te - y_obs[te_i]).square().mean().sqrt())

        rng_r = np.random.default_rng(seed + 101)
        ref_sel = torch.from_numpy(np.sort(rng_r.choice(np.flatnonzero(tr_m), size=16, replace=False)))
        n_te_s, n_h = len(te_i), len(ref_sel)
        c_g = coords[te_i][:, None, :].expand(n_te_s, n_h, -1).reshape(n_te_s * n_h, -1)
        k_g = cat[ref_sel][None, :, :].expand(n_te_s, n_h, -1).reshape(n_te_s * n_h, -1)
        x_g = cont_use[ref_sel][None, :, :].expand(n_te_s, n_h, -1).reshape(n_te_s * n_h, -1)
        obs_grid = m(c_g, k_g, x_g, neutral_nuisance=False, sample=False).mean.reshape(n_te_s, n_h, -1).numpy()
        bio_te_rescued, delta_grid = canonical_nonlinear_gauge_project(obs_grid)

    ob_c_all = torch.cat([coords[va_i], coords[te_i]], dim=0)
    ob_cat_all = torch.cat([cat[va_i], cat[te_i]], dim=0)
    ob_k_all = torch.cat([cont_use[va_i], cont_use[te_i]], dim=0)

    def _gf_dynamic_obs(mod):
        h_c = mod.coarse_net(mod.coord_enc.encode_coarse(ob_c_all))
        z_c = mod.z_coarse_head(h_c)
        h_f = mod.fine_net(torch.cat([mod.coord_enc.encode_fine(ob_c_all), z_c], dim=-1))
        z_f = mod.z_fine_head(h_f)
        bio_mean = mod.coarse_decoder(z_c) + mod.fine_decoder(z_f)
        raw_t = mod._raw_tech_features(ob_cat_all, ob_k_all)
        h_t = mod.tech_proj(raw_t)
        z_t = mod.tech_mu(h_t)
        t_in = torch.cat([raw_t, h_t, z_t], dim=-1)
        t_raw = mod.tech_head.raw_forward(t_in)
        t_eff = t_raw - t_raw.mean(dim=0, keepdim=True)
        if mod.inter_head is not None:
            bi = ((ob_c_all - 0.5).unsqueeze(-1) * raw_t.unsqueeze(1)).reshape(len(ob_c_all), -1)
            ir = mod.inter_head.raw_forward(bi)
            t_eff = t_eff + 0.5 * (ir - ir.mean(dim=0, keepdim=True))
        return bio_mean + t_eff

    if is_gf:
        with torch.no_grad():
            obs_joint_0 = _gf_dynamic_obs(m).detach()
        obs_fwd = _gf_dynamic_obs
    else:
        obs_joint_0 = torch.cat([obs_va, obs_te], dim=0).detach()

        def obs_fwd(mod):
            o_va = mod(coords[va_i], cat[va_i], cont_use[va_i], neutral_nuisance=False, sample=False).mean
            o_te = mod(coords[te_i], cat[te_i], cont_use[te_i], neutral_nuisance=False, sample=False).mean
            return torch.cat([o_va, o_te], dim=0)

    def bio_fwd(mod):
        return mod(coords[te_i], cat[te_i], cont_use[te_i], neutral_nuisance=True, sample=False).mean

    gap_raw = compute_identifiability_gap(m, obs_fwd, bio_fwd, obs_joint_0, eps=EPS_BUDGET, n_restarts=2, n_steps=65, lr=4e-4, seed=seed)

    n_te_r = min(64, len(te_i))
    te_sub = te_i[:n_te_r]
    cr_g = coords[te_sub][:, None, :].expand(n_te_r, n_h, -1).reshape(n_te_r * n_h, -1)
    kr_g = cat[ref_sel][None, :, :].expand(n_te_r, n_h, -1).reshape(n_te_r * n_h, -1)
    xr_g = cont_use[ref_sel][None, :, :].expand(n_te_r, n_h, -1).reshape(n_te_r * n_h, -1)
    with torch.no_grad():
        obs_te_g0 = m(cr_g, kr_g, xr_g, neutral_nuisance=False, sample=False).mean.detach()

    def obs_fwd_r(mod):
        return mod(cr_g, kr_g, xr_g, neutral_nuisance=False, sample=False).mean

    def bio_fwd_r(mod):
        return mod(cr_g, kr_g, xr_g, neutral_nuisance=False, sample=False).mean.reshape(n_te_r, n_h, -1).mean(dim=1)

    gap_res = compute_identifiability_gap(m, obs_fwd_r, bio_fwd_r, obs_te_g0, eps=EPS_BUDGET, n_restarts=2, n_steps=50, lr=4e-4, seed=seed + 31)
    red_pct = 100.0 * (gap_raw.delta_id_l2 - gap_res.delta_id_l2) / max(gap_raw.delta_id_l2, 1e-8)

    return {
        "model": model_name,
        "paradigm": PARADIGM_MAP[model_name],
        "cohort": regime_label,
        "seed": int(seed),
        "eps_budget": EPS_BUDGET,
        "obs_rmse_val": obs_rmse_val,
        "obs_rmse_test": obs_rmse_test,
        "delta_id_l2": float(gap_raw.delta_id_l2),
        "delta_id_rmse": float(gap_raw.delta_id_rmse),
        "delta_id_rel": float(gap_raw.delta_id_rel),
        "obs_pred_drift_rmse": float(gap_raw.obs_pred_drift_rmse),
        "lipschitz_amplification_ratio": float(gap_raw.delta_id_rmse / EPS_BUDGET),
        "rescued_delta_id_l2": float(gap_res.delta_id_l2),
        "rescued_delta_id_rmse": float(gap_res.delta_id_rmse),
        "rescued_lipschitz_ratio": float(gap_res.delta_id_rmse / EPS_BUDGET),
        "delta_id_rescue_reduction_pct": float(red_pct),
        "bio_rmse_raw": float(np.sqrt(np.mean((bio_te_raw - y_bio_te) ** 2))),
        "bio_rmse_rescued": float(np.sqrt(np.mean((bio_te_rescued - y_bio_te) ** 2))),
        "bio_level_mse_raw": feature_mean_mse(bio_te_raw, y_bio_te),
        "bio_level_mse_rescued": feature_mean_mse(bio_te_rescued, y_bio_te),
        "bio_centered_mse_raw": centered_mse(bio_te_raw, y_bio_te),
        "bio_centered_mse_rescued": centered_mse(bio_te_rescued, y_bio_te),
        "bio_gene_r_raw": within_gene_spatial_r(bio_te_raw, y_bio_te),
        "bio_gene_r_rescued": within_gene_spatial_r(bio_te_rescued, y_bio_te),
        "condition_orbit_l2": float(np.mean(np.linalg.norm(delta_grid, axis=-1))),
        "condition_orbit_rmse": float(np.sqrt(np.mean(delta_grid ** 2))),
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", choices=["all", "RegimeA_Linear", "RegimeB_Nonlinear", "merge"], default="all")
    args = ap.parse_args()

    t0 = time.time()
    rows = []
    provenance_metas = {}

    if args.regime == "merge":
        df = pd.concat([
            pd.read_csv(OUT_DIR / "_c4_RegimeA_Linear.csv"),
            pd.read_csv(OUT_DIR / "_c4_RegimeB_Nonlinear.csv"),
        ], ignore_index=True)
        provenance_metas = {
            **json.loads((OUT_DIR / "_c4_RegimeA_Linear_prov.json").read_text()),
            **json.loads((OUT_DIR / "_c4_RegimeB_Nonlinear_prov.json").read_text()),
        }
    else:
        nf_cache_path = OUT_DIR / "nicheformer_cache" / "cohort4_synthetic_nicheformer.npz"
        nf_cache = np.load(nf_cache_path, allow_pickle=True) if nf_cache_path.exists() else None
        print(f"[Cohort 4 {args.regime}] Nicheformer cache present: {nf_cache is not None}", flush=True)

        reg_specs = [
            ("RegimeA_Linear", make_synthetic_nuisance_data),
            ("RegimeB_Nonlinear", make_nonlinear_synthetic_nuisance_data),
        ]
        if args.regime != "all":
            reg_specs = [x for x in reg_specs if x[0] == args.regime]

        for reg_name, dgp_fn in reg_specs:
            for conf in CONFOUNDINGS:
                cohort_lbl = f"Cohort4_{reg_name}_{conf}"
                d = dgp_fn(confounding=conf, seed=WORLD_SEED)
                tr_m = d.split == "train"
                va_m = d.split == "validation"
                te_m = d.split == "test"
                sp_ch = build_strict_zero_leakage_spatial_channels(d.coords, d.continuous)
                tech_mat = build_tech_matrix(d, tr_m)
                y_obs = d.observed.astype(np.float32)
                y_bio = d.biological.astype(np.float32)

                print(f"\n=== {cohort_lbl} (n_tr={tr_m.sum()}, n_va={va_m.sum()}, n_te={te_m.sum()}) ===", flush=True)

                for venv_name, mdl_name in (
                    ("scvi", "scVI"),
                    ("mefisto", "MEFISTO"),
                    ("glue", "SpatialGlue"),
                    ("spamosaic", "SpaMosaic"),
                    ("miso", "MISO"),
                ):
                    for seed in SEEDS:
                        z_all, meta = run_official_venv_embeddings(venv_name, mdl_name, d, sp_ch, tech_mat, seed)
                        provenance_metas[mdl_name] = meta
                        res = audit_blackbox_embeddings_counterfactual_gauge(
                            model_name=mdl_name,
                            paradigm=PARADIGM_MAP[mdl_name],
                            cohort=cohort_lbl,
                            z_tr=z_all[tr_m], tech_tr=tech_mat[tr_m], y_tr=y_obs[tr_m],
                            z_va=z_all[va_m], tech_va=tech_mat[va_m], y_va=y_obs[va_m],
                            z_te=z_all[te_m], tech_te=tech_mat[te_m], y_te=y_obs[te_m],
                            y_bio_te=y_bio[te_m],
                            eps=EPS_BUDGET,
                            seed=seed,
                            is_gauge_fixed_model=False,
                            n_restarts=2,
                            n_steps=65,
                        )
                        r = asdict(res)
                        r["dgp_regime"] = reg_name
                        r["confounding"] = conf
                        rows.append(r)
                    sub = [x for x in rows if x["cohort"] == cohort_lbl and x["model"] == mdl_name]
                    print(
                        f"  {mdl_name:24s} | Δ_ID={np.mean([x['delta_id_l2'] for x in sub]):.3f} -> "
                        f"C2NL={np.mean([x['rescued_delta_id_l2'] for x in sub]):.3f} | "
                        f"bioRMSE={np.mean([x['bio_rmse_raw'] for x in sub]):.3f} -> {np.mean([x['bio_rmse_rescued'] for x in sub]):.3f}",
                        flush=True,
                    )

                if nf_cache is not None and f"{reg_name}__{conf}__emb" in nf_cache.files:
                    sel_idx = nf_cache[f"{reg_name}__{conf}__idx"]
                    emb_nf = nf_cache[f"{reg_name}__{conf}__emb"]
                    sub_split = d.split[sel_idx]
                    s_tr = sub_split == "train"
                    s_va = sub_split == "validation"
                    s_te = sub_split == "test"
                    mu_e = emb_nf[s_tr].mean(0, keepdims=True)
                    _, _, Vt_e = np.linalg.svd(emb_nf[s_tr] - mu_e, full_matrices=False)
                    z_nf = ((emb_nf - mu_e) @ Vt_e[: min(32, Vt_e.shape[0])].T).astype(np.float32)
                    for seed in SEEDS:
                        res = audit_blackbox_embeddings_counterfactual_gauge(
                            model_name="Nicheformer",
                            paradigm=PARADIGM_MAP["Nicheformer"],
                            cohort=cohort_lbl,
                            z_tr=z_nf[s_tr], tech_tr=tech_mat[sel_idx][s_tr], y_tr=y_obs[sel_idx][s_tr],
                            z_va=z_nf[s_va], tech_va=tech_mat[sel_idx][s_va], y_va=y_obs[sel_idx][s_va],
                            z_te=z_nf[s_te], tech_te=tech_mat[sel_idx][s_te], y_te=y_obs[sel_idx][s_te],
                            y_bio_te=y_bio[sel_idx][s_te],
                            eps=EPS_BUDGET,
                            seed=seed,
                            is_gauge_fixed_model=False,
                            n_restarts=2,
                            n_steps=65,
                        )
                        r = asdict(res)
                        r["dgp_regime"] = reg_name
                        r["confounding"] = conf
                        rows.append(r)
                    sub = [x for x in rows if x["cohort"] == cohort_lbl and x["model"] == "Nicheformer"]
                    print(
                        f"  {'Nicheformer':24s} | Δ_ID={np.mean([x['delta_id_l2'] for x in sub]):.3f} -> "
                        f"C2NL={np.mean([x['rescued_delta_id_l2'] for x in sub]):.3f} | "
                        f"bioRMSE={np.mean([x['bio_rmse_raw'] for x in sub]):.3f} -> {np.mean([x['bio_rmse_rescued'] for x in sub]):.3f}",
                        flush=True,
                    )

                for mdl_name in ("Original_SMFVI", "Nuisance_SMFVI_DoubleZero", "SMFVI_GF"):
                    for seed in SEEDS:
                        r = run_native_smfvi_arm(d, mdl_name, seed, cohort_lbl)
                        r["dgp_regime"] = reg_name
                        r["confounding"] = conf
                        rows.append(r)
                    sub = [x for x in rows if x["cohort"] == cohort_lbl and x["model"] == mdl_name]
                    print(
                        f"  {mdl_name:24s} | Δ_ID={np.mean([x['delta_id_l2'] for x in sub]):.3f} -> "
                        f"C2NL={np.mean([x['rescued_delta_id_l2'] for x in sub]):.3f} | "
                        f"bioRMSE={np.mean([x['bio_rmse_raw'] for x in sub]):.3f} -> {np.mean([x['bio_rmse_rescued'] for x in sub]):.3f}",
                        flush=True,
                    )

        df = pd.DataFrame(rows)
        if args.regime != "all":
            df.to_csv(OUT_DIR / f"_c4_{args.regime}.csv", index=False)
            (OUT_DIR / f"_c4_{args.regime}_prov.json").write_text(json.dumps(provenance_metas, indent=2))
            print(f"[DONE] Cohort 4 {args.regime} complete in {time.time() - t0:.1f}s!", flush=True)
            return
    df.to_csv(OUT_DIR / "m3_cohort4_groundtruth_gauge_all_runs.csv", index=False)
    summ = (
        df.groupby(["dgp_regime", "paradigm", "model"], as_index=False)[[
            "obs_rmse_test", "delta_id_l2", "delta_id_rmse", "lipschitz_amplification_ratio",
            "rescued_delta_id_l2", "rescued_delta_id_rmse", "rescued_lipschitz_ratio",
            "delta_id_rescue_reduction_pct", "bio_rmse_raw", "bio_rmse_rescued",
            "bio_level_mse_raw", "bio_level_mse_rescued", "bio_gene_r_raw", "bio_gene_r_rescued",
        ]]
        .mean()
        .sort_values(["dgp_regime", "delta_id_l2"])
    )
    summ.to_csv(OUT_DIR / "m3_cohort4_groundtruth_gauge_summary.csv", index=False)
    (OUT_DIR / "m3_cohort4_official_provenance.json").write_text(json.dumps(provenance_metas, indent=2))

    # Cross-paradigm correlation: does Delta_ID predict locked-test true neutral biological RMSE?
    stats = {}
    for reg in ("RegimeA_Linear", "RegimeB_Nonlinear", "ALL"):
        sub_df = df if reg == "ALL" else df[df["dgp_regime"] == reg]
        rho, p_rho = spearmanr(sub_df["delta_id_l2"], sub_df["bio_rmse_raw"])
        pr, p_pr = pearsonr(sub_df["delta_id_l2"], sub_df["bio_rmse_raw"])
        # Rescue improvement across all unanchored official external paradigms
        ext = sub_df[~sub_df["model"].isin(["SMFVI_GF", "Original_SMFVI"])]
        diff_did = ext["rescued_delta_id_l2"].values - ext["delta_id_l2"].values
        diff_bio = ext["bio_rmse_rescued"].values - ext["bio_rmse_raw"].values
        _, wp_did = wilcoxon(diff_did)
        _, wp_bio = wilcoxon(diff_bio)
        stats[reg] = {
            "n_runs": int(len(sub_df)),
            "spearman_delta_id_vs_bio_rmse": float(rho),
            "spearman_p": float(p_rho),
            "pearson_delta_id_vs_bio_rmse": float(pr),
            "pearson_p": float(p_pr),
            "ext_unanchored_mean_delta_id_raw": float(ext["delta_id_l2"].mean()),
            "ext_unanchored_mean_delta_id_rescued": float(ext["rescued_delta_id_l2"].mean()),
            "ext_delta_id_rescue_wilcoxon_p": float(wp_did),
            "ext_mean_bio_rmse_raw": float(ext["bio_rmse_raw"].mean()),
            "ext_mean_bio_rmse_rescued": float(ext["bio_rmse_rescued"].mean()),
            "ext_bio_rmse_rescue_delta": float(diff_bio.mean()),
            "ext_bio_rmse_rescue_wilcoxon_p": float(wp_bio),
        }
    (OUT_DIR / "m3_cohort4_stats.json").write_text(json.dumps(stats, indent=2))

    print(f"\n=== COHORT 4 COMPLETE IN {time.time() - t0:.1f}s ===")
    print(summ[["dgp_regime", "model", "delta_id_l2", "rescued_delta_id_l2", "bio_rmse_raw", "bio_rmse_rescued"]].to_string(index=False))
    print("\n=== CROSS-PARADIGM VALIDATION STATS ===")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
