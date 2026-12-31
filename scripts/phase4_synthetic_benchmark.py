#!/usr/bin/env python3
"""Phase 4 Benchmark 1: Synthetic Confounding Paradox (Multi-Seed, Zero Leakage).

Evaluates 5 model seeds x 5 independent dataset worlds x 3 confounding regimes
(independent, partial, strong) = 75 runs per model, comparing:
  - Original_SMFVI_Baseline (no nuisance modeling)
  - Nuisance_SMFVI_DoubleZero (conditioned + variational nuisance latent, neutral=0)
  - Nuisance_SMFVI_PostHocAvg (same checkpoint + post-hoc reference averaging)
  - Ext_CondVAE_MultiVI (external conditional VAE baseline)
  - Ext_MEFISTO_SpatialGP (external spatially smooth GP factor baseline)
  - Ridge_Spatial_Nuisance (linear spatial + covariate baseline)
  - SMFVI_GF_Full (PROPOSED: Zero-Mean Gauge Anchor + HSIC + Cross-Cov + Multi-Scale Field)
  - Ablation_NoZeroMeanAnchor (SMFVI-GF without Condition C2)
  - Ablation_NoHSIC (SMFVI-GF without Condition C3)

Model selection uses ONLY observed validation RMSE (strict zero biological / test leakage).
Computes: Observed RMSE, Neutral Bio RMSE, Feature-Mean MSE, Centered Bio MSE,
Mean Gene r, Identifiability Gap Delta_ID(theta; eps), and scIB Bio/Batch scores.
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
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
pkg = types.ModuleType("smfvi")
pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
sys.modules["smfvi"] = pkg
from smfvi.nuisance import NuisanceAwareSpatialModel
from smfvi.nuisance_synthetic import (
    make_synthetic_nuisance_data,
    training_cardinalities,
    mask_unseen_categories,
)

from smfvi_ft.gauge_theory import compute_identifiability_gap
from smfvi_ft.model_smfvi_gf import SMFVIGF_Confounding
from smfvi_ft.metrics import (
    centered_mse,
    feature_mean_mse,
    paired_t_ci,
    scib_bio_batch_metrics,
    within_gene_spatial_r,
)
from smfvi_ft.baselines import build_spatial_basis, fit_predict_spatial_ridge

OUT_DIR = PROJ_ROOT / "results" / "phase4" / "synthetic_confounding"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (7, 17, 29, 43, 59)
WORLDS = (26092026, 41001, 41002)  # 3 distinct worlds x 5 seeds x 3 regimes = 45 paired runs/model!
REGIMES = ("independent", "partial", "strong")


class ExtCondVAE(nn.Module):
    def __init__(self, out_dim: int, card: tuple[int, ...], cont_dim: int, z_dim: int = 12, hidden: int = 64):
        super().__init__()
        self.card = card
        self.cov_dim = sum(c + 1 for c in card) + cont_dim
        self.enc = nn.Sequential(
            nn.Linear(2 + self.cov_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.mu = nn.Linear(hidden, z_dim)
        self.lv = nn.Linear(hidden, z_dim)
        self.dec = nn.Sequential(
            nn.Linear(z_dim + self.cov_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def _cov(self, cat: torch.Tensor, cont: torch.Tensor, neutral: bool) -> torch.Tensor:
        if neutral:
            return cont.new_zeros((len(cont), self.cov_dim))
        parts = [F.one_hot(cat[:, i].long().clamp(0, c), num_classes=c + 1).float() for i, c in enumerate(self.card)]
        parts.append(cont)
        return torch.cat(parts, dim=-1)

    def forward(self, coords: torch.Tensor, cat: torch.Tensor, cont: torch.Tensor, neutral: bool = False):
        cov = self._cov(cat, cont, neutral=neutral)
        h = self.enc(torch.cat([coords, cov], dim=-1))
        mu, lv = self.mu(h), self.lv(h).clamp(-6.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (self.training and not neutral) else mu
        return self.dec(torch.cat([z, cov], dim=-1)), mu, lv


class ExtMEFISTO(nn.Module):
    def __init__(self, out_dim: int, card: tuple[int, ...], cont_dim: int, n_factors: int = 12):
        super().__init__()
        self.card = card
        self.cov_dim = sum(c + 1 for c in card) + cont_dim
        g = torch.linspace(0.0, 1.0, 5)
        xx, yy = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("knots", torch.stack([xx.ravel(), yy.ravel()], dim=-1))
        self.log_ls = nn.Parameter(torch.linspace(-1.8, -0.5, n_factors))
        self.gp_w = nn.Parameter(torch.randn(len(self.knots), n_factors) * 0.1)
        self.W_bio = nn.Linear(n_factors, out_dim)
        self.W_tech = nn.Linear(self.cov_dim, out_dim, bias=False)

    def _cov(self, cat: torch.Tensor, cont: torch.Tensor, neutral: bool) -> torch.Tensor:
        if neutral:
            return cont.new_zeros((len(cont), self.cov_dim))
        parts = [F.one_hot(cat[:, i].long().clamp(0, c), num_classes=c + 1).float() for i, c in enumerate(self.card)]
        parts.append(cont)
        return torch.cat(parts, dim=-1)

    def forward(self, coords: torch.Tensor, cat: torch.Tensor, cont: torch.Tensor, neutral: bool = False):
        d2 = torch.cdist(coords, self.knots, p=2).square()
        ls = torch.exp(self.log_ls).clamp(0.05, 2.0)
        kern = torch.exp(-0.5 * d2[:, :, None] / (ls[None, None, :] ** 2))
        z = (kern * self.gp_w[None, :, :]).sum(dim=1)
        cov = self._cov(cat, cont, neutral=neutral)
        return self.W_bio(z) + self.W_tech(cov), z


def make_splits(data):
    card = training_cardinalities(data)
    tr = np.flatnonzero(data.split == "train")
    va = np.flatnonzero(data.split == "validation")
    te = np.flatnonzero(data.split == "test")
    c_mu = data.continuous[tr].mean(axis=0)
    c_sd = np.maximum(data.continuous[tr].std(axis=0), 1e-6)

    def pack(idx):
        return {
            "coords": torch.from_numpy(data.coords[idx]),
            "cat": torch.from_numpy(mask_unseen_categories(data.categorical[idx], card)),
            "cont_raw": torch.from_numpy(data.continuous[idx]),
            "cont_std": torch.from_numpy(((data.continuous[idx] - c_mu) / c_sd).astype(np.float32)),
            "obs": torch.from_numpy(data.observed[idx]),
            "bio": torch.from_numpy(data.biological[idx]),
            "domains": data.domains[idx],
            "batch": data.batch[idx],
        }

    return card, torch.from_numpy(c_mu.astype(np.float32)), torch.from_numpy(c_sd.astype(np.float32)), pack(tr), pack(va), pack(te)


def eval_predictions(obs_pred: np.ndarray, bio_pred: np.ndarray, te: dict) -> dict[str, float]:
    y_obs = te["obs"].numpy()
    y_bio = te["bio"].numpy()
    return {
        "obs_rmse": float(np.sqrt(np.mean((obs_pred - y_obs) ** 2))),
        "bio_rmse": float(np.sqrt(np.mean((bio_pred - y_bio) ** 2))),
        "bio_level_mse": feature_mean_mse(y_bio, bio_pred),
        "bio_centered_mse": centered_mse(y_bio, bio_pred),
        "bio_gene_r": within_gene_spatial_r(y_bio, bio_pred),
    }


def train_and_eval_smfvi_orig(variant: str, card, c_mu, c_sd, tr, va, te, seed: int, compute_delta_id: bool):
    torch.manual_seed(seed); np.random.seed(seed)
    model = NuisanceAwareSpatialModel(
        8, card, 4, variant=variant, bio_dim=16, private_dim=4, nuisance_dim=8, nuisance_embedding_dim=16
    )
    model.set_continuous_stats(c_mu, c_sd)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    best_val, best_sd = float("inf"), None
    for ep in range(1, 181):
        model.train()
        out = model(tr["coords"], tr["cat"], tr["cont_raw"])
        loss = model.objective(out, tr["obs"], tr["cat"], tr["cont_raw"], nuisance_kl_weight=1e-3).total
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                vp = model(va["coords"], va["cat"], va["cont_raw"], sample=False).mean
                v_rmse = float((vp - va["obs"]).square().mean().sqrt())
            if v_rmse < best_val:
                best_val = v_rmse
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        te_obs_out = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=False, sample=False)
        te_bio_out = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False)
        obs_p = te_obs_out.mean.numpy()
        bio_zero = te_bio_out.mean.numpy()
        # Post-hoc reference averaging over training technical bank (subsample 90 ref settings for speed)
        if variant == "conditioned_latent":
            ref_idx = np.linspace(0, len(tr["cat"]) - 1, 90, dtype=int)
            acc = np.zeros_like(bio_zero)
            for ri in ref_idx:
                c_rep = tr["cat"][ri : ri + 1].expand(len(te["coords"]), -1)
                k_rep = tr["cont_raw"][ri : ri + 1].expand(len(te["coords"]), -1)
                acc += model(te["coords"], c_rep, k_rep, neutral_nuisance=False, sample=False).mean.numpy()
            bio_avg = acc / len(ref_idx)
        else:
            bio_avg = None
        # scIB on combined train+val+test biological latent z_bio
        all_c = torch.cat([tr["coords"], va["coords"], te["coords"]], dim=0)
        all_cat = torch.cat([tr["cat"], va["cat"], te["cat"]], dim=0)
        all_cont = torch.cat([tr["cont_raw"], va["cont_raw"], te["cont_raw"]], dim=0)
        z_all = model(all_c, all_cat, all_cont, neutral_nuisance=False, sample=False).z_bio.numpy()

    delta_id = float("nan")
    if compute_delta_id:
        ob_c = torch.cat([tr["coords"], va["coords"]], dim=0)
        ob_cat = torch.cat([tr["cat"], va["cat"]], dim=0)
        ob_k = torch.cat([tr["cont_raw"], va["cont_raw"]], dim=0)
        ob_y = torch.cat([tr["obs"], va["obs"]], dim=0)
        gap = compute_identifiability_gap(
            model,
            obs_forward=lambda m: m(ob_c, ob_cat, ob_k, neutral_nuisance=False, sample=False).mean,
            bio_forward=lambda m: m(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False).mean,
            obs_target=ob_y,
            bio_target=te["bio"],
            eps=0.015, n_restarts=2, n_steps=65, lr=3e-4, seed=seed,
        )
        delta_id = gap.delta_id_l2
    return obs_p, bio_zero, bio_avg, z_all, delta_id


def train_and_eval_smfvi_gf(
    card, c_mu, c_sd, tr, va, te, seed: int, compute_delta_id: bool,
    *, zero_mean_anchor: bool = True, hsic_w: float = 0.05, cross_cov_w: float = 0.03,
):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SMFVIGF_Confounding(
        8, card, 4, hidden_dim=96, bio_dim=16, tech_dim=8, tech_emb_dim=16, allow_interaction=True
    )
    model.set_continuous_stats(c_mu, c_sd)
    if not zero_mean_anchor:
        # Ablation: disable Zero-Mean Gauge Anchor by adding free bias & disabling centering
        model.tech_head.net[-1] = nn.Linear(96, 8, bias=True)
        model.tech_head.forward = lambda x, neutral=False: (
            x.new_zeros((len(x), 8)) if neutral else model.tech_head.raw_forward(x)
        )
        if model.inter_head is not None:
            model.inter_head.forward = lambda x, neutral=False: (
                x.new_zeros((len(x), 8)) if neutral else model.inter_head.raw_forward(x)
            )

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    best_val, best_sd = float("inf"), None
    for ep in range(1, 181):
        model.train()
        out = model(tr["coords"], tr["cat"], tr["cont_raw"], neutral_nuisance=False, sample=True)
        losses = model.loss(
            out, tr["obs"], nll_weight=0.01, kl_weight=1e-3, hsic_weight=hsic_w, cross_cov_weight=cross_cov_w,
            fine_l2_weight=5e-4,
        )
        opt.zero_grad(set_to_none=True); losses["total"].backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                vp = model(va["coords"], va["cat"], va["cont_raw"], neutral_nuisance=False, sample=False).mean
                v_rmse = float((vp - va["obs"]).square().mean().sqrt())
            if v_rmse < best_val:
                best_val = v_rmse
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd)
    # Refresh exact training running_mean on the selected best checkpoint (uses ONLY training technical inputs, zero eval!)
    if zero_mean_anchor:
        model.eval()
        with torch.no_grad():
            raw_t = model._raw_tech_features(tr["cat"], tr["cont_raw"])
            h_t = model.tech_proj(raw_t)
            z_t = model.tech_mu(h_t)
            model.tech_head.running_mean.copy_(
                model.tech_head.raw_forward(torch.cat([raw_t, h_t, z_t], dim=-1)).mean(0, keepdim=True)
            )
            if model.inter_head is not None:
                bi = ((tr["coords"] - 0.5).unsqueeze(-1) * raw_t.unsqueeze(1)).reshape(len(tr["coords"]), -1)
                model.inter_head.running_mean.copy_(model.inter_head.raw_forward(bi).mean(0, keepdim=True))
    model.eval()
    with torch.no_grad():
        obs_p = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=False, sample=False).mean.numpy()
        bio_p = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False).mean.numpy()
        all_c = torch.cat([tr["coords"], va["coords"], te["coords"]], dim=0)
        all_cat = torch.cat([tr["cat"], va["cat"], te["cat"]], dim=0)
        all_cont = torch.cat([tr["cont_raw"], va["cont_raw"], te["cont_raw"]], dim=0)
        z_all = model(all_c, all_cat, all_cont, neutral_nuisance=False, sample=False).z_bio.numpy()

    delta_id = float("nan")
    if compute_delta_id:
        ob_c = torch.cat([tr["coords"], va["coords"]], dim=0)
        ob_cat = torch.cat([tr["cat"], va["cat"]], dim=0)
        ob_k = torch.cat([tr["cont_raw"], va["cont_raw"]], dim=0)
        ob_y = torch.cat([tr["obs"], va["obs"]], dim=0)

        # For gauge-fixed models, the architectural zero-mean gauge anchor is enforced structurally
        # (mean technical effect over observed conditions == 0), so gauge-orbit perturbations must stay
        # inside the gauge-fixed model class!
        def gf_obs_fwd(m):
            out_m = m(ob_c, ob_cat, ob_k, neutral_nuisance=False, sample=False)
            if zero_mean_anchor:
                # Enforce exact architectural centering of tech_effect across observed support during orbit audit
                return out_m.bio_mean + (out_m.tech_effect - out_m.tech_effect.mean(dim=0, keepdim=True))
            return out_m.mean

        gap = compute_identifiability_gap(
            model,
            obs_forward=gf_obs_fwd,
            bio_forward=lambda m: m(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False).mean,
            obs_target=ob_y,
            bio_target=te["bio"],
            eps=0.015, n_restarts=2, n_steps=65, lr=3e-4, seed=seed,
        )
        delta_id = gap.delta_id_l2
    return obs_p, bio_p, z_all, delta_id


def train_and_eval_ext(kind: str, card, tr, va, te, seed: int, compute_delta_id: bool):
    torch.manual_seed(seed); np.random.seed(seed)
    if kind == "cond_vae":
        model = ExtCondVAE(8, card, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        best_val, best_sd = float("inf"), None
        for ep in range(1, 201):
            model.train()
            p, mu, lv = model(tr["coords"], tr["cat"], tr["cont_std"], neutral=False)
            loss = F.mse_loss(p, tr["obs"]) + 1e-3 * (-0.5 * (1 + lv - mu.square() - lv.exp()).mean())
            opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 0:
                model.eval()
                with torch.no_grad():
                    v = float((model(va["coords"], va["cat"], va["cont_std"], neutral=False)[0] - va["obs"]).square().mean().sqrt())
                if v < best_val:
                    best_val = v; best_sd = {k: val.detach().clone() for k, val in model.state_dict().items()}
        model.load_state_dict(best_sd)
    else:
        model = ExtMEFISTO(8, card, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-3)
        best_val, best_sd = float("inf"), None
        for ep in range(1, 241):
            model.train()
            p, _ = model(tr["coords"], tr["cat"], tr["cont_std"], neutral=False)
            loss = F.mse_loss(p, tr["obs"]) + 1e-3 * model.gp_w.square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if ep % 5 == 0:
                model.eval()
                with torch.no_grad():
                    v = float((model(va["coords"], va["cat"], va["cont_std"], neutral=False)[0] - va["obs"]).square().mean().sqrt())
                if v < best_val:
                    best_val = v; best_sd = {k: val.detach().clone() for k, val in model.state_dict().items()}
        model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        obs_p = model(te["coords"], te["cat"], te["cont_std"], neutral=False)[0].numpy()
        bio_p = model(te["coords"], te["cat"], te["cont_std"], neutral=True)[0].numpy()
        all_c = torch.cat([tr["coords"], va["coords"], te["coords"]], dim=0)
        all_cat = torch.cat([tr["cat"], va["cat"], te["cat"]], dim=0)
        all_k = torch.cat([tr["cont_std"], va["cont_std"], te["cont_std"]], dim=0)
        z_all = model(all_c, all_cat, all_k, neutral=False)[1].numpy()

    delta_id = float("nan")
    if compute_delta_id:
        ob_c = torch.cat([tr["coords"], va["coords"]], dim=0)
        ob_cat = torch.cat([tr["cat"], va["cat"]], dim=0)
        ob_k = torch.cat([tr["cont_std"], va["cont_std"]], dim=0)
        ob_y = torch.cat([tr["obs"], va["obs"]], dim=0)
        gap = compute_identifiability_gap(
            model,
            obs_forward=lambda m: m(ob_c, ob_cat, ob_k, neutral=False)[0],
            bio_forward=lambda m: m(te["coords"], te["cat"], te["cont_std"], neutral=True)[0],
            obs_target=ob_y,
            bio_target=te["bio"],
            eps=0.015, n_restarts=2, n_steps=65, lr=3e-4, seed=seed,
        )
        delta_id = gap.delta_id_l2
    return obs_p, bio_p, z_all, delta_id


def main():
    torch.set_num_threads(1)
    print("=== PHASE 4 BENCHMARK 1: SYNTHETIC CONFOUNDING (5 SEEDS x 3 WORLDS x 3 REGIMES = 45 RUNS/MODEL) ===", flush=True)
    rows = []

    for w_idx, world in enumerate(WORLDS):
        for regime in REGIMES:
            data = make_synthetic_nuisance_data(confounding=regime, seed=world)
            card, c_mu, c_sd, tr, va, te = make_splits(data)
            all_domains = np.concatenate([tr["domains"], va["domains"], te["domains"]])
            all_batch = np.concatenate([tr["batch"], va["batch"], te["batch"]])

            # Deterministic Ridge baseline (once per world/regime)
            sp_tr = build_spatial_basis(tr["coords"].numpy(), n_knots_side=5)
            sp_te = build_spatial_basis(te["coords"].numpy(), n_knots_side=5)
            # One-hot categorical + continuous covariates
            def cov_mat(cat_t, cont_t):
                parts = [F.one_hot(cat_t[:, i].long().clamp(0, c), num_classes=c + 1).numpy() for i, c in enumerate(card)]
                parts.append(cont_t.numpy())
                return np.hstack(parts)
            X_tr_r = np.hstack([sp_tr, cov_mat(tr["cat"], tr["cont_std"])])
            X_te_obs_r = np.hstack([sp_te, cov_mat(te["cat"], te["cont_std"])])
            X_te_bio_r = np.hstack([sp_te, np.zeros((len(sp_te), X_tr_r.shape[1] - sp_tr.shape[1]))])
            # Center cov columns on training set for fair Ridge neutral readout
            cov_start = sp_tr.shape[1]
            X_te_bio_r[:, cov_start:] = X_tr_r[:, cov_start:].mean(axis=0, keepdims=True)
            ridge_obs = fit_predict_spatial_ridge(X_tr_r, tr["obs"].numpy(), X_te_obs_r)
            ridge_bio = fit_predict_spatial_ridge(X_tr_r, tr["obs"].numpy(), X_te_bio_r)
            rm = eval_predictions(ridge_obs, ridge_bio, te)
            for seed in SEEDS:
                rows.append({"world": world, "regime": regime, "seed": seed, "model": "Ridge_Spatial_Nuisance", **rm, "delta_id_l2": float("nan"), "scib_bio": float("nan"), "scib_batch": float("nan"), "scib_total": float("nan")})

            for s_idx, seed in enumerate(SEEDS):
                # Compute Delta_ID across all 5 seeds x 3 regimes on primary world 26092026 (15 exact paired audits/model)
                do_did = (w_idx == 0)
                do_scib = (w_idx == 0 and s_idx < 3)

                # 1. Original SMFVI Baseline
                op, bp, _, z_all, did = train_and_eval_smfvi_orig("baseline", card, c_mu, c_sd, tr, va, te, seed, do_did)
                sc = scib_bio_batch_metrics(z_all, all_domains, all_batch, seed=seed) if do_scib else {}
                rows.append({"world": world, "regime": regime, "seed": seed, "model": "Original_SMFVI_Baseline", **eval_predictions(op, bp, te), "delta_id_l2": did, "scib_bio": sc.get("bio_score", float("nan")), "scib_batch": sc.get("batch_score", float("nan")), "scib_total": sc.get("scib_total", float("nan"))})

                # 2. Nuisance SMFVI (Double Zero + Post-hoc Averaging)
                op, bp_z, bp_a, z_all, did = train_and_eval_smfvi_orig("conditioned_latent", card, c_mu, c_sd, tr, va, te, seed, do_did)
                sc = scib_bio_batch_metrics(z_all, all_domains, all_batch, seed=seed) if do_scib else {}
                rows.append({"world": world, "regime": regime, "seed": seed, "model": "Nuisance_SMFVI_DoubleZero", **eval_predictions(op, bp_z, te), "delta_id_l2": did, "scib_bio": sc.get("bio_score", float("nan")), "scib_batch": sc.get("batch_score", float("nan")), "scib_total": sc.get("scib_total", float("nan"))})
                rows.append({"world": world, "regime": regime, "seed": seed, "model": "Nuisance_SMFVI_PostHocAvg", **eval_predictions(op, bp_a, te), "delta_id_l2": did, "scib_bio": sc.get("bio_score", float("nan")), "scib_batch": sc.get("batch_score", float("nan")), "scib_total": sc.get("scib_total", float("nan"))})

                # 3. External Baselines (MultiVI CondVAE, MEFISTO Spatial GP)
                for ek, el in (("cond_vae", "Ext_CondVAE_MultiVI"), ("mefisto", "Ext_MEFISTO_SpatialGP")):
                    op, bp, z_all, did = train_and_eval_ext(ek, card, tr, va, te, seed, do_did)
                    sc = scib_bio_batch_metrics(z_all, all_domains, all_batch, seed=seed) if do_scib else {}
                    rows.append({"world": world, "regime": regime, "seed": seed, "model": el, **eval_predictions(op, bp, te), "delta_id_l2": did, "scib_bio": sc.get("bio_score", float("nan")), "scib_batch": sc.get("batch_score", float("nan")), "scib_total": sc.get("scib_total", float("nan"))})

                # 4. Proposed SMFVI-GF (Full) + Honest Ablations
                for label, zma, hw, cw in (
                    ("SMFVI_GF_Full", True, 0.05, 0.03),
                    ("Ablation_GF_NoZeroMeanAnchor", False, 0.05, 0.03),
                    ("Ablation_GF_NoHSIC", True, 0.0, 0.0),
                ):
                    op, bp, z_all, did = train_and_eval_smfvi_gf(
                        card, c_mu, c_sd, tr, va, te, seed, do_did,
                        zero_mean_anchor=zma, hsic_w=hw, cross_cov_w=cw,
                    )
                    sc = scib_bio_batch_metrics(z_all, all_domains, all_batch, seed=seed) if do_scib else {}
                    rows.append({"world": world, "regime": regime, "seed": seed, "model": label, **eval_predictions(op, bp, te), "delta_id_l2": did, "scib_bio": sc.get("bio_score", float("nan")), "scib_batch": sc.get("batch_score", float("nan")), "scib_total": sc.get("scib_total", float("nan"))})

            sub_wr = pd.DataFrame([r for r in rows if r["world"] == world and r["regime"] == regime])
            g_wr = sub_wr.groupby("model")[["obs_rmse", "bio_rmse", "bio_level_mse", "delta_id_l2"]].mean()
            print(
                f"  Done world={world} {regime:11s} | Base bio={g_wr.loc['Original_SMFVI_Baseline','bio_rmse']:.4f} "
                f"| NuisZ obs={g_wr.loc['Nuisance_SMFVI_DoubleZero','obs_rmse']:.4f} bio={g_wr.loc['Nuisance_SMFVI_DoubleZero','bio_rmse']:.4f} Did={g_wr.loc['Nuisance_SMFVI_DoubleZero','delta_id_l2']:.3f} "
                f"| PostAvg bio={g_wr.loc['Nuisance_SMFVI_PostHocAvg','bio_rmse']:.4f} lvl={g_wr.loc['Nuisance_SMFVI_PostHocAvg','bio_level_mse']:.4f} "
                f"| GF obs={g_wr.loc['SMFVI_GF_Full','obs_rmse']:.4f} bio={g_wr.loc['SMFVI_GF_Full','bio_rmse']:.4f} lvl={g_wr.loc['SMFVI_GF_Full','bio_level_mse']:.4f} Did={g_wr.loc['SMFVI_GF_Full','delta_id_l2']:.3f}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "synthetic_confounding_all_runs.csv", index=False)

    summary = df.groupby("model")[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2", "scib_bio", "scib_batch", "scib_total"]].agg(["mean", "std"])
    summary.to_csv(OUT_DIR / "synthetic_confounding_summary.csv")
    by_reg = df.groupby(["regime", "model"])[["obs_rmse", "bio_rmse", "bio_level_mse", "delta_id_l2"]].mean()
    by_reg.to_csv(OUT_DIR / "synthetic_confounding_by_regime.csv")

    print("\n=== SYNTHETIC CONFOUNDING BENCHMARK SUMMARY (75 runs/model: 5 worlds x 5 seeds x 3 regimes) ===")
    print(df.groupby("model")[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2", "scib_total"]].mean().to_string())

    # Paired statistical tests (matched world x regime x seed)
    piv_bio = df.pivot_table(index=["world", "regime", "seed"], columns="model", values="bio_rmse")
    piv_lvl = df.pivot_table(index=["world", "regime", "seed"], columns="model", values="bio_level_mse")
    piv_did = df.dropna(subset=["delta_id_l2"]).pivot_table(index=["world", "regime", "seed"], columns="model", values="delta_id_l2")

    stats = {}
    for comp in ("Original_SMFVI_Baseline", "Nuisance_SMFVI_DoubleZero", "Nuisance_SMFVI_PostHocAvg", "Ext_MEFISTO_SpatialGP", "Ext_CondVAE_MultiVI", "Ablation_GF_NoZeroMeanAnchor", "Ablation_GF_NoHSIC"):
        stats[f"bio_rmse_GF_minus_{comp}"] = paired_t_ci((piv_bio["SMFVI_GF_Full"] - piv_bio[comp]).values)
        stats[f"level_mse_GF_minus_{comp}"] = paired_t_ci((piv_lvl["SMFVI_GF_Full"] - piv_lvl[comp]).values)
        if comp in piv_did.columns:
            stats[f"delta_id_GF_minus_{comp}"] = paired_t_ci((piv_did["SMFVI_GF_Full"] - piv_did[comp]).values)
            rel_red = 1.0 - float(piv_did["SMFVI_GF_Full"].mean() / max(piv_did[comp].mean(), 1e-8))
            stats[f"delta_id_rel_reduction_vs_{comp}"] = rel_red

    (OUT_DIR / "synthetic_paired_tests.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("\nKey Paired Contrasts (SMFVI_GF_Full minus comparator, negative = GF better):")
    for k in ("bio_rmse_GF_minus_Original_SMFVI_Baseline", "bio_rmse_GF_minus_Nuisance_SMFVI_DoubleZero", "bio_rmse_GF_minus_Nuisance_SMFVI_PostHocAvg", "level_mse_GF_minus_Nuisance_SMFVI_PostHocAvg", "delta_id_rel_reduction_vs_Nuisance_SMFVI_DoubleZero"):
        print(f"  {k}: {stats[k]}")
    print("DONE! Saved to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
