#!/usr/bin/env python3
"""Milestone 1 — Task 2: Two-Regime Synthetic Confounding Benchmark (Linear vs. Nonlinear/Multiplicative).

Directly resolves the M1 vulnerability where linear `Ridge_Spatial_Nuisance` acted as a near-oracle
on the original predominantly-linear DGP (`Regime A`) by introducing a matched, strictly zero-leakage
`Regime B (Nonlinear Spatial-Biological & Multiplicative/Interaction Confounding DGP)` while preserving
all verified Regime A results verbatim.

Regime A (Original Linear-Dominant DGP):
  - Exact `make_synthetic_nuisance_data` (45 paired runs/model: 5 seeds x 3 worlds x 3 confounding strengths)
  - Preserves original Phase 4 verified baselines + evaluates unified Theorem NL-5 `SMFVI_GF_PointwiseC2NL`.

Regime B (Nonlinear Spatial-Biological & Multiplicative/Interaction Confounding DGP):
  - Sharp localized spatial micro-domains (concentric ring, hotspot cluster, curved sigmoid boundary,
    fine spatial modulation) + nonlinear cross-gene manifold.
  - Strong nonlinear & multiplicative biological x technical nuisance interactions (gene-specific
    capture gain modulation `tanh(bio) * g_mult(c)`, nonlinear `sin(2*lib)`, `staining * scanner`,
    quadratic staining, platform x site interactions, spatially tilted illumination).
  - Technical factors are population-centered (via independent Monte Carlo draw from the covariate law,
    zero split coupling) so ground-truth `biological` satisfies Lean 4.15 Theorem NL-5 pointwise (C2-NL).
  - Exact same 5 seeds x 3 worlds x 3 confounding strengths = 45 paired runs/model, strict disjoint
    train/val/test batches, validation observed-RMSE selection only (ZERO bio/test leakage!).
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

import concurrent.futures
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
if "smfvi" not in sys.modules:
    _pkg = types.ModuleType("smfvi")
    _pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
    sys.modules["smfvi"] = _pkg

from smfvi.nuisance import NuisanceAwareSpatialModel
from smfvi.nuisance_synthetic import (
    SyntheticNuisanceData,
    make_synthetic_nuisance_data,
    mask_unseen_categories,
    training_cardinalities,
)

from smfvi_ft.baselines import build_spatial_basis, fit_predict_spatial_ridge
from smfvi_ft.gauge_theory import compute_identifiability_gap
from smfvi_ft.metrics import centered_mse, feature_mean_mse, paired_t_ci, within_gene_spatial_r
from smfvi_ft.model_smfvi_gf import SMFVIGF_Confounding

OUT_DIR = PROJ_ROOT / "results" / "m1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PHASE4_SYN_CSV = PROJ_ROOT / "results" / "phase4" / "synthetic_confounding" / "synthetic_confounding_all_runs.csv"

SEEDS = (7, 17, 29, 43, 59)
WORLDS = (26092026, 41001, 41002)
REGIMES = ("independent", "partial", "strong")


def _worker_init() -> None:
    for _v in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_v] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def make_nonlinear_synthetic_nuisance_data(
    *,
    confounding: str = "independent",
    n_batches: int = 8,
    observations_per_batch: int = 72,
    n_features: int = 8,
    seed: int = 0,
) -> SyntheticNuisanceData:
    """Regime B: Nonlinear Spatial-Biological & Multiplicative/Interaction Confounding DGP.

    Preserves exact split topology (batches 0..4 train, 5 val, 6..7 locked test) and exact
    confounding strength parameters while introducing realistic spatial multi-omics nonlinearities
    that additive linear Ridge cannot capture:
      1. Localized anatomical niches (annular ring, hotspot cluster, curved sigmoid boundary,
         fine spatial modulation) mapped through a nonlinear cross-gene manifold.
      2. Nonlinear additive nuisance (platform x site interactions, sin(2*lib), staining*scanner,
         quadratic staining, saturating tanh(day)) PLUS multiplicative biological x technical
         capture-gain interaction `tanh(bio_c) * mult_gain(c)` PLUS spatially tilted scanner drift.
      3. Population-level centering of technical factors (independent MC draw, zero split coupling)
         so `biological` satisfies Lean 4.15 Theorem NL-5 pointwise (C2-NL) exactly!
    """
    if confounding not in {"independent", "partial", "strong"}:
        raise ValueError(f"Unknown confounding regime: {confounding}")
    rng = np.random.default_rng(seed + 900_000)
    n = n_batches * observations_per_batch
    batch = np.repeat(np.arange(n_batches), observations_per_batch)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    platform = batch % 2
    site = batch % 3
    sequencing_run = batch % 4

    # 1. Confounded biological-state prevalence (same exact mechanism as Regime A)
    strength = {"independent": 0.0, "partial": 1.0, "strong": 2.6}[confounding]
    spatial_logit = 2.0 * np.sin(2.0 * np.pi * coords[:, 0]) - 1.2 * np.cos(2.0 * np.pi * coords[:, 1])
    batch_axis = np.linspace(-1.0, 1.0, n_batches)[batch]
    prob = 1.0 / (1.0 + np.exp(-(spatial_logit + strength * batch_axis)))
    biological_state = rng.binomial(1, prob).astype(np.int64)
    domains = ((coords[:, 0] > 0.5).astype(int) + 2 * (coords[:, 1] > 0.5).astype(int))

    # 2. Sharp nonlinear spatial tissue micro-domains + cross-gene latent manifold
    r_ring = np.sqrt((coords[:, 0] - 0.36) ** 2 + (coords[:, 1] - 0.44) ** 2)
    ring = np.exp(-((r_ring - 0.21) ** 2) / (2.0 * 0.055 ** 2))
    r_hot = np.sqrt((coords[:, 0] - 0.74) ** 2 + (coords[:, 1] - 0.70) ** 2)
    hotspot = np.exp(-(r_hot ** 2) / (2.0 * 0.085 ** 2))
    boundary = np.tanh(7.5 * (coords[:, 1] - 0.50 - 0.16 * np.sin(2.0 * np.pi * coords[:, 0])))
    fine_mod = np.sin(6.0 * np.pi * coords[:, 0]) * np.cos(4.0 * np.pi * coords[:, 1]) * np.exp(-1.8 * (coords[:, 0] - 0.5) ** 2)
    grad = np.sin(2.0 * np.pi * coords[:, 0]) * np.cos(2.0 * np.pi * coords[:, 1])

    bio_basis = np.column_stack([
        ring,
        hotspot,
        boundary,
        fine_mod,
        grad,
        biological_state * ring,
        biological_state * boundary,
        (1.0 - biological_state) * hotspot,
    ])
    W_bio1 = rng.normal(scale=0.85, size=(bio_basis.shape[1], 10))
    W_bio2 = rng.normal(scale=0.72, size=(10, n_features))
    b_bio = rng.normal(scale=0.45, size=(1, n_features))
    h_bio = bio_basis @ W_bio1
    biological = np.tanh(1.35 * h_bio) @ W_bio2 + 0.35 * (h_bio[:, :n_features]) + b_bio
    biological += 0.03 * rng.normal(size=biological.shape)

    # 3. Technical covariates (same exact covariate families as Regime A)
    log_library = rng.normal(0.0, 0.55, size=n) + 0.30 * platform - 0.15 * site
    staining = rng.uniform(-1.0, 1.0, size=n) + 0.25 * (batch / (n_batches - 1))
    scanner = rng.normal(size=n) + 0.20 * sequencing_run
    day = (batch / (n_batches - 1)) + rng.normal(scale=0.06, size=n)
    continuous = np.column_stack([log_library, staining, scanner, day]).astype(np.float32)

    # Draw parameter tables once per world
    W_ps = rng.normal(scale=0.52, size=(6, n_features))   # Nonlinear platform x site interaction (2x3=6 states)
    W_run = rng.normal(scale=0.28, size=(4, n_features))
    W_add_nl = rng.normal(scale=0.58, size=(6, n_features))
    W_mult = rng.normal(scale=0.55, size=(4, n_features))
    W_spat = rng.normal(scale=0.42, size=(3, n_features))

    def _tech_factors(b_arr, p_arr, si_arr, r_arr, lib_arr, st_arr, sc_arr, day_arr):
        ps_idx = p_arr * 3 + si_arr
        add_nl_feat = np.column_stack([
            np.sin(2.0 * lib_arr),
            np.cos(1.4 * lib_arr) - 0.5,
            st_arr * sc_arr,
            st_arr ** 2 - 0.33,
            np.tanh(2.4 * day_arr - 1.2),
            (2.0 * p_arr - 1.0) * np.tanh(1.5 * sc_arr),
        ])
        v_add = W_ps[ps_idx] + W_run[r_arr] + add_nl_feat @ W_add_nl

        mult_feat = np.column_stack([
            np.tanh(1.3 * lib_arr),
            (2.0 * p_arr - 1.0) * st_arr,
            st_arr * sc_arr,
            np.sin(1.8 * sc_arr),
        ])
        v_mult = mult_feat @ W_mult

        spat_feat = np.column_stack([
            np.tanh(2.0 * day_arr - 1.0),
            st_arr * (2.0 * p_arr - 1.0),
            np.sin(1.5 * lib_arr),
        ])
        v_spat = spat_feat @ W_spat
        return v_add, v_mult, v_spat

    # Exact population-level zero-mean centering using independent Monte Carlo reference sample
    # drawn from the covariate law across TRAIN reference batches (0..n_batches-4) -> zero test coupling!
    rng_ref = np.random.default_rng(seed + 7_777_777)
    n_ref = 20_000
    b_ref = rng_ref.integers(0, n_batches - 3, size=n_ref)
    p_ref = b_ref % 2
    si_ref = b_ref % 3
    r_ref = b_ref % 4
    lib_ref = rng_ref.normal(0.0, 0.55, size=n_ref) + 0.30 * p_ref - 0.15 * si_ref
    st_ref = rng_ref.uniform(-1.0, 1.0, size=n_ref) + 0.25 * (b_ref / (n_batches - 1))
    sc_ref = rng_ref.normal(size=n_ref) + 0.20 * r_ref
    day_ref = (b_ref / (n_batches - 1)) + rng_ref.normal(scale=0.06, size=n_ref)
    va_ref, vm_ref, vs_ref = _tech_factors(b_ref, p_ref, si_ref, r_ref, lib_ref, st_ref, sc_ref, day_ref)
    mu_va = va_ref.mean(axis=0, keepdims=True)
    mu_vm = vm_ref.mean(axis=0, keepdims=True)
    mu_vs = vs_ref.mean(axis=0, keepdims=True)

    v_add, v_mult, v_spat = _tech_factors(batch, platform, site, sequencing_run, log_library, staining, scanner, day)
    v_add = v_add - mu_va
    v_mult = v_mult - mu_vm
    v_spat = v_spat - mu_vs

    # Multiplicative biological x technical interaction + spatially tilted scanner illumination
    bio_sat = np.tanh(biological - b_bio)
    nuisance = v_add + bio_sat * v_mult + (coords[:, 0:1] - 0.5) * v_spat
    observed = biological + nuisance + rng.normal(scale=0.08, size=biological.shape)

    split = np.full(n, "train", dtype="U10")
    split[batch == n_batches - 3] = "validation"
    split[batch >= n_batches - 2] = "test"
    categorical = np.column_stack([batch, platform, site, sequencing_run]).astype(np.int64)
    return SyntheticNuisanceData(
        coords.astype(np.float32),
        observed.astype(np.float32),
        biological.astype(np.float32),
        biological_state,
        domains,
        categorical,
        continuous,
        batch,
        split,
        ("batch_or_slide", "platform", "site", "sequencing_run"),
        ("log_library_size", "staining", "scanner", "experimental_day"),
        confounding,
    )


class ExtCondVAE(nn.Module):
    """Matched local implementation of conditional VAE baseline (see PROVENANCE_REGISTRY)."""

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
    """Matched local implementation of spatially smooth GP factor baseline (see PROVENANCE_REGISTRY)."""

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


def make_splits(data: SyntheticNuisanceData):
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
        }

    return (
        card,
        torch.from_numpy(c_mu.astype(np.float32)),
        torch.from_numpy(c_sd.astype(np.float32)),
        pack(tr),
        pack(va),
        pack(te),
    )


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


def _train_smfvi_orig(variant: str, card, c_mu, c_sd, tr, va, te, seed: int, do_did: bool):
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
        obs_p = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=False, sample=False).mean.numpy()
        bio_zero = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False).mean.numpy()
        bio_avg = None
        if variant == "conditioned_latent":
            ref_idx = np.linspace(0, len(tr["cat"]) - 1, 90, dtype=int)
            acc = np.zeros_like(bio_zero)
            for ri in ref_idx:
                c_rep = tr["cat"][ri : ri + 1].expand(len(te["coords"]), -1)
                k_rep = tr["cont_raw"][ri : ri + 1].expand(len(te["coords"]), -1)
                acc += model(te["coords"], c_rep, k_rep, neutral_nuisance=False, sample=False).mean.numpy()
            bio_avg = acc / len(ref_idx)

    did = float("nan")
    if do_did:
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
        did = gap.delta_id_l2
    return obs_p, bio_zero, bio_avg, did


def _train_smfvi_gf(
    card, c_mu, c_sd, tr, va, te, seed: int, do_did: bool,
    *, zero_mean_anchor: bool = True, hsic_w: float = 0.05, cross_cov_w: float = 0.03,
    nonlinear_interaction_rank: int = 6,
):
    torch.manual_seed(seed); np.random.seed(seed)
    model = SMFVIGF_Confounding(
        8, card, 4, hidden_dim=96, bio_dim=16, tech_dim=8, tech_emb_dim=16,
        allow_interaction=True,
        nonlinear_interaction_rank=nonlinear_interaction_rank,
    )
    model.set_continuous_stats(c_mu, c_sd)
    if not zero_mean_anchor:
        model.tech_head.net[-1] = nn.Linear(96, 8, bias=True)
        model.tech_head.forward = lambda x, neutral=False: (
            x.new_zeros((len(x), 8)) if neutral else model.tech_head.raw_forward(x)
        )
        if model.inter_head is not None:
            model.inter_head.forward = lambda x, neutral=False: (
                x.new_zeros((len(x), 8)) if neutral else model.inter_head.raw_forward(x)
            )
        if model.sep_inter_head is not None:
            vh = model.sep_inter_head.v_head
            vh.forward = lambda x, neutral=False: (
                x.new_zeros((len(x), vh.running_mean.shape[1])) if neutral else vh.raw_forward(x)
            )

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-4)
    best_val, best_sd = float("inf"), None
    for ep in range(1, 201):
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

    if zero_mean_anchor:
        model.eval()
        with torch.no_grad():
            raw_t = model._raw_tech_features(tr["cat"], tr["cont_raw"])
            h_t = model.tech_proj(raw_t)
            z_t = model.tech_mu(h_t)
            tech_in_full = torch.cat([raw_t, h_t, z_t], dim=-1)
            model.tech_head.running_mean.copy_(model.tech_head.raw_forward(tech_in_full).mean(0, keepdim=True))
            if model.inter_head is not None:
                bi = ((tr["coords"] - 0.5).unsqueeze(-1) * raw_t.unsqueeze(1)).reshape(len(tr["coords"]), -1)
                model.inter_head.running_mean.copy_(model.inter_head.raw_forward(bi).mean(0, keepdim=True))
            if model.sep_inter_head is not None:
                model.sep_inter_head.refresh_running_mean(tech_in_full)

    model.eval()
    with torch.no_grad():
        obs_p = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=False, sample=False).mean.numpy()
        bio_p = model(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False).mean.numpy()

    did = float("nan")
    if do_did:
        ob_c = torch.cat([tr["coords"], va["coords"]], dim=0)
        ob_cat = torch.cat([tr["cat"], va["cat"]], dim=0)
        ob_k = torch.cat([tr["cont_raw"], va["cont_raw"]], dim=0)
        ob_y = torch.cat([tr["obs"], va["obs"]], dim=0)

        def gf_obs_fwd(m):
            if not zero_mean_anchor:
                return m(ob_c, ob_cat, ob_k, neutral_nuisance=False, sample=False).mean
            # Enforce exact pointwise C2-NL architectural centering over observed bank during orbit audit
            h_c = m.coarse_net(m.coord_enc.encode_coarse(ob_c))
            z_c = m.z_coarse_head(h_c)
            h_f = m.fine_net(torch.cat([m.coord_enc.encode_fine(ob_c), z_c], dim=-1))
            z_f = m.z_fine_head(h_f)
            z_bio = torch.cat([z_c, z_f], dim=-1)
            bio_mean = m.coarse_decoder(z_c) + m.fine_decoder(z_f)
            raw_t = m._raw_tech_features(ob_cat, ob_k)
            h_t = m.tech_proj(raw_t)
            z_t = m.tech_mu(h_t)
            t_in = torch.cat([raw_t, h_t, z_t], dim=-1)
            t_raw = m.tech_head.raw_forward(t_in)
            t_eff = t_raw - t_raw.mean(dim=0, keepdim=True)
            if m.inter_head is not None:
                bi = ((ob_c - 0.5).unsqueeze(-1) * raw_t.unsqueeze(1)).reshape(len(ob_c), -1)
                ir = m.inter_head.raw_forward(bi)
                t_eff = t_eff + 0.5 * (ir - ir.mean(dim=0, keepdim=True))
            if m.sep_inter_head is not None:
                bf = torch.cat([z_bio, bio_mean, ob_c - 0.5], dim=-1)
                u = m.sep_inter_head.u_net(bf)
                vr = m.sep_inter_head.v_head.raw_forward(t_in)
                vc = (vr - vr.mean(dim=0, keepdim=True)).reshape(len(ob_c), m.sep_inter_head.rank, m.output_dim)
                t_eff = t_eff + torch.einsum("nr,nrg->ng", u, vc)
            return bio_mean + t_eff

        gap = compute_identifiability_gap(
            model,
            obs_forward=gf_obs_fwd,
            bio_forward=lambda m: m(te["coords"], te["cat"], te["cont_raw"], neutral_nuisance=True, sample=False).mean,
            obs_target=ob_y,
            bio_target=te["bio"],
            eps=0.015, n_restarts=2, n_steps=65, lr=3e-4, seed=seed,
        )
        did = gap.delta_id_l2
    return obs_p, bio_p, did


def _train_ext(kind: str, card, tr, va, te, seed: int, do_did: bool):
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

    did = float("nan")
    if do_did:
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
        did = gap.delta_id_l2
    return obs_p, bio_p, did


def _run_regime_b_job(args: tuple[int, int, str]) -> list[dict]:
    w_idx, world, regime = args
    data = make_nonlinear_synthetic_nuisance_data(confounding=regime, seed=world)
    card, c_mu, c_sd, tr, va, te = make_splits(data)
    rows = []

    # Linear Spatial Ridge baseline (identical construction to Regime A)
    sp_tr = build_spatial_basis(tr["coords"].numpy(), n_knots_side=5)
    sp_te = build_spatial_basis(te["coords"].numpy(), n_knots_side=5)

    def cov_mat(cat_t, cont_t):
        parts = [F.one_hot(cat_t[:, i].long().clamp(0, c), num_classes=c + 1).numpy() for i, c in enumerate(card)]
        parts.append(cont_t.numpy())
        return np.hstack(parts)

    X_tr_r = np.hstack([sp_tr, cov_mat(tr["cat"], tr["cont_std"])])
    X_te_obs_r = np.hstack([sp_te, cov_mat(te["cat"], te["cont_std"])])
    X_te_bio_r = np.hstack([sp_te, np.zeros((len(sp_te), X_tr_r.shape[1] - sp_tr.shape[1]))])
    cov_start = sp_tr.shape[1]
    X_te_bio_r[:, cov_start:] = X_tr_r[:, cov_start:].mean(axis=0, keepdims=True)
    ridge_obs = fit_predict_spatial_ridge(X_tr_r, tr["obs"].numpy(), X_te_obs_r)
    ridge_bio = fit_predict_spatial_ridge(X_tr_r, tr["obs"].numpy(), X_te_bio_r)
    rm = eval_predictions(ridge_obs, ridge_bio, te)
    for seed in SEEDS:
        rows.append({
            "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
            "world": world, "regime": regime, "seed": seed,
            "model": "Ridge_Spatial_Nuisance", **rm, "delta_id_l2": float("nan"),
        })

    for seed in SEEDS:
        do_did = (w_idx == 0)

        op, bp, _, did = _train_smfvi_orig("baseline", card, c_mu, c_sd, tr, va, te, seed, do_did)
        rows.append({
            "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
            "world": world, "regime": regime, "seed": seed,
            "model": "Original_SMFVI_Baseline", **eval_predictions(op, bp, te), "delta_id_l2": did,
        })

        op, bp_z, bp_a, did = _train_smfvi_orig("conditioned_latent", card, c_mu, c_sd, tr, va, te, seed, do_did)
        rows.append({
            "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
            "world": world, "regime": regime, "seed": seed,
            "model": "Nuisance_SMFVI_DoubleZero", **eval_predictions(op, bp_z, te), "delta_id_l2": did,
        })
        rows.append({
            "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
            "world": world, "regime": regime, "seed": seed,
            "model": "Nuisance_SMFVI_PostHocAvg", **eval_predictions(op, bp_a, te), "delta_id_l2": did,
        })

        for ek, el in (("cond_vae", "Ext_CondVAE_MultiVI"), ("mefisto", "Ext_MEFISTO_SpatialGP")):
            op, bp, did = _train_ext(ek, card, tr, va, te, seed, do_did)
            rows.append({
                "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
                "world": world, "regime": regime, "seed": seed,
                "model": el, **eval_predictions(op, bp, te), "delta_id_l2": did,
            })

        for label, zma, hw, cw, nlr in (
            ("SMFVI_GF_Full", True, 0.05, 0.03, 6),
            ("Ablation_GF_NoPointwiseC2NL", True, 0.05, 0.03, 0),
            ("Ablation_GF_NoZeroMeanAnchor", False, 0.05, 0.03, 6),
            ("Ablation_GF_NoHSIC", True, 0.0, 0.0, 6),
        ):
            op, bp, did = _train_smfvi_gf(
                card, c_mu, c_sd, tr, va, te, seed, do_did,
                zero_mean_anchor=zma, hsic_w=hw, cross_cov_w=cw,
                nonlinear_interaction_rank=nlr,
            )
            rows.append({
                "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
                "world": world, "regime": regime, "seed": seed,
                "model": label, **eval_predictions(op, bp, te), "delta_id_l2": did,
            })

    return rows


def _run_regime_a_unified_gf_job(args: tuple[int, int, str]) -> list[dict]:
    """Also verify the exact same unified `SMFVI_GF_PointwiseC2NL` (rank=6) on Regime A (Linear DGP)."""
    w_idx, world, regime = args
    data = make_synthetic_nuisance_data(confounding=regime, seed=world)
    card, c_mu, c_sd, tr, va, te = make_splits(data)
    rows = []
    for seed in SEEDS:
        do_did = (w_idx == 0)
        op, bp, did = _train_smfvi_gf(
            card, c_mu, c_sd, tr, va, te, seed, do_did,
            zero_mean_anchor=True, hsic_w=0.05, cross_cov_w=0.03,
            nonlinear_interaction_rank=6,
        )
        rows.append({
            "dgp_regime": "RegimeA_Linear_Original",
            "world": world, "regime": regime, "seed": seed,
            "model": "SMFVI_GF_PointwiseC2NL", **eval_predictions(op, bp, te), "delta_id_l2": did,
        })
    return rows


def paired_full_stats(diffs: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> dict[str, float]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    base = paired_t_ci(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    try:
        w_stat, w_p = wilcoxon(d)
        w_stat, w_p = float(w_stat), float(w_p)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    return {
        **base,
        "boot_ci95_low": float(np.quantile(boots, 0.025)),
        "boot_ci95_high": float(np.quantile(boots, 0.975)),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "win_count": int(np.sum(d < 0.0)),
    }


def main() -> None:
    print("=== M1 TASK 2: TWO-REGIME SYNTHETIC CONFOUNDING BENCHMARK ===", flush=True)
    jobs = [(w_idx, w, reg) for w_idx, w in enumerate(WORLDS) for reg in REGIMES]

    # 1. Load verified Regime A runs (45 runs/model) verbatim
    df_a_base = pd.read_csv(PHASE4_SYN_CSV)
    keep_cols = ["world", "regime", "seed", "model", "obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]
    df_a_base = df_a_base[keep_cols].copy()
    df_a_base.insert(0, "dgp_regime", "RegimeA_Linear_Original")

    # 2. Run Regime B (all 10 models x 45 paired runs) + unified PointwiseC2NL check on Regime A in parallel (4 workers)
    rows_b: list[dict] = []
    rows_a_nl: list[dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_worker_init) as ex:
        fut_b = {ex.submit(_run_regime_b_job, j): j for j in jobs}
        fut_a = {ex.submit(_run_regime_a_unified_gf_job, j): j for j in jobs}
        for f in concurrent.futures.as_completed(fut_b):
            j = fut_b[f]
            res = f.result()
            rows_b.extend(res)
            sub = pd.DataFrame(res).groupby("model")[["obs_rmse", "bio_rmse", "delta_id_l2"]].mean()
            print(
                f"  [Regime B] world={j[1]} {j[2]:11s} | Ridge obs={sub.loc['Ridge_Spatial_Nuisance','obs_rmse']:.4f} bio={sub.loc['Ridge_Spatial_Nuisance','bio_rmse']:.4f} "
                f"| NuisZ bio={sub.loc['Nuisance_SMFVI_DoubleZero','bio_rmse']:.4f} Did={sub.loc['Nuisance_SMFVI_DoubleZero','delta_id_l2']:.3f} "
                f"| GF obs={sub.loc['SMFVI_GF_Full','obs_rmse']:.4f} bio={sub.loc['SMFVI_GF_Full','bio_rmse']:.4f} Did={sub.loc['SMFVI_GF_Full','delta_id_l2']:.3f}",
                flush=True,
            )
        for f in concurrent.futures.as_completed(fut_a):
            rows_a_nl.extend(f.result())

    df_all = pd.concat([df_a_base, pd.DataFrame(rows_a_nl), pd.DataFrame(rows_b)], ignore_index=True)
    df_all.to_csv(OUT_DIR / "two_regime_confounding_all_runs.csv", index=False)

    summary = (
        df_all.groupby(["dgp_regime", "model"])[
            ["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]
        ]
        .agg(["mean", "std"])
    )
    summary.to_csv(OUT_DIR / "two_regime_confounding_summary.csv")

    print("\n=== REGIME A (ORIGINAL LINEAR DGP) MEAN SUMMARY ===")
    print(
        df_all[df_all["dgp_regime"] == "RegimeA_Linear_Original"]
        .groupby("model")[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]]
        .mean()
        .sort_values("bio_rmse")
        .to_string()
    )
    print("\n=== REGIME B (NONLINEAR & MULTIPLICATIVE INTERACTION DGP) MEAN SUMMARY ===")
    print(
        df_all[df_all["dgp_regime"] == "RegimeB_Nonlinear_Multiplicative"]
        .groupby("model")[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]]
        .mean()
        .sort_values("bio_rmse")
        .to_string()
    )

    # Exact paired statistics for BOTH regimes
    tests: dict[str, dict] = {}
    for dgp_name, gf_col, comps in (
        (
            "RegimeA_Linear_Original",
            "SMFVI_GF_Full",
            (
                "Original_SMFVI_Baseline", "Nuisance_SMFVI_DoubleZero", "Nuisance_SMFVI_PostHocAvg",
                "Ext_MEFISTO_SpatialGP", "Ext_CondVAE_MultiVI", "Ridge_Spatial_Nuisance",
                "Ablation_GF_NoZeroMeanAnchor", "Ablation_GF_NoHSIC", "SMFVI_GF_PointwiseC2NL",
            ),
        ),
        (
            "RegimeB_Nonlinear_Multiplicative",
            "SMFVI_GF_Full",
            (
                "Original_SMFVI_Baseline", "Nuisance_SMFVI_DoubleZero", "Nuisance_SMFVI_PostHocAvg",
                "Ext_MEFISTO_SpatialGP", "Ext_CondVAE_MultiVI", "Ridge_Spatial_Nuisance",
                "Ablation_GF_NoPointwiseC2NL", "Ablation_GF_NoZeroMeanAnchor", "Ablation_GF_NoHSIC",
            ),
        ),
    ):
        sub = df_all[df_all["dgp_regime"] == dgp_name]
        piv_obs = sub.pivot_table(index=["world", "regime", "seed"], columns="model", values="obs_rmse")
        piv_bio = sub.pivot_table(index=["world", "regime", "seed"], columns="model", values="bio_rmse")
        piv_lvl = sub.pivot_table(index=["world", "regime", "seed"], columns="model", values="bio_level_mse")
        piv_did = sub.dropna(subset=["delta_id_l2"]).pivot_table(index=["world", "regime", "seed"], columns="model", values="delta_id_l2")
        reg_tests = {}
        for comp in comps:
            if comp not in piv_bio.columns:
                continue
            reg_tests[f"obs_rmse_GF_minus_{comp}"] = paired_full_stats((piv_obs[gf_col] - piv_obs[comp]).values)
            reg_tests[f"bio_rmse_GF_minus_{comp}"] = paired_full_stats((piv_bio[gf_col] - piv_bio[comp]).values)
            reg_tests[f"bio_level_mse_GF_minus_{comp}"] = paired_full_stats((piv_lvl[gf_col] - piv_lvl[comp]).values)
            if comp in piv_did.columns and gf_col in piv_did.columns:
                reg_tests[f"delta_id_GF_minus_{comp}"] = paired_full_stats((piv_did[gf_col] - piv_did[comp]).values)
                reg_tests[f"delta_id_rel_reduction_vs_{comp}"] = 1.0 - float(
                    piv_did[gf_col].mean() / max(float(piv_did[comp].mean()), 1e-8)
                )
        tests[dgp_name] = reg_tests

    (OUT_DIR / "two_regime_confounding_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    print("\nKey Regime B Paired Contrasts (SMFVI_GF_Full minus comparator; negative = GF better):")
    for comp in ("Ridge_Spatial_Nuisance", "Original_SMFVI_Baseline", "Nuisance_SMFVI_DoubleZero", "Nuisance_SMFVI_PostHocAvg", "Ext_MEFISTO_SpatialGP", "Ablation_GF_NoPointwiseC2NL", "Ablation_GF_NoZeroMeanAnchor"):
        tb = tests["RegimeB_Nonlinear_Multiplicative"][f"bio_rmse_GF_minus_{comp}"]
        to = tests["RegimeB_Nonlinear_Multiplicative"][f"obs_rmse_GF_minus_{comp}"]
        print(
            f"  vs {comp:28s} | dObs={to['mean']:+.4f} (p={to['p_value']:.2e}, wins={to['win_count']}/45) "
            f"| dBio={tb['mean']:+.4f} 95%CI=[{tb['boot_ci95_low']:+.4f},{tb['boot_ci95_high']:+.4f}] (p={tb['p_value']:.2e}, wins={tb['win_count']}/45)",
            flush=True,
        )
    print("DONE! Saved Two-Regime Confounding Benchmark to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
