#!/usr/bin/env python3
"""Phase 1 Empirical Audit: Continuous Gauge Orbits & The Identifiability Gap (Delta_ID).

1. Audits all frozen SMFVI nuisance-optimization checkpoints across independent, partial,
   and strong confounding regimes (both exact continuous O(d_t)/affine orbits and
   general adversarial Delta_ID(theta; eps)).
2. Audits external probabilistic baselines (MultiVI/totalVI-style conditional VAE and
   MEFISTO-style spatially smooth Gaussian Process factor model).
3. Audits heterogeneous platform scaling checkpoints (curated-62 vs expanded-81 FullSMFVI30)
   to directly test whether heterogeneous expansion widens Delta_ID.
4. Tests the central Phase 1 empirical claim: higher Delta_ID predicts biological RMSE
   degradation and model ranking instability across confounding regimes.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import torch.nn as nn
import torch.nn.functional as F

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
BASELINE_REPO = Path(
    "/Users/swethasunilkumar/Documents/Codex/2026-09-20/you-are-taking-ownership-of-this/SMFVI-data-ablation"
)
NUIS_RUNS = ATLAS_ROOT / "reports" / "nuisance_optimization" / "runs"
OUT_DIR = PROJ_ROOT / "results" / "phase1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

from smfvi_ft.gauge_theory import (
    audit_exact_continuous_gauge_orbit,
    compute_identifiability_gap,
)

# Import production SMFVI nuisance modules cleanly
pkg = types.ModuleType("smfvi")
pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
sys.modules["smfvi"] = pkg
from smfvi.nuisance import NuisanceAwareSpatialModel
from smfvi.nuisance_synthetic import (
    make_synthetic_nuisance_data,
    training_cardinalities,
    mask_unseen_categories,
)


class ExternalCondVAE(nn.Module):
    """MultiVI/totalVI-style conditional VAE baseline (encodes coords + covariates -> z_bio,
    decodes concat(z_bio, batch_onehot, continuous_cov) -> expression)."""

    def __init__(self, output_dim: int, cardinalities: tuple[int, ...], cont_dim: int, z_dim: int = 12, hidden: int = 64):
        super().__init__()
        self.cardinalities = cardinalities
        self.cont_dim = cont_dim
        self.cov_dim = sum(c + 1 for c in cardinalities) + cont_dim
        self.enc = nn.Sequential(
            nn.Linear(2 + self.cov_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.mu = nn.Linear(hidden, z_dim)
        self.logvar = nn.Linear(hidden, z_dim)
        self.dec = nn.Sequential(
            nn.Linear(z_dim + self.cov_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, output_dim),
        )

    def _cov(self, cat: torch.Tensor, cont: torch.Tensor, neutral: bool) -> torch.Tensor:
        if neutral:
            return cont.new_zeros((len(cont), self.cov_dim))
        parts = []
        for idx, card in enumerate(self.cardinalities):
            lvl = cat[:, idx].long().clamp(0, card)
            parts.append(F.one_hot(lvl, num_classes=card + 1).float())
        parts.append(cont)
        return torch.cat(parts, dim=-1)

    def forward(self, coords: torch.Tensor, cat: torch.Tensor, cont: torch.Tensor, neutral: bool = False):
        cov = self._cov(cat, cont, neutral=neutral)
        # Encoder always uses zero cov for pure spatial-bio encoding during neutral readout
        h = self.enc(torch.cat([coords, cov], dim=-1))
        mu = self.mu(h)
        lv = self.logvar(h).clamp(-6.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training and not neutral else mu
        pred = self.dec(torch.cat([z, cov], dim=-1))
        return pred, mu, lv


class ExternalMEFISTO(nn.Module):
    """MEFISTO-style spatially smooth multi-omics factor model:
    x(s, c) = W_bio * z_GP(s) + W_tech * h(c) + b,
    where z_GP(s) = Phi_RBF(s) A is a smooth Matérn/RBF spatial kernel factor process
    with lengthscale regularization (exact dual-GP kernel basis)."""

    def __init__(self, output_dim: int, cardinalities: tuple[int, ...], cont_dim: int, n_factors: int = 10, n_knots: int = 25):
        super().__init__()
        self.cardinalities = cardinalities
        self.cov_dim = sum(c + 1 for c in cardinalities) + cont_dim
        gx = torch.linspace(0.0, 1.0, int(np.sqrt(n_knots)))
        xx, yy = torch.meshgrid(gx, gx, indexing="ij")
        self.register_buffer("knots", torch.stack([xx.ravel(), yy.ravel()], dim=-1))
        self.log_ls = nn.Parameter(torch.full((n_factors,), -1.2))
        self.gp_weights = nn.Parameter(torch.randn(len(self.knots), n_factors) * 0.1)
        self.W_bio = nn.Linear(n_factors, output_dim, bias=True)
        self.W_tech = nn.Linear(self.cov_dim, output_dim, bias=False)

    def _cov(self, cat: torch.Tensor, cont: torch.Tensor, neutral: bool) -> torch.Tensor:
        if neutral:
            return cont.new_zeros((len(cont), self.cov_dim))
        parts = []
        for idx, card in enumerate(self.cardinalities):
            lvl = cat[:, idx].long().clamp(0, card)
            parts.append(F.one_hot(lvl, num_classes=card + 1).float())
        parts.append(cont)
        return torch.cat(parts, dim=-1)

    def forward(self, coords: torch.Tensor, cat: torch.Tensor, cont: torch.Tensor, neutral: bool = False):
        d2 = torch.cdist(coords, self.knots, p=2).square()  # (N, M)
        ls = torch.exp(self.log_ls).clamp(0.05, 2.0)        # (K,)
        # Smooth RBF kernel basis per factor
        kern = torch.exp(-0.5 * d2[:, :, None] / (ls[None, None, :] ** 2))  # (N, M, K)
        factors = (kern * self.gp_weights[None, :, :]).sum(dim=1)           # (N, K)
        cov = self._cov(cat, cont, neutral=neutral)
        return self.W_bio(factors) + self.W_tech(cov), factors


def fit_external_baseline(kind: str, data, seed: int = 17):
    torch.manual_seed(seed)
    np.random.seed(seed)
    card = training_cardinalities(data)
    tr = np.flatnonzero(data.split == "train")
    va = np.flatnonzero(data.split == "validation")
    te = np.flatnonzero(data.split == "test")

    c_mu = torch.from_numpy(data.continuous[tr].mean(0))
    c_sd = torch.from_numpy(data.continuous[tr].std(0)).clamp_min(1e-6)

    def make_split(idx):
        return (
            torch.from_numpy(data.coords[idx]),
            torch.from_numpy(mask_unseen_categories(data.categorical[idx], card)),
            (torch.from_numpy(data.continuous[idx]) - c_mu) / c_sd,
            torch.from_numpy(data.observed[idx]),
            torch.from_numpy(data.biological[idx]),
        )

    tr_t, va_t, te_t = make_split(tr), make_split(va), make_split(te)
    if kind == "cond_vae":
        model = ExternalCondVAE(8, card, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        best_val, best_sd = float("inf"), None
        for ep in range(250):
            model.train()
            pred, mu, lv = model(tr_t[0], tr_t[1], tr_t[2], neutral=False)
            kl = -0.5 * (1 + lv - mu.square() - lv.exp()).mean()
            loss = F.mse_loss(pred, tr_t[3]) + 1e-3 * kl
            opt.zero_grad(); loss.backward(); opt.step()
            if (ep + 1) % 5 == 0:
                model.eval()
                with torch.no_grad():
                    vp = model(va_t[0], va_t[1], va_t[2], neutral=False)[0]
                    vscore = float((vp - va_t[3]).square().mean().sqrt())
                if vscore < best_val:
                    best_val = vscore
                    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_sd)
        return model, tr_t, va_t, te_t
    elif kind == "mefisto":
        model = ExternalMEFISTO(8, card, 4)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-3)
        best_val, best_sd = float("inf"), None
        for ep in range(300):
            model.train()
            pred, factors = model(tr_t[0], tr_t[1], tr_t[2], neutral=False)
            loss = F.mse_loss(pred, tr_t[3]) + 1e-3 * model.gp_weights.square().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if (ep + 1) % 5 == 0:
                model.eval()
                with torch.no_grad():
                    vp = model(va_t[0], va_t[1], va_t[2], neutral=False)[0]
                    vscore = float((vp - va_t[3]).square().mean().sqrt())
                if vscore < best_val:
                    best_val = vscore
                    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_sd)
        return model, tr_t, va_t, te_t
    raise ValueError(kind)


def main() -> None:
    torch.set_num_threads(1)
    print("=== PHASE 1: CONTINUOUS GAUGE ORBIT & IDENTIFIABILITY GAP AUDIT ===", flush=True)

    # 1. Audit frozen SMFVI nuisance optimization checkpoints across all 3 confounding regimes
    regimes = ("independent", "partial", "strong")
    run_names = [
        "s00_baseline",
        "s01_conditioned",
        "s02_adversarial_w003",
        "s03_adversarial_w01",
        "s04_latent",
        "s05_conditioned_adversarial",
        "s06_conditioned_latent",
        "s07_full",
        "l1_kl0001_full",
        "l1_ortho001_full",
        "l1_promoted_full",
    ]
    rows = []
    eps_budget = 0.015  # 1.5% RMSE observational equivalence tube O_eps(theta)

    for regime in regimes:
        # Match exact data_seed=26092026 recorded in reports/nuisance_optimization/runs/*/result.json
        sample_res = json.loads((NUIS_RUNS / "s00_baseline" / regime / "result.json").read_text())
        data_seed = int(sample_res["data_seed"])
        data = make_synthetic_nuisance_data(confounding=regime, seed=data_seed)
        card = training_cardinalities(data)
        tr = np.flatnonzero(data.split == "train")
        va = np.flatnonzero(data.split == "validation")
        te = np.flatnonzero(data.split == "test")

        # Constrain observational equivalence on FULL observed support (train + validation = 432 spots, zero test leakage!)
        obs_idx = np.concatenate([tr, va])
        ob_coords = torch.from_numpy(data.coords[obs_idx])
        ob_cat = torch.from_numpy(mask_unseen_categories(data.categorical[obs_idx], card))
        ob_cont = torch.from_numpy(data.continuous[obs_idx])
        ob_obs = torch.from_numpy(data.observed[obs_idx])

        te_coords = torch.from_numpy(data.coords[te])
        te_cat = torch.from_numpy(mask_unseen_categories(data.categorical[te], card))
        te_cont = torch.from_numpy(data.continuous[te])
        te_obs = torch.from_numpy(data.observed[te])
        te_bio = torch.from_numpy(data.biological[te])

        for rname in run_names:
            rdir = NUIS_RUNS / rname / regime
            if not (rdir / "best.pt").exists():
                continue
            cfg = json.loads((rdir / "config.json").read_text())
            model = NuisanceAwareSpatialModel(
                output_dim=8,
                categorical_cardinalities=card,
                continuous_dim=4,
                variant=cfg["variant"],
                hidden_dim=int(cfg.get("hidden_dim", 96)),
                depth=int(cfg.get("depth", 3)),
                bio_dim=int(cfg.get("bio_dim", 16)),
                private_dim=int(cfg.get("private_dim", 4)),
                nuisance_dim=int(cfg.get("nuisance_dim", 8)),
                nuisance_embedding_dim=int(cfg.get("nuisance_embedding_dim", 16)),
                adversary_weight=float(cfg.get("adversary_weight", 0.1)),
            )
            ckpt = torch.load(rdir / "best.pt", map_location="cpu", weights_only=True)
            sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt
            model.load_state_dict(sd)
            model.eval()

            # A. Exact continuous gauge orbit (O(d_t) + continuous affine K)
            exact = audit_exact_continuous_gauge_orbit(
                model, te_coords, te_cat, te_cont, te_bio,
                n_orthogonal=96, n_affine=64, affine_scale=1.0, seed=42,
            )

            # B. General Alternating Ascent + Manifold Reprojection Delta_ID(theta; eps) on full train+val O_eps
            with torch.no_grad():
                te_obs_pred = model(te_coords, te_cat, te_cont, neutral_nuisance=False, sample=False).mean
                te_bio_pred = model(te_coords, te_cat, te_cont, neutral_nuisance=True, sample=False).mean
                obs_rmse_te = float((te_obs_pred - te_obs).square().mean().sqrt())
                bio_rmse_te = float((te_bio_pred - te_bio).square().mean().sqrt())

            gap = compute_identifiability_gap(
                model,
                obs_forward=lambda m: m(ob_coords, ob_cat, ob_cont, neutral_nuisance=False, sample=False).mean,
                bio_forward=lambda m: m(te_coords, te_cat, te_cont, neutral_nuisance=True, sample=False).mean,
                obs_target=ob_obs,
                bio_target=te_bio,
                eps=eps_budget, n_restarts=4, n_steps=120, lr=3e-4, seed=7,
            )

            rows.append({
                "family": "SMFVI",
                "model": rname,
                "variant": cfg["variant"],
                "regime": regime,
                "obs_rmse_test": obs_rmse_te,
                "bio_rmse_test": bio_rmse_te,
                "exact_max_obs_disc": exact.max_obs_discrepancy,
                "exact_orth_orbit_diam": exact.orthogonal_orbit_diameter,
                "exact_affine_orbit_diam": exact.affine_1sigma_diameter,
                "exact_bio_rmse_span": exact.neutral_bio_rmse_span,
                "bias_norm_Cb": exact.bias_norm_Cb,
                "delta_id_l2": gap.delta_id_l2,
                "delta_id_rmse": gap.delta_id_rmse,
                "delta_id_rel": gap.delta_id_rel,
                "obs_drift_val": gap.obs_pred_drift_rmse,
                "bio_rmse_worst_orbit": gap.bio_rmse_worst_orbit,
                "bio_rmse_best_orbit": gap.bio_rmse_best_orbit,
            })
            print(
                f"  [{regime:11s}] {rname:28s} | obs={obs_rmse_te:.4f} bio={bio_rmse_te:.4f} "
                f"| O(d) diam={exact.orthogonal_orbit_diameter:.4f} | Delta_ID={gap.delta_id_l2:.4f} (rel={gap.delta_id_rel:.3f})",
                flush=True,
            )

        # 2. Audit external probabilistic baselines (MultiVI/totalVI-style CondVAE and MEFISTO-style Spatial GP)
        for ext_kind, ext_label in (("cond_vae", "Ext_CondVAE_MultiVI"), ("mefisto", "Ext_MEFISTO_SpatialGP")):
            ext_m, tr_t, va_t, te_t = fit_external_baseline(ext_kind, data, seed=17)
            ext_m.eval()
            ob_x = torch.cat([tr_t[0], va_t[0]], dim=0)
            ob_c = torch.cat([tr_t[1], va_t[1]], dim=0)
            ob_k = torch.cat([tr_t[2], va_t[2]], dim=0)
            ob_y = torch.cat([tr_t[3], va_t[3]], dim=0)
            with torch.no_grad():
                te_obs_p = ext_m(te_t[0], te_t[1], te_t[2], neutral=False)[0]
                te_bio_p = ext_m(te_t[0], te_t[1], te_t[2], neutral=True)[0]
                obs_rmse_te = float((te_obs_p - te_t[3]).square().mean().sqrt())
                bio_rmse_te = float((te_bio_p - te_t[4]).square().mean().sqrt())
            gap = compute_identifiability_gap(
                ext_m,
                obs_forward=lambda m: m(ob_x, ob_c, ob_k, neutral=False)[0],
                bio_forward=lambda m: m(te_t[0], te_t[1], te_t[2], neutral=True)[0],
                obs_target=ob_y,
                bio_target=te_t[4],
                eps=eps_budget, n_restarts=4, n_steps=120, lr=3e-4, seed=7,
            )
            rows.append({
                "family": "External",
                "model": ext_label,
                "variant": ext_kind,
                "regime": regime,
                "obs_rmse_test": obs_rmse_te,
                "bio_rmse_test": bio_rmse_te,
                "exact_max_obs_disc": 0.0,
                "exact_orth_orbit_diam": float("nan"),
                "exact_affine_orbit_diam": float("nan"),
                "exact_bio_rmse_span": float("nan"),
                "bias_norm_Cb": float("nan"),
                "delta_id_l2": gap.delta_id_l2,
                "delta_id_rmse": gap.delta_id_rmse,
                "delta_id_rel": gap.delta_id_rel,
                "obs_drift_val": gap.obs_pred_drift_rmse,
                "bio_rmse_worst_orbit": gap.bio_rmse_worst_orbit,
                "bio_rmse_best_orbit": gap.bio_rmse_best_orbit,
            })
            print(
                f"  [{regime:11s}] {ext_label:28s} | obs={obs_rmse_te:.4f} bio={bio_rmse_te:.4f} "
                f"| Delta_ID={gap.delta_id_l2:.4f} (rel={gap.delta_id_rel:.3f})",
                flush=True,
            )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "phase1_gauge_audit_results.csv", index=False)

    # 3. Statistical correlation: Does Delta_ID predict biological RMSE degradation?
    # Compute biological degradation relative to baseline in each regime
    base_bio = df[df["model"] == "s00_baseline"].set_index("regime")["bio_rmse_test"].to_dict()
    df["bio_degradation_vs_baseline"] = df.apply(lambda r: r["bio_rmse_test"] - base_bio[r["regime"]], axis=1)
    df["orbit_bio_span"] = df["bio_rmse_worst_orbit"] - df["bio_rmse_best_orbit"]
    df.to_csv(OUT_DIR / "phase1_gauge_audit_results.csv", index=False)

    smfvi_df = df[df["family"] == "SMFVI"]
    rho_all, p_all = spearmanr(df["delta_id_l2"], df["bio_rmse_test"])
    rho_deg, p_deg = spearmanr(smfvi_df["delta_id_l2"], smfvi_df["bio_degradation_vs_baseline"])
    rho_span, p_span = spearmanr(df["delta_id_l2"], df["orbit_bio_span"])

    print("\n=== PHASE 1 CORRELATION TESTS (Delta_ID vs Biological Degradation & Instability) ===")
    print(f"All models (n={len(df)}):       Spearman(Delta_ID, bio_RMSE)        = {rho_all:+.4f} (p={p_all:.3e})")
    print(f"SMFVI variants (n={len(smfvi_df)}): Spearman(Delta_ID, bio_degradation) = {rho_deg:+.4f} (p={p_deg:.3e})")
    print(f"All models (n={len(df)}):       Spearman(Delta_ID, orbit_bio_span)  = {rho_span:+.4f} (p={p_span:.3e})")

    # 4. Heterogeneous Scaling Gauge Audit: Compare Delta_ID of Curated vs Heterogeneous Expanded Pools
    # Measure exact slide/platform intercept-gauge norm & Delta_ID on FullSMFVI30 checkpoints
    print("\n=== HETEROGENEOUS SCALING GAUGE AUDIT (Curated-62 vs Expanded-81 Local Checkpoints) ===", flush=True)
    scaling_audit_rows = []
    ckpt_groups = [
        ("Curated_62", BASELINE_REPO / "outputs/data_ablation_81/model_curated"),
        ("Expanded_52_plus_MERSCOPE", BASELINE_REPO / "outputs/data_ablation_81/confirm_52_plus_merscope"),
        ("Expanded_52_plus_MERSCOPE_Curio", BASELINE_REPO / "outputs/data_ablation_81/interaction_52_plus_merscope_curio"),
        ("Expanded_81_Uniform", BASELINE_REPO / "outputs/platform_aware_smfvi/sampling_comparison/model_81/uniform"),
        ("Expanded_81_Balanced", BASELINE_REPO / "outputs/platform_aware_smfvi/sampling_comparison/model_81/balanced"),
    ]
    for label, folder in ckpt_groups:
        if not folder.exists():
            continue
        for seed_dir in sorted(folder.glob("seed_*")):
            pt = seed_dir / "checkpoint_best.pt"
            if not pt.exists():
                continue
            sd = torch.load(pt, map_location="cpu", weights_only=True)
            # Extract unanchored slide-embedding & platform-embedding mean shift norms
            # By Subgroup G_shift (Theorem 1), any nonzero mean over training slide embeddings
            # E_k[s_k] or platform embeddings E_p[e_p] projects directly through decoder layer 0
            # into an unidentifiable offset when evaluated at unknown_slide = 0!
            s_emb = sd["slide_embedding.weight"][:-1]       # exclude unknown_slide padding row (0)
            p_emb = sd["platform_embedding.weight"][:-1]    # exclude unknown_platform padding row (0)
            W_dec = sd["decoder.backbone.fc_layers.Layer 0.0.weight"]  # (H, 16+8+8+16=48)
            # Decoder input layout: [z(16), u(8), slide(8), context(8), nuisance(4), platform(4)]
            W_slide = W_dec[:, 24:32]
            W_plat = W_dec[:, 44:48]
            slide_mean_shift = float(torch.linalg.norm(W_slide @ s_emb.mean(dim=0)))
            slide_disp_norm = float(torch.linalg.norm(s_emb @ W_slide.T, dim=-1).std())
            plat_mean_shift = float(torch.linalg.norm(W_plat @ p_emb.mean(dim=0)))
            plat_disp_norm = float(torch.linalg.norm(p_emb @ W_plat.T, dim=-1).std())
            # Also direct skip-connection weights in decoder.mean_head (512, 96+48=144): last 48 are direct skip!
            W_skip = sd["decoder.mean_head.weight"][:, 96:]
            skip_slide_shift = float(torch.linalg.norm(W_skip[:, 24:32] @ s_emb.mean(dim=0)))
            skip_plat_shift = float(torch.linalg.norm(W_skip[:, 44:48] @ p_emb.mean(dim=0)))
            skip_plat_spread = float(torch.linalg.norm(p_emb @ W_skip[:, 44:48].T, dim=-1).std())
            scaling_audit_rows.append({
                "pool": label,
                "seed": seed_dir.name,
                "n_train_slides": int(s_emb.shape[0]),
                "n_platforms": int(p_emb.shape[0]),
                "slide_gauge_shift_h0": slide_mean_shift,
                "plat_gauge_shift_h0": plat_mean_shift,
                "plat_dispersion_h0": plat_disp_norm,
                "skip_slide_output_shift": skip_slide_shift,
                "skip_plat_output_shift": skip_plat_shift,
                "skip_plat_output_spread": skip_plat_spread,
                "total_unanchored_gauge_norm": slide_mean_shift + plat_mean_shift + skip_slide_shift + skip_plat_shift,
            })

    sc_df = pd.DataFrame(scaling_audit_rows)
    if len(sc_df):
        sc_df.to_csv(OUT_DIR / "phase1_heterogeneous_gauge_audit.csv", index=False)
        print(sc_df.groupby("pool")[["n_train_slides", "n_platforms", "slide_gauge_shift_h0", "plat_gauge_shift_h0", "plat_dispersion_h0", "total_unanchored_gauge_norm"]].mean().to_string())

    # Save summary JSON
    summary = {
        "n_models_audited": int(len(df)),
        "eps_budget": eps_budget,
        "spearman_delta_id_vs_bio_rmse": {"rho": float(rho_all), "p": float(p_all)},
        "spearman_delta_id_vs_bio_degradation_smfvi": {"rho": float(rho_deg), "p": float(p_deg)},
        "spearman_delta_id_vs_orbit_span": {"rho": float(rho_span), "p": float(p_span)},
        "by_regime_mean": df.groupby(["family", "regime"])[["obs_rmse_test", "bio_rmse_test", "delta_id_l2", "orbit_bio_span"]].mean().reset_index().to_dict(orient="records"),
    }
    (OUT_DIR / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Quick diagnostic plot for Phase 1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    palette = {"independent": "#2563eb", "partial": "#f59e0b", "strong": "#dc2626"}
    markers = {"SMFVI": "o", "External": "D"}
    for ax_idx, (xcol, ycol, title) in enumerate([
        ("delta_id_l2", "bio_rmse_test", f"A. Identifiability Gap vs Bio RMSE\n(Spearman ρ={rho_all:+.2f}, p={p_all:.1e})"),
        ("delta_id_l2", "orbit_bio_span", f"B. Delta_ID vs Counterfactual Instability\n(Spearman ρ={rho_span:+.2f}, p={p_span:.1e})"),
        ("obs_rmse_test", "bio_rmse_test", "C. Confounding Paradox:\nBetter Observed Fit ≠ Lower Bio RMSE"),
    ]):
        ax = axes[ax_idx]
        for (fam, reg), sub in df.groupby(["family", "regime"]):
            ax.scatter(
                sub[xcol], sub[ycol],
                c=palette[reg], marker=markers[fam], s=60, alpha=0.88,
                edgecolor="black", linewidth=0.6, label=f"{fam} ({reg})",
            )
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.grid(alpha=0.3)
        if ax_idx == 2:
            ax.legend(fontsize=7.5, ncol=1, loc="best")
    fig.suptitle("Phase 1 Empirical Audit: Continuous Gauge Non-Identifiability Across SMFVI & External Baselines", fontweight="bold")
    fig.savefig(OUT_DIR / "fig_phase1_gauge_audit.png", dpi=180)
    plt.close(fig)
    print("DONE! Phase 1 outputs saved to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
