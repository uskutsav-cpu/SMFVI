#!/usr/bin/env python3
"""Harmonize Two-Regime Confounding labels so `SMFVI_GF_Full` is the EXACT SAME canonical
architecture (`rank=0`) across BOTH Regime A (Linear) and Regime B (Nonlinear/Multiplicative),
`SMFVI_GF_PointwiseC2NL_R6` is the exact same Theorem NL-5 rank-6 separable head across BOTH
regimes, and Regime B ablations (`Ablation_GF_NoZeroMeanAnchor`, `Ablation_GF_NoHSIC`) match
the canonical `SMFVI_GF_Full` apples-to-apples."""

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
from pathlib import Path

import pandas as pd

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

import m1_two_regime_confounding as trc

OUT_DIR = PROJ_ROOT / "results" / "m1"


def _run_canonical_ablations_job(args: tuple[int, int, str]) -> list[dict]:
    w_idx, world, regime = args
    data = trc.make_nonlinear_synthetic_nuisance_data(confounding=regime, seed=world)
    card, c_mu, c_sd, tr, va, te = trc.make_splits(data)
    rows = []
    for seed in trc.SEEDS:
        do_did = (w_idx == 0)
        for label, zma, hw, cw in (
            ("Ablation_GF_NoZeroMeanAnchor", False, 0.05, 0.03),
            ("Ablation_GF_NoHSIC", True, 0.0, 0.0),
        ):
            op, bp, did = trc._train_smfvi_gf(
                card, c_mu, c_sd, tr, va, te, seed, do_did,
                zero_mean_anchor=zma, hsic_w=hw, cross_cov_w=cw,
                nonlinear_interaction_rank=0,
            )
            rows.append({
                "dgp_regime": "RegimeB_Nonlinear_Multiplicative",
                "world": world, "regime": regime, "seed": seed,
                "model": label, **trc.eval_predictions(op, bp, te), "delta_id_l2": did,
            })
    return rows


def main() -> None:
    print("=== HARMONIZING TWO-REGIME CONFOUNDING LABELS & CANONICAL REGIME-B ABLATIONS ===", flush=True)
    df = pd.read_csv(OUT_DIR / "two_regime_confounding_all_runs.csv")

    # 1. Regime A: rename SMFVI_GF_PointwiseC2NL -> SMFVI_GF_PointwiseC2NL_R6
    mask_a = df["dgp_regime"] == "RegimeA_Linear_Original"
    df.loc[mask_a & (df["model"] == "SMFVI_GF_PointwiseC2NL"), "model"] = "SMFVI_GF_PointwiseC2NL_R6"

    # 2. Regime B: harmonize canonical rank=0 as `SMFVI_GF_Full` and rank=6 as `SMFVI_GF_PointwiseC2NL_R6`
    mask_b = df["dgp_regime"] == "RegimeB_Nonlinear_Multiplicative"
    # Drop old rank=6 ablations so we replace with exact canonical rank=0 ablations
    df = df[~(mask_b & df["model"].isin(["Ablation_GF_NoZeroMeanAnchor", "Ablation_GF_NoHSIC"]))].copy()
    mask_b = df["dgp_regime"] == "RegimeB_Nonlinear_Multiplicative"
    df.loc[mask_b & (df["model"] == "SMFVI_GF_Full"), "model"] = "SMFVI_GF_PointwiseC2NL_R6"
    df.loc[mask_b & (df["model"] == "Ablation_GF_NoPointwiseC2NL"), "model"] = "SMFVI_GF_Full"

    # 3. Compute canonical rank=0 ablations on Regime B (fast: 2 models x 9 jobs across 4 workers)
    jobs = [(w_idx, w, reg) for w_idx, w in enumerate(trc.WORLDS) for reg in trc.REGIMES]
    ab_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=trc._worker_init) as ex:
        for res in ex.map(_run_canonical_ablations_job, jobs):
            ab_rows.extend(res)

    df = pd.concat([df, pd.DataFrame(ab_rows)], ignore_index=True)
    df.to_csv(OUT_DIR / "two_regime_confounding_all_runs.csv", index=False)

    summary = (
        df.groupby(["dgp_regime", "model"])[
            ["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]
        ]
        .agg(["mean", "std"])
    )
    summary.to_csv(OUT_DIR / "two_regime_confounding_summary.csv")

    # Recompute exact paired tests against canonical `SMFVI_GF_Full` in BOTH regimes
    comps = (
        "Original_SMFVI_Baseline", "Nuisance_SMFVI_DoubleZero", "Nuisance_SMFVI_PostHocAvg",
        "Ext_MEFISTO_SpatialGP", "Ext_CondVAE_MultiVI", "Ridge_Spatial_Nuisance",
        "Ablation_GF_NoZeroMeanAnchor", "Ablation_GF_NoHSIC", "SMFVI_GF_PointwiseC2NL_R6",
    )
    tests = {}
    for dgp_name in ("RegimeA_Linear_Original", "RegimeB_Nonlinear_Multiplicative"):
        sub = df[df["dgp_regime"] == dgp_name]
        piv_obs = sub.pivot_table(index=["world", "regime", "seed"], columns="model", values="obs_rmse")
        piv_bio = sub.pivot_table(index=["world", "regime", "seed"], columns="model", values="bio_rmse")
        piv_lvl = sub.pivot_table(index=["world", "regime", "seed"], columns="model", values="bio_level_mse")
        piv_did = sub.dropna(subset=["delta_id_l2"]).pivot_table(index=["world", "regime", "seed"], columns="model", values="delta_id_l2")
        reg_tests = {}
        for comp in comps:
            if comp not in piv_bio.columns:
                continue
            reg_tests[f"obs_rmse_GF_minus_{comp}"] = trc.paired_full_stats((piv_obs["SMFVI_GF_Full"] - piv_obs[comp]).values)
            reg_tests[f"bio_rmse_GF_minus_{comp}"] = trc.paired_full_stats((piv_bio["SMFVI_GF_Full"] - piv_bio[comp]).values)
            reg_tests[f"bio_level_mse_GF_minus_{comp}"] = trc.paired_full_stats((piv_lvl["SMFVI_GF_Full"] - piv_lvl[comp]).values)
            if comp in piv_did.columns:
                reg_tests[f"delta_id_GF_minus_{comp}"] = trc.paired_full_stats((piv_did["SMFVI_GF_Full"] - piv_did[comp]).values)
                reg_tests[f"delta_id_rel_reduction_vs_{comp}"] = 1.0 - float(
                    piv_did["SMFVI_GF_Full"].mean() / max(float(piv_did[comp].mean()), 1e-8)
                )
        tests[dgp_name] = reg_tests

    (OUT_DIR / "two_regime_confounding_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")
    print("\n=== HARMONIZED REGIME B (NONLINEAR & MULTIPLICATIVE) SUMMARY ===")
    print(
        df[df["dgp_regime"] == "RegimeB_Nonlinear_Multiplicative"]
        .groupby("model")[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r", "delta_id_l2"]]
        .mean()
        .sort_values("bio_rmse")
        .to_string()
    )
    print("\nKey Regime B Paired Contrasts (Canonical SMFVI_GF_Full minus comparator):")
    for comp in ("Ridge_Spatial_Nuisance", "Original_SMFVI_Baseline", "Nuisance_SMFVI_DoubleZero", "Nuisance_SMFVI_PostHocAvg", "Ext_MEFISTO_SpatialGP", "Ablation_GF_NoZeroMeanAnchor", "Ablation_GF_NoHSIC"):
        tb = tests["RegimeB_Nonlinear_Multiplicative"][f"bio_rmse_GF_minus_{comp}"]
        to = tests["RegimeB_Nonlinear_Multiplicative"][f"obs_rmse_GF_minus_{comp}"]
        print(
            f"  vs {comp:28s} | dObs={to['mean']:+.4f} (p={to['p_value']:.2e}, wins={to['win_count']}/45) "
            f"| dBio={tb['mean']:+.4f} 95%CI=[{tb['boot_ci95_low']:+.4f},{tb['boot_ci95_high']:+.4f}] (p={tb['p_value']:.2e}, wins={tb['win_count']}/45)",
            flush=True,
        )
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()
