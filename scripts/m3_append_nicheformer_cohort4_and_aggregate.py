#!/usr/bin/env python3
"""Milestone 3 — Final Aggregation, Nicheformer Cohort-4 Integration, Paired Statistical Tests,
Master Field-Wide Blind-Spot Matrix, and Official Provenance Manifest Generation.

Run after `m3_nicheformer_audit.py`, `m3_cohort4_groundtruth_gauge_audit.py`, and
`m3_real_cohorts_audit.py` finish.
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

from dataclasses import asdict
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
if "smfvi" not in sys.modules:
    _pkg = types.ModuleType("smfvi")
    _pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
    sys.modules["smfvi"] = _pkg

from smfvi.nuisance_synthetic import make_synthetic_nuisance_data
from m1_two_regime_confounding import make_nonlinear_synthetic_nuisance_data
from m3_cohort4_groundtruth_gauge_audit import (
    CONFOUNDINGS,
    EPS_BUDGET,
    PARADIGM_MAP,
    SEEDS,
    WORLD_SEED,
    build_tech_matrix,
)
from smfvi_ft.blackbox_audit import audit_blackbox_embeddings_counterfactual_gauge
from smfvi_ft.provenance import run_m3_official_external_provenance_audit

OUT_DIR = PROJ_ROOT / "results" / "m3"
NF_CACHE = OUT_DIR / "nicheformer_cache"


def _paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    if n <= 1:
        m = float(np.mean(diff)) if n == 1 else float("nan")
        return m, m
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def append_nicheformer_to_cohort4() -> pd.DataFrame:
    c4_path = OUT_DIR / "m3_cohort4_groundtruth_gauge_all_runs.csv"
    df = pd.read_csv(c4_path)
    nf_p = NF_CACHE / "cohort4_synthetic_nicheformer.npz"
    if "Nicheformer" not in set(df["model"].unique()) and nf_p.exists():
        print("[M3 Agg] Appending official pretrained Nicheformer onto Cohort 4...", flush=True)
        nf = np.load(nf_p, allow_pickle=True)
        extra = []
        for reg_name, dgp_fn in (
            ("RegimeA_Linear", make_synthetic_nuisance_data),
            ("RegimeB_Nonlinear", make_nonlinear_synthetic_nuisance_data),
        ):
            for conf in CONFOUNDINGS:
                cohort_lbl = f"Cohort4_{reg_name}_{conf}"
                d = dgp_fn(confounding=conf, seed=WORLD_SEED)
                tr_m = d.split == "train"
                tech_mat = build_tech_matrix(d, tr_m)
                y_obs = d.observed.astype(np.float32)
                y_bio = d.biological.astype(np.float32)

                sel_idx = nf[f"{reg_name}__{conf}__idx"]
                emb_nf = nf[f"{reg_name}__{conf}__emb"]
                sub_split = d.split[sel_idx]
                s_tr = sub_split == "train"
                s_va = sub_split == "validation"
                s_te = sub_split == "test"

                # Train-only 32-PC projection on Nicheformer's 512-dim pretrained embeddings
                mu_e = emb_nf[s_tr].mean(0, keepdims=True)
                _, _, Vt_e = np.linalg.svd(emb_nf[s_tr] - mu_e, full_matrices=False)
                k_pc = min(32, Vt_e.shape[0])
                z_nf = ((emb_nf - mu_e) @ Vt_e[:k_pc].T).astype(np.float32)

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
                    )
                    r = asdict(res)
                    r["dgp_regime"] = reg_name
                    r["confounding"] = conf
                    extra.append(r)
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
        df.to_csv(c4_path, index=False)

    # Recompute Cohort 4 summary & stats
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

    stats = {}
    for reg in ("RegimeA_Linear", "RegimeB_Nonlinear", "ALL"):
        sub_df = df if reg == "ALL" else df[df["dgp_regime"] == reg]
        rho, p_rho = spearmanr(sub_df["delta_id_l2"], sub_df["bio_rmse_raw"])
        pr, p_pr = pearsonr(sub_df["delta_id_l2"], sub_df["bio_rmse_raw"])
        ext = sub_df[~sub_df["model"].isin(["SMFVI_GF", "Original_SMFVI"])]
        diff_did = ext["rescued_delta_id_l2"].values - ext["delta_id_l2"].values
        diff_bio = ext["bio_rmse_rescued"].values - ext["bio_rmse_raw"].values
        _, wp_did = wilcoxon(diff_did)
        _, wp_bio = wilcoxon(diff_bio)
        lo_did, hi_did = _paired_bootstrap_ci(diff_did)
        lo_bio, hi_bio = _paired_bootstrap_ci(diff_bio)
        stats[reg] = {
            "n_runs": int(len(sub_df)),
            "spearman_delta_id_vs_bio_rmse": float(rho),
            "spearman_p": float(p_rho),
            "pearson_delta_id_vs_bio_rmse": float(pr),
            "pearson_p": float(p_pr),
            "ext_unanchored_mean_delta_id_raw": float(ext["delta_id_l2"].mean()),
            "ext_unanchored_mean_delta_id_rescued": float(ext["rescued_delta_id_l2"].mean()),
            "ext_delta_id_rescue_mean_delta": float(diff_did.mean()),
            "ext_delta_id_rescue_ci95": [lo_did, hi_did],
            "ext_delta_id_rescue_wilcoxon_p": float(wp_did),
            "ext_mean_bio_rmse_raw": float(ext["bio_rmse_raw"].mean()),
            "ext_mean_bio_rmse_rescued": float(ext["bio_rmse_rescued"].mean()),
            "ext_bio_rmse_rescue_delta": float(diff_bio.mean()),
            "ext_bio_rmse_rescue_ci95": [lo_bio, hi_bio],
            "ext_bio_rmse_rescue_wilcoxon_p": float(wp_bio),
        }
    (OUT_DIR / "m3_cohort4_stats.json").write_text(json.dumps(stats, indent=2))
    return df


def main():
    df_c4 = append_nicheformer_to_cohort4()
    df_real_g = pd.read_csv(OUT_DIR / "m3_real_cohorts_delta_id_all_runs.csv")
    df_topo = pd.read_csv(OUT_DIR / "m3_topology_collapse_census_all_runs.csv")

    # Tag cohort families clearly
    df_c4_tag = df_c4.copy()
    df_c4_tag["cohort_group"] = "Cohort4_GroundTruth_Confounding"
    df_real_tag = df_real_g.copy()
    df_real_tag["cohort_group"] = df_real_tag["cohort"].map(
        lambda c: "Cohort1_SpatialMux" if "GSE263333" in c
        else ("Cohort3_Clinical_Replicates" if ("Osteo" in c or "dbit" in c) else "Cohort2_HumanCITE")
    )

    common_cols = [
        "cohort_group", "cohort", "paradigm", "model", "seed", "eps_budget",
        "obs_rmse_val", "obs_rmse_test", "delta_id_l2", "delta_id_rmse", "delta_id_rel",
        "obs_pred_drift_rmse", "lipschitz_amplification_ratio",
        "rescued_delta_id_l2", "rescued_delta_id_rmse", "rescued_lipschitz_ratio",
        "delta_id_rescue_reduction_pct", "condition_orbit_l2", "condition_orbit_rmse",
    ]
    df_all_g = pd.concat([df_real_tag[common_cols], df_c4_tag[common_cols]], ignore_index=True)
    df_all_g.to_csv(OUT_DIR / "m3_blackbox_delta_id_all_runs.csv", index=False)

    g_summary = (
        df_all_g.groupby(["paradigm", "model"], as_index=False)[[
            "delta_id_l2", "delta_id_rmse", "lipschitz_amplification_ratio",
            "rescued_delta_id_l2", "rescued_delta_id_rmse", "rescued_lipschitz_ratio",
            "delta_id_rescue_reduction_pct", "condition_orbit_l2",
        ]]
        .mean()
        .sort_values("delta_id_rmse")
    )
    g_summary.to_csv(OUT_DIR / "m3_blackbox_delta_id_summary.csv", index=False)

    # Canonical C2-NL rescue summary table (by cohort_group & model)
    rescue_tbl = (
        df_all_g.groupby(["cohort_group", "paradigm", "model"], as_index=False)[[
            "delta_id_l2", "rescued_delta_id_l2", "delta_id_rmse", "rescued_delta_id_rmse",
            "lipschitz_amplification_ratio", "rescued_lipschitz_ratio", "delta_id_rescue_reduction_pct",
        ]]
        .mean()
    )
    rescue_tbl.to_csv(OUT_DIR / "m3_canonical_c2nl_rescue_audit.csv", index=False)

    # Finest-scale multi-scale topological collapse census summary
    finest_scale = df_topo.groupby("cohort")["sigma_um"].transform("min")
    df_topo_fine = df_topo[df_topo["sigma_um"] == finest_scale].copy()
    t_summary = (
        df_topo_fine.groupby(["paradigm", "model"], as_index=False)[[
            "global_rmse", "global_gene_r", "local_within_tile_r",
            "coarse_gene_r", "fine_gene_r", "fine_energy_ratio",
            "fine_energy_loss_pct", "fine_energy_log2_err",
            "h0_wasserstein", "h1_wasserstein", "betti1_l1_gap", "ds_mae",
        ]]
        .mean()
        .sort_values("fine_gene_r", ascending=False)
    )
    t_summary.to_csv(OUT_DIR / "m3_topology_collapse_census_summary.csv", index=False)

    # Master Field-Wide Blind-Spot Matrix (joining real-cohort Delta_ID + all-cohort Delta_ID + finest-scale Topology)
    real_g_agg = (
        df_real_tag.groupby(["paradigm", "model"], as_index=False)[[
            "delta_id_l2", "delta_id_rmse", "lipschitz_amplification_ratio",
            "rescued_delta_id_l2", "rescued_delta_id_rmse", "rescued_lipschitz_ratio",
            "delta_id_rescue_reduction_pct",
        ]]
        .mean()
    )
    master = pd.merge(real_g_agg, t_summary, on=["paradigm", "model"], how="outer")
    master = master.sort_values(["delta_id_rmse", "fine_gene_r"], ascending=[True, False])
    master.to_csv(OUT_DIR / "m3_field_blindspot_master_matrix.csv", index=False)

    # Rigorous Paired Statistical Tests across ALL published paradigms
    tests: dict[str, object] = {}

    # 1. SMFVI_GF vs each published external paradigm on black-box Delta_ID_rmse (paired on shared cohort x seed!)
    gf_g = df_all_g[df_all_g["model"] == "SMFVI_GF"].set_index(["cohort", "seed"])
    delta_id_contrasts = {}
    for comp in sorted(set(df_all_g["model"].unique()) - {"SMFVI_GF"}):
        c_g = df_all_g[df_all_g["model"] == comp].set_index(["cohort", "seed"])
        common = gf_g.index.intersection(c_g.index)
        if len(common) >= 3:
            diff = (gf_g.loc[common, "delta_id_rmse"] - c_g.loc[common, "delta_id_rmse"]).values
            t_stat, p_val = ttest_rel(gf_g.loc[common, "delta_id_rmse"].values, c_g.loc[common, "delta_id_rmse"].values)
            _, w_p = wilcoxon(diff) if np.any(diff != 0) else (0.0, 1.0)
            lo, hi = _paired_bootstrap_ci(diff)
            rel_red = float((c_g.loc[common, "delta_id_rmse"].mean() - gf_g.loc[common, "delta_id_rmse"].mean()) / max(c_g.loc[common, "delta_id_rmse"].mean(), 1e-12))
            delta_id_contrasts[f"SMFVI_GF_vs_{comp}"] = {
                "n_paired": int(len(common)),
                "gf_mean_delta_id_rmse": float(gf_g.loc[common, "delta_id_rmse"].mean()),
                "comp_mean_delta_id_rmse": float(c_g.loc[common, "delta_id_rmse"].mean()),
                "mean_diff": float(diff.mean()),
                "rel_reduction_pct": float(100.0 * rel_red),
                "boot_ci95": [lo, hi],
                "wins": int(np.sum(diff < 0)),
                "t_p": float(p_val),
                "wilcoxon_p": float(w_p),
            }
    tests["delta_id_rmse_paired_contrasts"] = delta_id_contrasts

    # 2. Canonical C2-NL Post-Hoc Rescue across ALL unanchored external runs (Lean Theorem BB-3 empirical verification)
    ext_all = df_all_g[~df_all_g["model"].isin(["SMFVI_GF", "Original_SMFVI"])]
    d_res = (ext_all["rescued_delta_id_rmse"] - ext_all["delta_id_rmse"]).values
    _, wp_res = wilcoxon(d_res)
    lo_r, hi_r = _paired_bootstrap_ci(d_res)
    tests["canonical_c2nl_universal_rescue"] = {
        "n_unanchored_external_runs": int(len(ext_all)),
        "mean_raw_delta_id_rmse": float(ext_all["delta_id_rmse"].mean()),
        "mean_rescued_delta_id_rmse": float(ext_all["rescued_delta_id_rmse"].mean()),
        "mean_raw_lipschitz_ratio": float(ext_all["lipschitz_amplification_ratio"].mean()),
        "mean_rescued_lipschitz_ratio": float(ext_all["rescued_lipschitz_ratio"].mean()),
        "mean_reduction_pct": float(ext_all["delta_id_rescue_reduction_pct"].mean()),
        "fraction_within_1p2x_lipschitz_floor_after_rescue": float(np.mean(ext_all["rescued_lipschitz_ratio"] <= 1.25)),
        "boot_ci95_delta_rmse": [lo_r, hi_r],
        "wilcoxon_p": float(wp_res),
    }

    # 3. Multi-Scale Topological Collapse Census Paired Contrasts (`SMFVI_GF` vs each official published model on fine_gene_r & RMSE!)
    gf_t = df_topo_fine[df_topo_fine["model"] == "SMFVI_GF"].set_index(["cohort", "fold", "seed"])
    topo_contrasts = {}
    for comp in sorted(set(df_topo_fine["model"].unique()) - {"SMFVI_GF"}):
        c_t = df_topo_fine[df_topo_fine["model"] == comp].set_index(["cohort", "fold", "seed"])
        common = gf_t.index.intersection(c_t.index)
        if len(common) >= 3:
            d_fr = (gf_t.loc[common, "fine_gene_r"] - c_t.loc[common, "fine_gene_r"]).values
            d_rmse = (gf_t.loc[common, "global_rmse"] - c_t.loc[common, "global_rmse"]).values
            d_h1 = (gf_t.loc[common, "h1_wasserstein"] - c_t.loc[common, "h1_wasserstein"]).values
            _, wp_fr = wilcoxon(d_fr) if np.any(d_fr != 0) else (0.0, 1.0)
            _, wp_rmse = wilcoxon(d_rmse) if np.any(d_rmse != 0) else (0.0, 1.0)
            _, wp_h1 = wilcoxon(d_h1) if np.any(d_h1 != 0) else (0.0, 1.0)
            topo_contrasts[f"SMFVI_GF_vs_{comp}"] = {
                "n_paired": int(len(common)),
                "gf_fine_r": float(gf_t.loc[common, "fine_gene_r"].mean()),
                "comp_fine_r": float(c_t.loc[common, "fine_gene_r"].mean()),
                "fine_r_delta": float(d_fr.mean()),
                "fine_r_wins": int(np.sum(d_fr > 0)),
                "fine_r_wilcoxon_p": float(wp_fr),
                "gf_rmse": float(gf_t.loc[common, "global_rmse"].mean()),
                "comp_rmse": float(c_t.loc[common, "global_rmse"].mean()),
                "rmse_delta": float(d_rmse.mean()),
                "rmse_wins": int(np.sum(d_rmse < 0)),
                "rmse_wilcoxon_p": float(wp_rmse),
                "gf_h1_w1": float(gf_t.loc[common, "h1_wasserstein"].mean()),
                "comp_h1_w1": float(c_t.loc[common, "h1_wasserstein"].mean()),
                "h1_delta": float(d_h1.mean()),
                "h1_wilcoxon_p": float(wp_h1),
            }
    tests["topology_census_paired_contrasts"] = topo_contrasts

    # 4. Blindness of Global RMSE to Fine-Scale Topological Collapse across published models
    rho_rmse_h1, p_rmse_h1 = spearmanr(df_topo_fine["global_rmse"], df_topo_fine["h1_wasserstein"])
    rho_rmse_rho, p_rmse_rho = spearmanr(df_topo_fine["global_rmse"], df_topo_fine["fine_energy_ratio"])
    tests["global_rmse_vs_fine_topology_decoupling"] = {
        "n_obs": int(len(df_topo_fine)),
        "spearman_rmse_vs_h1_w1": float(rho_rmse_h1),
        "p_rmse_vs_h1_w1": float(p_rmse_h1),
        "spearman_rmse_vs_rho_fine": float(rho_rmse_rho),
        "p_rmse_vs_rho_fine": float(p_rmse_rho),
    }

    tests["cohort4_groundtruth_validation"] = json.loads((OUT_DIR / "m3_cohort4_stats.json").read_text())
    (OUT_DIR / "m3_paradigm_blindspot_tests.json").write_text(json.dumps(tests, indent=2))

    # 5. Official M3 Provenance Manifest + non-breaking companion entry in baseline_provenance_audit.json
    m3_prov = run_m3_official_external_provenance_audit(PROJ_ROOT)
    (OUT_DIR / "m3_official_provenance_manifest.json").write_text(json.dumps(m3_prov, indent=2))
    pd.DataFrame([
        {
            "model_id": m["model_id"],
            "paradigm": m["paradigm"],
            "provenance_tier": m["provenance_tier"],
            "repository_or_package": m["repository_or_package"],
            "git_sha_or_version": m["git_sha_or_version"],
            "implementation": m["implementation"],
            "source_or_weights_sha256_16": str(m["source_or_weights_sha256"])[:16],
            "verified_runtime_artifacts": m["verified_runtime_artifacts"],
        }
        for m in m3_prov["official_models"]
    ]).to_csv(OUT_DIR / "m3_official_provenance_table.csv", index=False)

    # Also attach `m3_official_external_audit` cleanly into `results/m1/baseline_provenance_audit.json`
    # without modifying ANY M1 `summary` or `records` fields!
    m1_prov_path = PROJ_ROOT / "results" / "m1" / "baseline_provenance_audit.json"
    if m1_prov_path.exists():
        m1_prov_data = json.loads(m1_prov_path.read_text())
        m1_prov_data["m3_official_external_audit"] = m3_prov
        m1_prov_path.write_text(json.dumps(m1_prov_data, indent=2))

    print("=== M3 MASTER FIELD-WIDE BLIND-SPOT MATRIX ===")
    print(master[["paradigm", "model", "delta_id_rmse", "rescued_delta_id_rmse", "global_rmse", "fine_gene_r", "fine_energy_ratio", "h1_wasserstein"]].to_string(index=False))
    print("\n=== M3 UNIVERSAL RESCUE & VALIDATION STATS ===")
    print(json.dumps({
        "canonical_c2nl_universal_rescue": tests["canonical_c2nl_universal_rescue"],
        "cohort4_ALL": tests["cohort4_groundtruth_validation"]["ALL"],
        "cohort4_RegimeB": tests["cohort4_groundtruth_validation"]["RegimeB_Nonlinear"],
    }, indent=2))


if __name__ == "__main__":
    main()
