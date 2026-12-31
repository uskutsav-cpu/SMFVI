#!/usr/bin/env python3
"""Milestone 1 — Task 3: Untouched 12-Tissue Confirmatory Audit & Development-Fold Separation.

Separates architecture-tuning-touched tissues (`humantonsil`, `mousespleen` — where Fold 0 was
inspected during Phase 3 design) from the **12 strictly untouched real spatial multi-omics sections**:
  - 7 Untouched Spatial-CITE-seq sections: humanspleen, humanthymus, humanskin, humanGBM,
    mousecolon, mouseintestine, mousekidney
  - 4 Untouched DBiT-seq sections: dbit0702, dbit0713, dbit0719, dbit0725
  - 1 Untouched Spatial-Mux-seq section: GSE263333_E13 (E13 mouse embryo RNA + H3K4me3 + H3K27me3)

Also audits `humantonsil` and `mousespleen` split by Fold 0 (touched during design) vs. Folds 1–4
(never touched during tuning) to quantify tuning optimism transparently with exact paired t-tests,
Wilcoxon signed-rank tests, and 10,000-resample 95% bootstrap CIs.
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
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

from smfvi_ft.metrics import paired_t_ci

RES_REAL = PROJ_ROOT / "results" / "phase4" / "real_multiomics"
RES_GSE = PROJ_ROOT / "results" / "phase4" / "gse263333"
OUT_DIR = PROJ_ROOT / "results" / "m1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOUCHED_TISSUES = ("humantonsil", "mousespleen")
METRICS = [
    "rmse",
    "gene_r",
    "local_within_tile_r",
    "fine_gene_r",
    "fine_energy_ratio",
    "fine_h0_w1",
    "fine_h1_w1",
]
COMPARATORS = (
    "Original_SMFVI",
    "Ridge_Spatial_Paired",
    "SpatialGlue_DualAttn_GNN",
    "MEFISTO_SpatialGP",
    "MultiVI_CondVAE",
)


def paired_full_stats(
    diffs: np.ndarray, *, lower_is_better: bool, n_boot: int = 10_000, seed: int = 2026
) -> dict[str, float]:
    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    t_res = paired_t_ci(d)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    try:
        w_stat, w_p = wilcoxon(d)
        w_stat, w_p = float(w_stat), float(w_p)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    wins = int(np.sum(d < 0.0)) if lower_is_better else int(np.sum(d > 0.0))
    return {
        **t_res,
        "boot_ci95_low": float(np.quantile(boots, 0.025)),
        "boot_ci95_high": float(np.quantile(boots, 0.975)),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "wins": wins,
        "total": int(len(d)),
    }


def compute_cohort_tests(df_sec: pd.DataFrame) -> dict:
    out = {}
    for metric, low_better in (
        ("rmse", True),
        ("gene_r", False),
        ("local_within_tile_r", False),
        ("fine_gene_r", False),
        ("fine_h1_w1", True),
    ):
        piv = df_sec.pivot(index="tissue", columns="model", values=metric)
        for comp in COMPARATORS:
            if comp not in piv.columns:
                continue
            diffs = (piv["SMFVI_GF"] - piv[comp]).values
            out[f"{metric}__GF_minus_{comp}"] = paired_full_stats(diffs, lower_is_better=low_better)
    return out


def main() -> None:
    print("=== M1 TASK 3: UNTOUCHED 12-TISSUE CONFIRMATION AUDIT ===", flush=True)
    df13_sec = pd.read_csv(RES_REAL / "real_13sections_per_section.csv")
    df13_runs = pd.read_csv(RES_REAL / "real_13sections_all_runs.csv")
    df_gse_runs = pd.read_csv(RES_GSE / "gse263333_all_runs.csv")

    gse_sec = (
        df_gse_runs.groupby("model", as_index=False)[METRICS]
        .mean()
    )
    gse_sec.insert(0, "study", "Spatial-Mux-seq")
    gse_sec.insert(1, "tissue", "GSE263333_E13")

    df14 = pd.concat([df13_sec[["study", "tissue", "model"] + METRICS], gse_sec], ignore_index=True)
    df14["split_group"] = np.where(df14["tissue"].isin(TOUCHED_TISSUES), "touched_dev_2", "untouched_confirm_12")

    untouched12 = df14[df14["split_group"] == "untouched_confirm_12"].copy()
    untouched_highplex8 = untouched12[untouched12["study"] != "DBiT-seq"].copy()
    untouched_dbit4 = untouched12[untouched12["study"] == "DBiT-seq"].copy()
    touched2 = df14[df14["split_group"] == "touched_dev_2"].copy()

    assert untouched12["tissue"].nunique() == 12
    assert set(untouched12["tissue"]).isdisjoint(set(TOUCHED_TISSUES))
    assert untouched_highplex8["tissue"].nunique() == 8
    assert untouched_dbit4["tissue"].nunique() == 4
    assert touched2["tissue"].nunique() == 2

    # Save per-section annotated table
    untouched12.to_csv(OUT_DIR / "untouched_12tissue_per_section.csv", index=False)

    # Save stratified macro summaries
    summary_frames = []
    for cohort_name, cdf in (
        ("untouched_12_all", untouched12),
        ("untouched_8_highplex", untouched_highplex8),
        ("untouched_4_dbit", untouched_dbit4),
        ("touched_2_dev", touched2),
        ("full_14_all", df14),
    ):
        s = cdf.groupby("model", as_index=False)[METRICS].mean()
        s.insert(0, "cohort", cohort_name)
        s.insert(1, "n_sections", int(cdf["tissue"].nunique()))
        summary_frames.append(s)

    summary_df = pd.concat(summary_frames, ignore_index=True)
    summary_df.to_csv(OUT_DIR / "untouched_12tissue_summary.csv", index=False)

    # Analyze Touched 2 tissues: Fold 0 (touched) vs Folds 1-4 (untouched held-out folds)
    t2_runs = df13_runs[df13_runs["tissue"].isin(TOUCHED_TISSUES)].copy()
    t2_runs["fold_group"] = np.where(t2_runs["fold"] == 0, "fold0_touched", "folds1to4_untouched")
    t2_fold_tbl = (
        t2_runs.groupby(["tissue", "fold_group", "model"], as_index=False)[
            ["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio"]
        ]
        .mean()
    )
    t2_fold_macro = (
        t2_fold_tbl.groupby(["fold_group", "model"], as_index=False)[
            ["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio"]
        ]
        .mean()
    )
    t2_fold_macro.insert(0, "tissue", "MACRO_2_TOUCHED")
    t2_out = pd.concat([t2_fold_tbl, t2_fold_macro], ignore_index=True)
    t2_out.to_csv(OUT_DIR / "touched_fold0_vs_folds1to4.csv", index=False)

    # Compute paired tests across untouched_12, untouched_8_highplex, and full_14
    all_tests = {
        "touched_tissues_excluded": list(TOUCHED_TISSUES),
        "untouched_12_tissues": sorted(untouched12["tissue"].unique().tolist()),
        "untouched_12_all": compute_cohort_tests(untouched12),
        "untouched_8_highplex": compute_cohort_tests(untouched_highplex8),
        "full_14_all": compute_cohort_tests(df14),
    }
    (OUT_DIR / "untouched_12tissue_paired_tests.json").write_text(
        json.dumps(all_tests, indent=2), encoding="utf-8"
    )

    print("\n--- STRICTLY UNTOUCHED 12-SECTION CONFIRMATORY SUMMARY ---")
    print(
        untouched12.groupby("model")[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio"]]
        .mean()
        .sort_values("rmse")
        .to_string()
    )
    print("\n--- UNTOUCHED 12-SECTION PAIRED TESTS (SMFVI_GF vs Comparators) ---")
    u12 = all_tests["untouched_12_all"]
    for comp in COMPARATORS:
        tr = u12[f"rmse__GF_minus_{comp}"]
        tg = u12[f"gene_r__GF_minus_{comp}"]
        print(
            f"  vs {comp:25s} | dRMSE={tr['mean']:+.4f} 95%CI=[{tr['boot_ci95_low']:+.4f},{tr['boot_ci95_high']:+.4f}] "
            f"(t p={tr['p_value']:.2e}, W p={tr['wilcoxon_p']:.2e}, wins={tr['wins']}/12) "
            f"| dR={tg['mean']:+.4f} (wins={tg['wins']}/12, p={tg['p_value']:.2e})"
        )
    print("\n--- TOUCHED 2 SECTIONS: FOLD 0 (TOUCHED) vs FOLDS 1-4 (UNTOUCHED) ---")
    print(t2_fold_macro.sort_values(["fold_group", "rmse"]).to_string(index=False))
    print("DONE! Saved Untouched 12-Tissue audit to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
