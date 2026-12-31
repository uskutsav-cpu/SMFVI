#!/usr/bin/env python3
"""Refresh ONLY the `SMFVI_GF` rows on GSE263333 (Spatial-Mux-seq, 5 folds x 5 seeds)
using the upgraded Unified Zero-Mean Coupled-Diffusion PoE `SMFVIGF_Paired`, preserving
all 5 already-verified baseline models verbatim from `gse263333_all_runs.csv`!"""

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

import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

import phase4_gse263333_benchmark as g3
from smfvi_ft.metrics import paired_t_ci, safe_pearson

OUT_DIR = PROJ_ROOT / "results" / "phase4" / "gse263333"


def train_upgraded_smfvi_gf_mux(fd: dict, seed: int, epochs: int = 110) -> np.ndarray:
    return g3.train_smfvi_gf_mux(fd, seed=seed, epochs=epochs)


def main():
    torch.set_num_threads(1)
    print("=== REFRESHING GSE263333 SMFVI_GF WITH UNIFIED COUPLED-DIFFUSION PoE ===", flush=True)
    data = dict(np.load(g3.COMPACT_NPZ, allow_pickle=True))
    base_df = pd.read_csv(OUT_DIR / "gse263333_all_runs.csv")
    base_df = base_df[base_df["model"] != "SMFVI_GF"].copy()

    gf_rows = []
    oof_truth: dict[str, np.ndarray] = {}
    oof_gf: dict[str, np.ndarray] = {}

    for fold in range(5):
        fd = g3.prepare_mux_fold(data, fold)
        va = fd["va_idx"]
        for seed in g3.SEEDS:
            do_ph = (seed in (7, 17, 29))
            p_gf = train_upgraded_smfvi_gf_mux(fd, seed=seed, epochs=110)
            gf_rows.append({"fold": fold, "seed": seed, "model": "SMFVI_GF", **g3.score_mux(fd, p_gf, compute_ph=do_ph)})
            if seed == 17:
                for gi, gname in enumerate(fd["gene_names"]):
                    if gname not in oof_truth:
                        oof_truth[gname] = np.full(2500, np.nan, dtype=np.float32)
                        oof_gf[gname] = np.full(2500, np.nan, dtype=np.float32)
                    oof_truth[gname][va] = fd["y_va_raw"][:, gi]
                    oof_gf[gname][va] = p_gf[:, gi]
        print(f"  Refreshed fold {fold}/4", flush=True)

    df = pd.concat([base_df, pd.DataFrame(gf_rows)], ignore_index=True)
    df.to_csv(OUT_DIR / "gse263333_all_runs.csv", index=False)
    summ = df.groupby("model")[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio", "fine_h0_w1", "fine_h1_w1"]].agg(["mean", "std"])
    summ.to_csv(OUT_DIR / "gse263333_summary.csv")
    print("\n=== UPDATED GSE263333 SPATIAL-MUX-SEQ SUMMARY (5 Folds x 5 Seeds) ===")
    print(df.groupby("model")[["rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "fine_energy_ratio", "fine_h0_w1", "fine_h1_w1"]].mean().to_string())

    piv_rmse = df.pivot(index=["fold", "seed"], columns="model", values="rmse")
    piv_r = df.pivot(index=["fold", "seed"], columns="model", values="gene_r")
    piv_loc = df.pivot(index=["fold", "seed"], columns="model", values="local_within_tile_r")
    piv_h1 = df.dropna(subset=["fine_h1_w1"]).pivot(index=["fold", "seed"], columns="model", values="fine_h1_w1")
    tests = {}
    for comp in ("Original_SMFVI", "Ridge_Spatial_Paired", "SpatialGlue_DualAttn_GNN", "MEFISTO_SpatialGP", "MultiVI_CondVAE"):
        tests[f"rmse_GF_minus_{comp}"] = paired_t_ci((piv_rmse["SMFVI_GF"] - piv_rmse[comp]).values)
        tests[f"gene_r_GF_minus_{comp}"] = paired_t_ci((piv_r["SMFVI_GF"] - piv_r[comp]).values)
        tests[f"local_r_GF_minus_{comp}"] = paired_t_ci((piv_loc["SMFVI_GF"] - piv_loc[comp]).values)
        tests[f"fine_h1_GF_minus_{comp}"] = paired_t_ci((piv_h1["SMFVI_GF"] - piv_h1[comp]).values)
    (OUT_DIR / "gse263333_paired_tests.json").write_text(json.dumps(tests, indent=2), encoding="utf-8")

    # Update embryo markers CSV & NPZ maps cleanly
    mdf = pd.read_csv(OUT_DIR / "gse263333_embryo_markers.csv")
    ok = data["ok"].astype(bool)
    for idx, row in mdf.iterrows():
        gname = row["gene"]
        if gname in oof_gf:
            m_fin = ok & np.isfinite(oof_truth[gname])
            tv, pv = oof_truth[gname][m_fin], oof_gf[gname][m_fin]
            mdf.loc[idx, "SMFVI_GF__r"] = safe_pearson(tv, pv)
            mdf.loc[idx, "SMFVI_GF__rmse"] = float(np.sqrt(np.mean((pv - tv) ** 2)))
    mdf.to_csv(OUT_DIR / "gse263333_embryo_markers.csv", index=False)
    old_maps = dict(np.load(OUT_DIR / "gse263333_marker_maps.npz", allow_pickle=False))
    for k in list(old_maps.keys()):
        if k.endswith("__SMFVI_GF"):
            gname = k.split("__")[0]
            if gname in oof_gf:
                old_maps[k] = oof_gf[gname][ok]
    np.savez_compressed(OUT_DIR / "gse263333_marker_maps.npz", **old_maps)
    print("\n=== UPDATED E13 MARKERS ===")
    print(mdf[["gene", "true_moran_i", "Original_SMFVI__r", "Ridge_Spatial_Paired__r", "SpatialGlue_DualAttn_GNN__r", "SMFVI_GF__r"]].to_string(index=False))


if __name__ == "__main__":
    main()
