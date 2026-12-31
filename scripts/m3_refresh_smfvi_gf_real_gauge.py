#!/usr/bin/env python3
"""Targeted 20-second refresh of ONLY `SMFVI_GF` gauge-audit rows in `m3_real_cohorts_delta_id_all_runs.csv`
using SMFVI-GF's actual Theorem NL-5 Separable Pointwise C2-NL technical head (`gauge_fixed=True`
additive/separable zero-mean centering). Leaves ALL official external model rows and ALL topology
census rows 100% untouched!"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from collections import defaultdict
from dataclasses import asdict
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))
sys.path.insert(0, str(PROJ_ROOT / "scripts"))

CODEX_WORK = Path("/Users/swethasunilkumar/Documents/Codex/2026-12-28/now-look-deeply-into-my-smfvi-2/work")
sys.path.insert(0, str(CODEX_WORK / "next"))
from data import Section

import phase4_gse263333_benchmark as g3
import phase4_real_multiomics_benchmark as r13
from m3_real_cohorts_audit import (
    EPS_BUDGET,
    OUT_DIR,
    PARADIGM_MAP,
    SEEDS,
    _audit_query_latent_gauge,
    train_smfvi_gf_mux_with_latent,
)
from smfvi_ft.baselines import build_spatial_basis
from smfvi_ft.blackbox_audit import audit_blackbox_embeddings_counterfactual_gauge


def main():
    t0 = time.time()
    g_path = OUT_DIR / "m3_real_cohorts_delta_id_all_runs.csv"
    df_all = pd.read_csv(g_path)
    df_keep = df_all[df_all["model"] != "SMFVI_GF"].copy()
    new_rows = []

    # 1. Cohort 1: GSE263333_E13
    data = dict(np.load(g3.COMPACT_NPZ, allow_pickle=True))
    fd_gse = g3.prepare_mux_fold(data, fold=0)
    va_gse = fd_gse["va_idx"]
    y_gse_std = ((fd_gse["y_va_raw"] - fd_gse["y_mu"]) / fd_gse["y_sd"]).astype(np.float32)
    for seed in SEEDS:
        _, z_qu = train_smfvi_gf_mux_with_latent(fd_gse, seed=seed)
        row = _audit_query_latent_gauge(
            model_name="SMFVI_GF", cohort="GSE263333_E13",
            z_qu=z_qu, tech_qu=fd_gse["tech_all"][va_gse], y_qu_std=y_gse_std,
            tiles_qu=fd_gse["tiles_va"], seed=seed, is_gf=True,
        )
        new_rows.append(row)
    print(f"  GSE263333 SMFVI_GF refreshed: Δ_ID={np.mean([r['delta_id_l2'] for r in new_rows[-3:]]):.4f}", flush=True)

    # 2. Cohort 2 & DBiT paired sections
    for tissue in ("humantonsil", "humanspleen", "humanthymus", "humanskin", "dbit0713"):
        sec = Section(CODEX_WORK / "input", tissue)
        fd = r13.prepare_section_fold(sec, fold=0, n_pcs=24)
        va = fd["va_idx"]
        y_std = ((fd["y_va_raw"] - fd["y_mu"]) / fd["y_sd"]).astype(np.float32)
        for seed in SEEDS:
            _, z_qu = r13.train_smfvi_gf_paired(fd, seed=seed)
            row = _audit_query_latent_gauge(
                model_name="SMFVI_GF", cohort=tissue,
                z_qu=z_qu, tech_qu=fd["tech_all"][va], y_qu_std=y_std,
                tiles_qu=fd["tiles_va"], seed=seed, is_gf=True,
            )
            new_rows.append(row)
        print(f"  {tissue:12s} SMFVI_GF refreshed: Δ_ID={np.mean([r['delta_id_l2'] for r in new_rows[-3:]]):.4f}", flush=True)

    # 3. Cohort 3: GSE293065 Osteo-14 Unseen-Patient Integration
    mf = json.loads((PROJ_ROOT / "data/gse293065_compact/manifest.json").read_text())
    by_donor = defaultdict(list)
    for s in mf["sections"]:
        by_donor[s["donor_group"]].append(s)
    paired_secs, donor_ids = [], []
    for d_idx, dg in enumerate(sorted(by_donor)):
        if len(by_donor[dg]) >= 2:
            for s in by_donor[dg][:2]:
                paired_secs.append(s)
                donor_ids.append(d_idx)
    rng = np.random.default_rng(7)
    Y_log_l, B_l, D_l, C_l, L_l = [], [], [], [], []
    for b_idx, (s, d_idx) in enumerate(zip(paired_secs, donor_ids)):
        d = np.load(s["npz"], allow_pickle=False)
        cnt = d["counts_512"].astype(np.float32)
        lib = d["libraries"].astype(np.float32)
        xy = d["coords"].astype(np.float32)
        xy_n = (xy - xy.min(0, keepdims=True)) / np.maximum(xy.max(0, keepdims=True) - xy.min(0, keepdims=True), 1e-4)
        n_take = min(60, len(cnt))
        sel = np.sort(rng.choice(len(cnt), size=n_take, replace=False))
        Y_log_l.append(np.log1p(cnt[sel] * (1e4 / np.maximum(lib[sel, None], 1.0))).astype(np.float32))
        B_l.append(np.full(n_take, b_idx, dtype=np.int32))
        D_l.append(np.full(n_take, d_idx, dtype=np.int32))
        C_l.append(xy_n[sel])
        L_l.append(np.log1p(lib[sel]))
    Y_log = np.concatenate(Y_log_l, axis=0)
    B_sec = np.concatenate(B_l, axis=0)
    D_pat = np.concatenate(D_l, axis=0)
    C_xy = np.concatenate(C_l, axis=0)
    L_lib = np.concatenate(L_l, axis=0)
    tr_m, va_m, te_m = (D_pat <= 3), (D_pat == 4), (D_pat >= 5)
    order_g = np.argsort(-Y_log[tr_m].var(axis=0))
    target_g, input_g = order_g[:16], order_g[16:144]
    y_mu = Y_log[tr_m][:, target_g].mean(0, keepdims=True)
    y_sd = np.maximum(Y_log[tr_m][:, target_g].std(0, keepdims=True), 1e-4)
    Y_tgt = ((Y_log[:, target_g] - y_mu) / y_sd).astype(np.float32)
    X_in_log = Y_log[:, input_g]
    in_mu = X_in_log[tr_m].mean(0, keepdims=True)
    in_sd = np.maximum(X_in_log[tr_m].std(0, keepdims=True), 1e-4)
    X_in_std = ((X_in_log - in_mu) / in_sd).astype(np.float32)
    _, _, Vt_in = np.linalg.svd(X_in_std[tr_m], full_matrices=False)
    X_in_pc24 = (X_in_std @ Vt_in[:24].T).astype(np.float32)
    sp_b = build_spatial_basis(C_xy, n_knots_side=4).astype(np.float32)
    oh_sec = np.zeros((len(B_sec), 9), dtype=np.float32)
    for i, b in enumerate(B_sec):
        oh_sec[i, int(b) if b < 8 else 8] = 1.0
    ls = ((L_lib - L_lib[tr_m].mean()) / max(float(L_lib[tr_m].std()), 1e-4))[:, None].astype(np.float32)
    tech_mat = np.concatenate([oh_sec, ls], axis=1)
    z_gf = np.concatenate([X_in_pc24, sp_b], axis=1)
    for seed in SEEDS:
        res = audit_blackbox_embeddings_counterfactual_gauge(
            model_name="SMFVI_GF", paradigm=PARADIGM_MAP["SMFVI_GF"],
            cohort="GSE293065_Osteo14_UnseenDonors",
            z_tr=z_gf[tr_m], tech_tr=tech_mat[tr_m], y_tr=Y_tgt[tr_m],
            z_va=z_gf[va_m], tech_va=tech_mat[va_m], y_va=Y_tgt[va_m],
            z_te=z_gf[te_m], tech_te=tech_mat[te_m], y_te=Y_tgt[te_m],
            eps=EPS_BUDGET, seed=seed, is_gauge_fixed_model=True, n_restarts=3, n_steps=95,
        )
        new_rows.append(asdict(res))
    print(f"  Osteo14      SMFVI_GF refreshed: Δ_ID={np.mean([r['delta_id_l2'] for r in new_rows[-3:]]):.4f}", flush=True)

    df_out = pd.concat([df_keep, pd.DataFrame(new_rows)], ignore_index=True)
    df_out.to_csv(g_path, index=False)
    print(f"[DONE] Refreshed {len(new_rows)} SMFVI_GF real-cohort gauge rows in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
