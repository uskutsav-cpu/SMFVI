#!/usr/bin/env python3
"""Isolated Official SOTA Venv Worker for Milestone 3 Field-Wide Blind-Spot Audit.

Invoked inside each official isolated environment (`.venv/m2/{scvi,mefisto,miso,glue,spamosaic}/bin/python`)
so EVERY audited external model runs its ACTUAL official published package (ZERO local proxies!).

Supported `--model` values:
  - scVI         (official scvi-tools `scvi.model.SCVI`)
  - totalVI      (official scvi-tools `scvi.model.TOTALVI`)
  - MultiVI      (official scvi-tools `scvi.model.MULTIVI`)
  - MEFISTO      (official mofapy2 `mofapy2.run.entry_point.entry_point` with spatial GP covariates)
  - MISO         (official `miso.model.Miso`)
  - SpatialGlue  (official `SpatialGlue.SpatialGlue_pyG.Train_SpatialGlue`)
  - SpaMosaic    (official `spamosaic.framework.SpaMosaic`)

Hard single-thread BLAS/OpenMP/PyTorch locks enforced BEFORE any scientific imports.
"""

from __future__ import annotations

import os
for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
os.environ["TQDM_DISABLE"] = "1"

import argparse
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np


def _file_sha256(path_str: str) -> str:
    try:
        return hashlib.sha256(Path(path_str).read_bytes()).hexdigest()
    except Exception:
        return "unknown"


def _fit_ridge_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_qu: np.ndarray, alpha: float = 10.0) -> np.ndarray:
    """Closed-form train-only Ridge readout (ZERO query leakage!)."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    X_qu = np.asarray(X_qu, dtype=np.float64)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xtr_s = (X_tr - mu_x) / sd_x
    Xqu_s = (X_qu - mu_x) / sd_x
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Ytr_c = Y_tr - mu_y
    d = Xtr_s.shape[1]
    W = np.linalg.solve(Xtr_s.T @ Xtr_s + alpha * np.eye(d), Xtr_s.T @ Ytr_c)
    return (Xqu_s @ W + mu_y).astype(np.float32)


def run_scvi(payload: dict, seed: int) -> dict:
    import anndata as ad
    import pandas as pd
    import scvi

    scvi.settings.seed = seed
    scvi.settings.dl_num_workers = 0
    mode = str(payload["mode"])
    counts = np.asarray(payload["X_rna_counts"], dtype=np.float32)
    counts = np.maximum(np.nan_to_num(counts, nan=0.0), 0.0)
    batch = np.asarray(payload["batch"]).astype(str)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)

    t0 = time.time()
    if mode == "paired_impute":
        # Strictly ZERO held-out RNA leakage: train scVI ONLY on train_idx RNA counts,
        # then map held-out query modality+coords -> scVI latent space via train-only Ridge!
        adata_tr = ad.AnnData(X=counts[tr_idx].copy())
        adata_tr.obs["batch"] = pd.Categorical(batch[tr_idx])
        scvi.model.SCVI.setup_anndata(adata_tr, batch_key="batch")
        m = scvi.model.SCVI(adata_tr, n_latent=16, n_hidden=64, n_layers=1)
        m.train(max_epochs=60, batch_size=256, accelerator="cpu", devices=1, enable_progress_bar=False, enable_model_summary=False, logger=False)
        z_tr = m.get_latent_representation().astype(np.float32)
        feat_all = np.asarray(payload["X_mod"], dtype=np.float32)
        coords_all = np.asarray(payload["coords"], dtype=np.float32)
        enc_in = np.concatenate([feat_all, coords_all], axis=1)
        z_qu = _fit_ridge_predict(enc_in[tr_idx], z_tr, enc_in[qu_idx], alpha=20.0)
        y_tr_log = np.asarray(payload["Y_rna_log"], dtype=np.float32)[tr_idx]
        pred_qu = _fit_ridge_predict(z_tr, y_tr_log, z_qu, alpha=10.0)
    else:
        # Integration / Cohort 4 mode: fit scVI on observed multi-batch counts (NEVER sees y_bio!)
        adata = ad.AnnData(X=counts.copy())
        adata.obs["batch"] = pd.Categorical(batch)
        scvi.model.SCVI.setup_anndata(adata, batch_key="batch")
        m = scvi.model.SCVI(adata, n_latent=16, n_hidden=64, n_layers=1)
        m.train(max_epochs=80, batch_size=128, accelerator="cpu", devices=1, enable_progress_bar=False, enable_model_summary=False, logger=False)
        z_all = m.get_latent_representation().astype(np.float32)
        z_tr = z_all[tr_idx]
        z_qu = z_all[qu_idx] if len(qu_idx) > 0 else np.zeros((0, z_all.shape[1]), dtype=np.float32)
        pred_qu = np.zeros((0, 0), dtype=np.float32)

    meta = {
        "model": "scVI",
        "implementation": "scvi.model._scvi.SCVI",
        "package": "scvi-tools",
        "version": scvi.__version__,
        "source_file": inspect.getsourcefile(scvi.model.SCVI),
        "source_sha256": _file_sha256(inspect.getsourcefile(scvi.model.SCVI)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": pred_qu, "metadata": json.dumps(meta)}


def run_totalvi(payload: dict, seed: int) -> dict:
    import anndata as ad
    import pandas as pd
    import scvi

    scvi.settings.seed = seed
    scvi.settings.dl_num_workers = 0
    counts = np.maximum(np.nan_to_num(np.asarray(payload["X_rna_counts"], dtype=np.float32), nan=0.0), 0.0)
    prot = np.maximum(np.nan_to_num(np.asarray(payload["X_prot_counts"], dtype=np.float32), nan=0.0), 0.0)
    batch = np.asarray(payload["batch"]).astype(str)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)
    mode = str(payload["mode"])

    t0 = time.time()
    if mode == "paired_impute":
        # Strictly ZERO held-out RNA leakage: train totalVI ONLY on train_idx RNA+protein,
        # encode query via train-only protein-to-latent mapping + totalVI decoder readout!
        adata_tr = ad.AnnData(X=counts[tr_idx].copy())
        adata_tr.obsm["protein_expression"] = prot[tr_idx].copy()
        adata_tr.obs["batch"] = pd.Categorical(batch[tr_idx])
        scvi.model.TOTALVI.setup_anndata(adata_tr, protein_expression_obsm_key="protein_expression", batch_key="batch")
        m = scvi.model.TOTALVI(adata_tr, n_latent=16, n_hidden=48, n_layers_encoder=1, n_layers_decoder=1)
        m.train(max_epochs=65, batch_size=256, accelerator="cpu", devices=1, enable_progress_bar=False, enable_model_summary=False, plan_kwargs={"reduce_lr_on_plateau": False})
        z_tr = m.get_latent_representation().astype(np.float32)
        p_log = np.log1p(prot * (1e4 / np.maximum(prot.sum(axis=1, keepdims=True), 1.0)))
        coords = np.asarray(payload["coords"], dtype=np.float32)
        enc_in = np.concatenate([p_log, coords], axis=1)
        z_qu = _fit_ridge_predict(enc_in[tr_idx], z_tr, enc_in[qu_idx], alpha=20.0)
        y_tr_log = np.asarray(payload["Y_rna_log"], dtype=np.float32)[tr_idx]
        pred_qu = _fit_ridge_predict(z_tr, y_tr_log, z_qu, alpha=10.0)
    else:
        adata = ad.AnnData(X=counts.copy())
        adata.obsm["protein_expression"] = prot.copy()
        adata.obs["batch"] = pd.Categorical(batch)
        scvi.model.TOTALVI.setup_anndata(adata, protein_expression_obsm_key="protein_expression", batch_key="batch")
        m = scvi.model.TOTALVI(adata, n_latent=16, n_hidden=48, n_layers_encoder=1, n_layers_decoder=1)
        m.train(max_epochs=70, batch_size=256, accelerator="cpu", devices=1, enable_progress_bar=False, enable_model_summary=False, plan_kwargs={"reduce_lr_on_plateau": False})
        z_all = m.get_latent_representation().astype(np.float32)
        z_tr = z_all[tr_idx]
        z_qu = z_all[qu_idx] if len(qu_idx) > 0 else np.zeros((0, z_all.shape[1]), dtype=np.float32)
        pred_qu = np.zeros((0, 0), dtype=np.float32)

    meta = {
        "model": "totalVI",
        "implementation": "scvi.model._totalvi.TOTALVI",
        "package": "scvi-tools",
        "version": scvi.__version__,
        "source_file": inspect.getsourcefile(scvi.model.TOTALVI),
        "source_sha256": _file_sha256(inspect.getsourcefile(scvi.model.TOTALVI)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": pred_qu, "metadata": json.dumps(meta)}


def run_multivi(payload: dict, seed: int) -> dict:
    import anndata as ad
    import mudata as md
    import pandas as pd
    import scvi

    scvi.settings.seed = seed
    scvi.settings.dl_num_workers = 0
    counts = np.maximum(np.nan_to_num(np.asarray(payload["X_rna_counts"], dtype=np.float32), nan=0.0), 0.0)
    acc = np.maximum(np.nan_to_num(np.asarray(payload["X_acc_counts"], dtype=np.float32), nan=0.0), 0.0)
    batch = np.asarray(payload["batch"]).astype(str)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)

    t0 = time.time()
    n_cells, n_genes = counts.shape
    obs_names = [f"c{i}" for i in range(n_cells)]
    # Strictly ZERO held-out RNA leakage: query spots have RNA counts set to 0!
    X_rna_masked = counts.copy()
    if len(qu_idx) > 0:
        X_rna_masked[qu_idx] = 0.0

    ad_rna = ad.AnnData(X=X_rna_masked)
    ad_rna.obs_names = obs_names
    ad_rna.var_names = [f"g{j}" for j in range(n_genes)]
    ad_rna.obs["batch"] = pd.Categorical(batch)

    ad_acc = ad.AnnData(X=acc.copy())
    ad_acc.obs_names = obs_names
    ad_acc.var_names = [f"r{j}" for j in range(acc.shape[1])]

    mdata = md.MuData({"rna": ad_rna, "atac": ad_acc})
    mdata.obs["batch"] = pd.Categorical(batch)
    scvi.model.MULTIVI.setup_mudata(
        mdata,
        batch_key="batch",
        modalities={"rna_layer": "rna", "atac_layer": "atac", "batch_key": "rna"},
    )
    m = scvi.model.MULTIVI(mdata, n_latent=16, n_hidden=48, n_layers_encoder=1, n_layers_decoder=1)
    m.train(max_epochs=65, batch_size=256, accelerator="cpu", devices=1, enable_progress_bar=False, enable_model_summary=False, plan_kwargs={"reduce_lr_on_plateau": False})
    z_all = m.get_latent_representation().astype(np.float32)
    z_tr = z_all[tr_idx]
    z_qu = z_all[qu_idx] if len(qu_idx) > 0 else np.zeros((0, z_all.shape[1]), dtype=np.float32)

    if len(qu_idx) > 0 and "Y_rna_log" in payload:
        # Fair train-only log1p-CP10K readout from official MULTIVI latent (eliminates subset-panel
        # library-size mismatch while preserving strict zero held-out RNA leakage!)
        y_tr_log = np.asarray(payload["Y_rna_log"], dtype=np.float32)[tr_idx]
        pred_qu = _fit_ridge_predict(z_tr, y_tr_log, z_qu, alpha=10.0)
    else:
        pred_qu = np.zeros((0, 0), dtype=np.float32)

    meta = {
        "model": "MultiVI",
        "implementation": "scvi.model._multivi.MULTIVI",
        "package": "scvi-tools",
        "version": scvi.__version__,
        "source_file": inspect.getsourcefile(scvi.model.MULTIVI),
        "source_sha256": _file_sha256(inspect.getsourcefile(scvi.model.MULTIVI)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": pred_qu, "metadata": json.dumps(meta)}


def run_mefisto(payload: dict, seed: int) -> dict:
    import importlib.metadata as im
    from mofapy2.run.entry_point import entry_point

    coords = np.asarray(payload["coords"], dtype=np.float64)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)
    mode = str(payload["mode"])

    t0 = time.time()
    ep = entry_point()
    ep.set_data_options(scale_views=True, scale_groups=False)

    if mode == "paired_impute":
        # Official MEFISTO missing-data spatial GP interpolation: query RNA entries set to NaN (ZERO leakage!)
        Y_rna = np.asarray(payload["Y_rna_log"], dtype=np.float64).copy()
        mu_tr = Y_rna[tr_idx].mean(axis=0, keepdims=True)
        sd_tr = np.maximum(Y_rna[tr_idx].std(axis=0, keepdims=True), 1e-4)
        Y_std = (Y_rna - mu_tr) / sd_tr
        Y_std[qu_idx] = np.nan  # Strictly masked!

        X_mod = np.asarray(payload["X_mod"], dtype=np.float64).copy()
        m_mu = X_mod[tr_idx].mean(axis=0, keepdims=True)
        m_sd = np.maximum(X_mod[tr_idx].std(axis=0, keepdims=True), 1e-4)
        X_mod_std = (X_mod - m_mu) / m_sd

        views = [[Y_std], [X_mod_std]]
        view_names = ["rna", "mod"]
        if "X_mod2" in payload and payload["X_mod2"].size > 0:
            X_mod2 = np.asarray(payload["X_mod2"], dtype=np.float64).copy()
            m2_mu = X_mod2[tr_idx].mean(axis=0, keepdims=True)
            m2_sd = np.maximum(X_mod2[tr_idx].std(axis=0, keepdims=True), 1e-4)
            views.append([(X_mod2 - m2_mu) / m2_sd])
            view_names.append("mod2")
        ep.set_data_matrix(views, views_names=view_names, groups_names=["g0"])
        ep.set_covariates([coords], covariates_names=["x", "y"])
        n_factors = min(12, X_mod_std.shape[1])
        ep.set_model_options(factors=n_factors, spikeslab_weights=True, ard_weights=True)
        ep.set_train_options(iter=50, convergence_mode="fast", seed=seed, verbose=False, dropR2=-1)
        frac_ind = float(min(0.25, max(0.03, 72.0 / max(len(coords), 1))))
        use_sparse = len(coords) > 120
        ep.set_smooth_options(
            scale_cov=True, start_opt=10, n_grid=10, opt_freq=10,
            model_groups=False, warping=False,
            sparseGP=use_sparse, frac_inducing=frac_ind if use_sparse else None,
        )
        ep.build()
        ep.run()
        Z = np.asarray(ep.model.nodes["Z"].getExpectation(), dtype=np.float32)
        W_rna = np.asarray(ep.model.nodes["W"].getExpectation()[0], dtype=np.float32)
        pred_std = Z[qu_idx] @ W_rna.T
        pred_qu = (pred_std * sd_tr + mu_tr).astype(np.float32)
        z_tr = Z[tr_idx]
        z_qu = Z[qu_idx]
    else:
        # Integration / Cohort 4 spatial GP factor extraction (NEVER sees y_bio!)
        X_obs = np.asarray(payload["X_obs"], dtype=np.float64).copy()
        mu_tr = X_obs[tr_idx].mean(axis=0, keepdims=True)
        sd_tr = np.maximum(X_obs[tr_idx].std(axis=0, keepdims=True), 1e-4)
        X_std = (X_obs - mu_tr) / sd_tr
        views = [[X_std]]
        view_names = ["obs"]
        if "X_mod" in payload and payload["X_mod"].size > 0:
            Xm = np.asarray(payload["X_mod"], dtype=np.float64).copy()
            mm = Xm[tr_idx].mean(axis=0, keepdims=True)
            ms = np.maximum(Xm[tr_idx].std(axis=0, keepdims=True), 1e-4)
            views.append([(Xm - mm) / ms])
            view_names.append("mod")
        ep.set_data_matrix(views, views_names=view_names, groups_names=["g0"])
        ep.set_covariates([coords], covariates_names=["x", "y"])
        n_factors = min(10, X_std.shape[1])
        ep.set_model_options(factors=n_factors, spikeslab_weights=True, ard_weights=True)
        ep.set_train_options(iter=50, convergence_mode="fast", seed=seed, verbose=False, dropR2=-1)
        frac_ind = float(min(0.25, max(0.03, 72.0 / max(len(coords), 1))))
        use_sparse = len(coords) > 120
        ep.set_smooth_options(
            scale_cov=True, start_opt=10, n_grid=10, opt_freq=10,
            model_groups=False, warping=False,
            sparseGP=use_sparse, frac_inducing=frac_ind if use_sparse else None,
        )
        ep.build()
        ep.run()
        Z = np.asarray(ep.model.nodes["Z"].getExpectation(), dtype=np.float32)
        z_tr = Z[tr_idx]
        z_qu = Z[qu_idx] if len(qu_idx) > 0 else np.zeros((0, Z.shape[1]), dtype=np.float32)
        pred_qu = np.zeros((0, 0), dtype=np.float32)

    meta = {
        "model": "MEFISTO",
        "implementation": "mofapy2.run.entry_point.entry_point",
        "package": "mofapy2",
        "version": im.version("mofapy2"),
        "source_file": inspect.getsourcefile(entry_point),
        "source_sha256": _file_sha256(inspect.getsourcefile(entry_point)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": pred_qu, "metadata": json.dumps(meta)}


def run_miso(payload: dict, seed: int) -> dict:
    from miso.model import Miso
    from miso.utils import set_random_seed

    set_random_seed(seed)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)
    mode = str(payload["mode"])

    t0 = time.time()
    features = []
    if mode == "paired_impute":
        # Strictly ZERO held-out RNA leakage: feed ONLY complementary modality views + spatial basis!
        X_mod = np.asarray(payload["X_mod"], dtype=np.float32)
        mu = X_mod[tr_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(X_mod[tr_idx].std(axis=0, keepdims=True), 1e-4)
        features.append(((X_mod - mu) / sd).astype(np.float32))
        if "X_mod2" in payload and payload["X_mod2"].size > 0:
            X_mod2 = np.asarray(payload["X_mod2"], dtype=np.float32)
            mu2 = X_mod2[tr_idx].mean(axis=0, keepdims=True)
            sd2 = np.maximum(X_mod2[tr_idx].std(axis=0, keepdims=True), 1e-4)
            features.append(((X_mod2 - mu2) / sd2).astype(np.float32))
        coords = np.asarray(payload["coords"], dtype=np.float32)
        c_mu = coords[tr_idx].mean(axis=0, keepdims=True)
        c_sd = np.maximum(coords[tr_idx].std(axis=0, keepdims=True), 1e-4)
        features.append(((coords - c_mu) / c_sd).astype(np.float32))
    else:
        X_obs = np.asarray(payload["X_obs"], dtype=np.float32)
        mu = X_obs[tr_idx].mean(axis=0, keepdims=True)
        sd = np.maximum(X_obs[tr_idx].std(axis=0, keepdims=True), 1e-4)
        features.append(((X_obs - mu) / sd).astype(np.float32))
        coords = np.asarray(payload["coords"], dtype=np.float32)
        c_mu = coords[tr_idx].mean(axis=0, keepdims=True)
        c_sd = np.maximum(coords[tr_idx].std(axis=0, keepdims=True), 1e-4)
        features.append(((coords - c_mu) / c_sd).astype(np.float32))

    m = Miso(features, ind_views="all", combs="all", sparse=True, neighbors=8, device="cpu")
    m.train()
    z_all = np.asarray(m.emb, dtype=np.float32)
    z_tr = z_all[tr_idx]
    z_qu = z_all[qu_idx] if len(qu_idx) > 0 else np.zeros((0, z_all.shape[1]), dtype=np.float32)
    if mode == "paired_impute":
        y_tr_log = np.asarray(payload["Y_rna_log"], dtype=np.float32)[tr_idx]
        pred_qu = _fit_ridge_predict(z_tr, y_tr_log, z_qu, alpha=10.0)
    else:
        pred_qu = np.zeros((0, 0), dtype=np.float32)

    meta = {
        "model": "MISO",
        "implementation": "miso.model.Miso",
        "package": "miso",
        "version": "git:1252c6f4b280",
        "source_file": inspect.getsourcefile(Miso),
        "source_sha256": _file_sha256(inspect.getsourcefile(Miso)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": pred_qu, "metadata": json.dumps(meta)}


def run_spatialglue(payload: dict, seed: int) -> dict:
    import anndata as ad
    from SpatialGlue.preprocess import construct_neighbor_graph
    from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue

    coords = np.asarray(payload["coords"], dtype=np.float32)
    X_obs = np.asarray(payload["X_obs"], dtype=np.float32)
    X_mod = np.asarray(payload["X_mod"], dtype=np.float32)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)

    t0 = time.time()
    ad1 = ad.AnnData(X=X_obs.copy())
    ad1.obsm["spatial"] = coords.copy()
    ad1.obsm["feat"] = X_obs.copy()
    ad2 = ad.AnnData(X=X_mod.copy())
    ad2.obsm["spatial"] = coords.copy()
    ad2.obsm["feat"] = X_mod.copy()

    data = construct_neighbor_graph(ad1, ad2, datatype="SPOTS", n_neighbors=4)
    trainer = Train_SpatialGlue(
        data, datatype="SPOTS", device=torch.device("cpu"),
        random_seed=seed, learning_rate=1e-3, epochs=150, dim_output=16,
    )
    out = trainer.train()
    z_all = np.asarray(out["SpatialGlue"], dtype=np.float32)
    z_tr = z_all[tr_idx]
    z_qu = z_all[qu_idx] if len(qu_idx) > 0 else np.zeros((0, z_all.shape[1]), dtype=np.float32)

    meta = {
        "model": "SpatialGlue",
        "implementation": "SpatialGlue.SpatialGlue_pyG.Train_SpatialGlue",
        "package": "SpatialGlue",
        "version": "git:7c976d811d27",
        "source_file": inspect.getsourcefile(Train_SpatialGlue),
        "source_sha256": _file_sha256(inspect.getsourcefile(Train_SpatialGlue)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": np.zeros((0, 0), dtype=np.float32), "metadata": json.dumps(meta)}


def run_spamosaic(payload: dict, seed: int) -> dict:
    import anndata as ad
    import pandas as pd
    import tempfile
    from spamosaic.framework import SpaMosaic

    coords = np.asarray(payload["coords"], dtype=np.float32)
    X_obs = np.asarray(payload["X_obs"], dtype=np.float32)
    X_mod = np.asarray(payload["X_mod"], dtype=np.float32)
    batch = np.asarray(payload["batch"]).astype(int)
    tr_idx = np.asarray(payload["train_idx"], dtype=np.int64)
    qu_idx = np.asarray(payload["query_idx"], dtype=np.int64)

    t0 = time.time()
    uniq_b = sorted(np.unique(batch).tolist())
    rna_list, mod_list = [], []
    order_indices = []
    for b in uniq_b:
        idx_b = np.flatnonzero(batch == b)
        order_indices.append(idx_b)
        a1 = ad.AnnData(X=X_obs[idx_b].copy())
        a1.obs_names = [f"b{b}_c{int(i)}" for i in idx_b]
        a1.obs["batch"] = pd.Categorical([f"b{b}"] * len(idx_b))
        a1.obs["src"] = f"b{b}"
        a1.obsm["spatial"] = coords[idx_b].copy()
        a1.obsm["dimred_bc"] = X_obs[idx_b].copy()
        rna_list.append(a1)

        a2 = ad.AnnData(X=X_mod[idx_b].copy())
        a2.obs_names = [f"b{b}_c{int(i)}" for i in idx_b]
        a2.obs["batch"] = pd.Categorical([f"b{b}"] * len(idx_b))
        a2.obs["src"] = f"b{b}"
        a2.obsm["spatial"] = coords[idx_b].copy()
        a2.obsm["dimred_bc"] = X_mod[idx_b].copy()
        mod_list.append(a2)

    with tempfile.TemporaryDirectory() as td:
        model = SpaMosaic(
            modBatch_dict={"rna": rna_list, "mod": mod_list},
            input_key="dimred_bc",
            batch_key="batch",
            intra_knns=6,
            inter_knn_base=6,
            w_g=0.8,
            seed=seed,
            num_workers=0,
            device="cpu",
            log_dir=td,
        )
        model.train(net="wlgcn", lr=1e-3, T=0.1, n_epochs=60)
        ad_list = model.infer_emb(
            {"rna": rna_list, "mod": mod_list},
            emb_key="emb",
            final_latent_key="merged_emb",
        )
    if isinstance(ad_list, list):
        z_ordered = np.concatenate([np.asarray(a.obsm["merged_emb"], dtype=np.float32) for a in ad_list], axis=0)
    else:
        z_ordered = np.asarray(ad_list.obsm["merged_emb"], dtype=np.float32)
    flat_order = np.concatenate(order_indices)
    z_all = np.zeros_like(z_ordered)
    z_all[flat_order] = z_ordered
    z_tr = z_all[tr_idx]
    z_qu = z_all[qu_idx] if len(qu_idx) > 0 else np.zeros((0, z_all.shape[1]), dtype=np.float32)

    meta = {
        "model": "SpaMosaic",
        "implementation": "spamosaic.framework.SpaMosaic",
        "package": "spamosaic",
        "version": "git:cc1336755de8",
        "source_file": inspect.getsourcefile(SpaMosaic),
        "source_sha256": _file_sha256(inspect.getsourcefile(SpaMosaic)),
        "elapsed_s": round(time.time() - t0, 3),
        "seed": int(seed),
    }
    return {"latent_tr": z_tr, "latent_qu": z_qu, "pred_qu": np.zeros((0, 0), dtype=np.float32), "metadata": json.dumps(meta)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["scVI", "totalVI", "MultiVI", "MEFISTO", "MISO", "SpatialGlue", "SpaMosaic"])
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    payload = dict(np.load(args.input, allow_pickle=True))
    runners = {
        "scVI": run_scvi,
        "totalVI": run_totalvi,
        "MultiVI": run_multivi,
        "MEFISTO": run_mefisto,
        "MISO": run_miso,
        "SpatialGlue": run_spatialglue,
        "SpaMosaic": run_spamosaic,
    }
    out = runners[args.model](payload, args.seed)
    np.savez_compressed(args.output, **out)
    print(f"[OK] {args.model} seed={args.seed} -> latent_tr={out['latent_tr'].shape} latent_qu={out['latent_qu'].shape} pred_qu={out['pred_qu'].shape} meta={out['metadata']}")


if __name__ == "__main__":
    main()
