#!/usr/bin/env python3
"""Phase 0 Forensic Audit: Diagnosing the 0.004-0.013 Patient Spatial Correlation
on GSE293065 (25 sections / 18 patient groups) and the 6 fixed validation slides.

Executes zero-retraining diagnostic decompositions directly on the frozen
MODEL_CURATED_68 checkpoints (seeds 101, 202, 303) and local expanded checkpoints.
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

import csv
import hashlib
import json
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

# Paths
PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
BASELINE_REPO = Path(
    "/Users/swethasunilkumar/Documents/Codex/2026-09-20/you-are-taking-ownership-of-this/SMFVI-data-ablation"
)
GSE_COMPACT = PROJ_ROOT / "data" / "gse293065_compact"
OUT_DIR = PROJ_ROOT / "results" / "phase0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = (101, 202, 303)
PLATFORM = "10x Visium FFPE"
TISSUE = "Osteosarcoma"


def _install_scvi_stub():
    """Minimal pure-PyTorch stub for scvi.nn.FCLayers so production smfvi.module loads identically."""
    from collections import OrderedDict
    import torch.nn as nn

    if "scvi" in sys.modules:
        return

    class FCLayers(nn.Module):
        def __init__(
            self,
            n_in: int,
            n_out: int,
            n_cat_list=None,
            n_layers: int = 1,
            n_hidden: int = 128,
            dropout_rate: float = 0.1,
            use_batch_norm: bool = True,
            use_layer_norm: bool = False,
            use_activation: bool = True,
            bias: bool = True,
            inject_covariates: bool = True,
            activation_fn=nn.ReLU,
        ):
            super().__init__()
            dims = [n_in] + [n_hidden] * (n_layers - 1) + [n_out]
            layers = OrderedDict()
            for i, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
                seq = []
                seq.append(nn.Linear(d_in, d_out, bias=bias))
                if use_batch_norm:
                    seq.append(nn.BatchNorm1d(d_out, momentum=0.01, eps=0.001))
                if use_layer_norm:
                    seq.append(nn.LayerNorm(d_out, elementwise_affine=False))
                if use_activation:
                    seq.append(activation_fn())
                if dropout_rate > 0:
                    seq.append(nn.Dropout(p=dropout_rate))
                layers[f"Layer {i}"] = nn.Sequential(*seq)
            self.fc_layers = nn.Sequential(layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc_layers(x)

    scvi_mod = types.ModuleType("scvi")
    scvi_mod.REGISTRY_KEYS = types.SimpleNamespace(X_KEY="X", BATCH_KEY="batch")
    dist_mod = types.ModuleType("scvi.distributions")
    dist_mod.NegativeBinomial = object
    dist_mod.NegativeBinomialMixture = object
    dist_mod.ZeroInflatedNegativeBinomial = object
    mod_pkg = types.ModuleType("scvi.module")
    base_mod = types.ModuleType("scvi.module.base")
    base_mod.BaseModuleClass = nn.Module
    base_mod.LossOutput = object
    base_mod.auto_move_data = lambda fn: fn
    nn_mod = types.ModuleType("scvi.nn")
    nn_mod.FCLayers = FCLayers

    sys.modules["scvi"] = scvi_mod
    sys.modules["scvi.distributions"] = dist_mod
    sys.modules["scvi.module"] = mod_pkg
    sys.modules["scvi.module.base"] = base_mod
    sys.modules["scvi.nn"] = nn_mod


def load_smfvi_modules():
    """Import production smfvi modules without triggering optional scvi imports."""
    _install_scvi_stub()
    pkg = types.ModuleType("smfvi")
    pkg.__path__ = [str(BASELINE_REPO / "smfvi"), str(ATLAS_ROOT / "smfvi")]
    sys.modules["smfvi"] = pkg
    from smfvi.real_data import ProcessedDatasetCache
    from smfvi.campaign_full_30 import (
        Full30Slide,
        FullSMFVI30,
        _fit_nuisance_predictor,
        _platform_index,
        _adapter_domain_index,
        nuisance_values,
        prepare_full30_data,
        predict_full_model,
    )
    return {
        "ProcessedDatasetCache": ProcessedDatasetCache,
        "Full30Slide": Full30Slide,
        "FullSMFVI30": FullSMFVI30,
        "_fit_nuisance_predictor": _fit_nuisance_predictor,
        "_platform_index": _platform_index,
        "_adapter_domain_index": _adapter_domain_index,
        "nuisance_values": nuisance_values,
        "prepare_full30_data": prepare_full30_data,
        "predict_full_model": predict_full_model,
    }


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt(np.square(a).sum() * np.square(b).sum()))
    return float((a * b).sum() / denom) if denom > 1e-12 else float("nan")


def moran_i(values: np.ndarray, neighbors: np.ndarray) -> float:
    centered = np.asarray(values, dtype=np.float64) - float(np.mean(values))
    denom = float(np.square(centered).sum())
    if denom <= 1e-12 or neighbors.size == 0:
        return float("nan")
    num = float((centered[:, None] * centered[neighbors]).sum())
    return float(len(values) / neighbors.size * num / denom)


def build_gse_slide(Full30Slide, npz_data, gsm: str, seed: int, coord_norm_mode: str = "support"):
    """Build Full30Slide matching generate_gse293065_confirmatory_predictions.py."""
    s_idx = npz_data[f"support_seed{seed}"]
    c_idx = npz_data[f"calibration_seed{seed}"]
    e_idx = npz_data[f"evaluation_seed{seed}"]
    coords_all = npz_data["coords"].astype(np.float32)
    libs_all = npz_data["libraries"].astype(np.float64)
    counts_all = npz_data["counts_512"].astype(np.float32)
    obs_mask = npz_data["observed_mask"].astype(bool)
    barcodes = npz_data["barcodes"]

    xy = {
        "support": coords_all[s_idx],
        "calibration": coords_all[c_idx],
        "evaluation": coords_all[e_idx],
    }
    if coord_norm_mode == "support":
        ref = xy["support"]
    elif coord_norm_mode == "whole_slide":
        ref = coords_all
    else:
        raise ValueError(coord_norm_mode)

    minimum = ref.min(axis=0)
    span = np.maximum(ref.max(axis=0) - minimum, 1e-8)
    scaled = {role: ((c - minimum) / span).astype(np.float32) for role, c in xy.items()}

    s_libs = libs_all[s_idx]
    e_libs = libs_all[e_idx]
    support_median = float(np.median(s_libs[s_libs > 0]))

    # Ground-truth evaluation target on support-median log1p scale
    e_counts = counts_all[e_idx].astype(np.float64)
    target = np.zeros_like(e_counts, dtype=np.float64)
    nz = e_libs > 0
    target[nz] = np.log1p(e_counts[nz] * (support_median / e_libs[nz, None]))

    # Support expression on same scale (for diagnostic reference only — never fed to frozen SMFVI)
    s_counts = counts_all[s_idx].astype(np.float64)
    support_expr = np.zeros_like(s_counts, dtype=np.float64)
    snz = s_libs > 0
    support_expr[snz] = np.log1p(s_counts[snz] * (support_median / s_libs[snz, None]))

    n_genes = len(obs_mask)
    empty = sp.csr_matrix((0, n_genes), dtype=np.float32)
    empty_cal = sp.csr_matrix((len(c_idx), n_genes), dtype=np.float32)
    empty_eval = sp.csr_matrix((len(e_idx), n_genes), dtype=np.float32)

    s_span = np.maximum(xy["support"].max(axis=0) - xy["support"].min(axis=0), 1e-8)
    context = np.asarray(
        [
            np.log1p(len(s_idx)),
            np.log1p(s_span[0]),
            np.log1p(s_span[1]),
            np.log(max(float(s_span[0]), 1e-8) / max(float(s_span[1]), 1e-8)),
        ],
        dtype=np.float32,
    )

    slide = Full30Slide(
        f"confirmatory_{gsm}",
        PLATFORM,
        TISSUE,
        scaled["support"],
        empty,
        np.log1p(s_libs).astype(np.float32),
        scaled["calibration"],
        empty_cal,
        np.zeros(len(c_idx), dtype=np.float32),
        scaled["evaluation"],
        empty_eval,
        np.log1p(e_libs).astype(np.float32),  # only used if nuisance_policy='oracle'
        obs_mask,
        context,
        tuple(str(barcodes[i]) for i in s_idx),
        tuple(str(barcodes[i]) for i in c_idx),
        tuple(str(barcodes[i]) for i in e_idx),
    )
    return {
        "slide": slide,
        "support_median": support_median,
        "eval_xy_native": xy["evaluation"],
        "support_xy_native": xy["support"],
        "eval_xy_scaled": scaled["evaluation"],
        "target": target,
        "support_expr": support_expr,
        "observed_mask": obs_mask,
    }


@torch.inference_mode()
def predict_with_ablation(
    mods,
    model,
    data,
    slide,
    *,
    nuisance_policy: str = "predicted",
    freeze_coords: bool = False,
    batch_size: int = 4096,
):
    """Run frozen model with optional coordinate freezing or nuisance policy override."""
    model.eval()
    coords_all = slide.evaluation_x.copy()
    if freeze_coords:
        coords_all[:] = coords_all.mean(axis=0, keepdims=True)
    means, logvars = [], []
    support_rows = np.arange(len(slide.train_library))
    for start in range(0, len(coords_all), batch_size):
        rows = np.arange(start, min(start + batch_size, len(coords_all)))
        coords = torch.from_numpy(coords_all[rows]).float()
        context = (slide.slide_context - data.context_mean) / data.context_std
        contexts = torch.from_numpy(np.broadcast_to(context, (len(rows), 4)).copy()).float()
        nuisance, enabled = mods["nuisance_values"](
            data,
            slide,
            "evaluation",
            nuisance_policy,
            rows,
            support_rows=support_rows,
        )
        platform = torch.full((len(rows),), mods["_platform_index"](data, slide.platform), dtype=torch.long)
        adapter_domain = torch.full(
            (len(rows),), mods["_adapter_domain_index"](data, slide), dtype=torch.long
        )
        mean, logvar = model.predict(
            coords,
            contexts,
            torch.from_numpy(nuisance),
            platform,
            nuisance_enabled=enabled,
            adapter_domain=adapter_domain,
        )
        means.append(mean.cpu().numpy())
        logvars.append(logvar.cpu().numpy())
    return np.concatenate(means), np.concatenate(logvars)


def transform_to_support_median(means: np.ndarray, support_median: float) -> np.ndarray:
    scale = support_median / 10_000.0
    m64 = np.asarray(means, dtype=np.float64)
    arg = np.maximum(1.0 + scale * np.expm1(m64), 1e-12)
    return np.log(arg)


def decompose_section(truth: np.ndarray, pred: np.ndarray, obs_mask: np.ndarray, coords: np.ndarray):
    """Exact orthogonal MSE decomposition + variance ratio + Moran's I."""
    T = truth[:, obs_mask].astype(np.float64)
    P = pred[:, obs_mask].astype(np.float64)
    err = P - T

    # Section-level orthogonal decomposition: MSE_total = MSE_gene_mean + MSE_within_spatial
    t_mean = T.mean(axis=0, keepdims=True)
    p_mean = P.mean(axis=0, keepdims=True)
    T_c = T - t_mean
    P_c = P - p_mean

    mse_total = float(np.mean(np.square(err)))
    mse_mean = float(np.mean(np.square(p_mean - t_mean)))
    mse_spatial = float(np.mean(np.square(P_c - T_c)))
    # Verify Pythagorean identity
    assert abs((mse_mean + mse_spatial) - mse_total) < 1e-10, "Orthogonal decomposition failed"

    # Also decompose mse_spatial = Var(T_c) + Var(P_c) - 2 Cov(T_c, P_c)
    var_t = np.var(T, axis=0)
    var_p = np.var(P, axis=0)
    cov_tp = np.mean(T_c * P_c, axis=0)
    active = var_t > 1e-8
    var_ratios = var_p[active] / var_t[active]

    gene_r = np.asarray([safe_corr(T[:, g], P[:, g]) for g in range(T.shape[1])])
    flat_r = safe_corr(T.ravel(), P.ravel())
    gene_mean_r = safe_corr(t_mean.ravel(), p_mean.ravel())

    # Spatial Moran's I on top-32 high-variance truth genes (exact score script formula)
    neighbors = cKDTree(coords).query(coords, k=min(7, len(coords)))[1]
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    neighbors = neighbors[:, 1:]
    top32 = np.argsort(var_t)[-min(32, T.shape[1]):]
    mt = np.asarray([moran_i(T[:, g], neighbors) for g in top32])
    mp = np.asarray([moran_i(P[:, g], neighbors) for g in top32])
    valid = np.isfinite(mt) & np.isfinite(mp)

    # What if we replace prediction by flat per-gene mean of prediction?
    rmse_flat_pred = float(np.sqrt(np.mean(np.square(p_mean - T))))

    return {
        "rmse": float(np.sqrt(mse_total)),
        "rmse_flat_pred": rmse_flat_pred,
        "mse_total": mse_total,
        "mse_gene_mean": mse_mean,
        "mse_within_spatial": mse_spatial,
        "frac_mse_gene_mean": mse_mean / max(mse_total, 1e-12),
        "frac_mse_spatial": mse_spatial / max(mse_total, 1e-12),
        "mean_var_truth": float(np.mean(var_t)),
        "mean_var_pred": float(np.mean(var_p)),
        "mean_cov_tp": float(np.mean(cov_tp)),
        "var_ratio_ratio_of_means": float(np.mean(var_p) / max(np.mean(var_t), 1e-12)),
        "var_ratio_median": float(np.median(var_ratios)),
        "var_ratio_mean": float(np.mean(var_ratios)),
        "var_ratio_p10": float(np.quantile(var_ratios, 0.10)),
        "var_ratio_p90": float(np.quantile(var_ratios, 0.90)),
        "flattened_pearson": flat_r,
        "gene_mean_pearson": gene_mean_r,
        "gene_pearson_macro": float(np.nanmean(gene_r)),
        "moran_truth_top32": float(np.nanmean(mt)),
        "moran_pred_top32": float(np.nanmean(mp)),
        "moran_abs_error": float(np.mean(np.abs(mt[valid] - mp[valid]))) if valid.any() else float("nan"),
        "spatial_preservation": safe_corr(mt[valid], mp[valid]) if valid.sum() >= 2 else float("nan"),
        "t_mean_vec": t_mean.ravel(),
        "p_mean_vec": p_mean.ravel(),
    }


def idw_predict(support_xy: np.ndarray, support_y: np.ndarray, query_xy: np.ndarray, k: int = 8) -> np.ndarray:
    tree = cKDTree(support_xy)
    dists, idx = tree.query(query_xy, k=min(k, len(support_xy)))
    if dists.ndim == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    w = 1.0 / np.maximum(dists, 1e-6) ** 2
    w = w / w.sum(axis=1, keepdims=True)
    # (N_q, k, 1) * (N_q, k, G) -> (N_q, G)
    return np.einsum("nk,nkg->ng", w, support_y[idx])


def main() -> None:
    mods = load_smfvi_modules()
    bridge = json.loads((ATLAS_ROOT / "reports/large_data_scaling/baseline_bridge.json").read_text())
    freeze_rows = list(csv.DictReader(
        (ATLAS_ROOT / "reports/large_data_scaling/GSE293065_CONFIRMATORY_MODEL_FREEZE.csv").open()
    ))
    curated_freeze = {int(r["seed"]): r for r in freeze_rows if r["model"] == "MODEL_CURATED_68"}

    cfg81 = json.loads((BASELINE_REPO / "configs/full_smfvi_81.json").read_text())
    features = tuple((BASELINE_REPO / cfg81["feature_vocabulary"]).read_text().splitlines())
    assert hashlib.sha256("\n".join(features).encode()).hexdigest() == bridge["frozen_feature_sha256"]

    print("1. Reconstructing curated-68 Full30Data (exact geometry for all 68 slides, counts for 62/68 available locally)...", flush=True)
    cache_root = Path(bridge["processed_cache_root"])
    base_cache = mods["ProcessedDatasetCache"](cache_root)

    # Wrapper cache: if counts.npz is absent (detached SSD), supply metadata + coordinates from arrays.npz
    # and mark missing_counts so nuisance_mean/std and Ridge exclude those 5 slides cleanly.
    class ResilientCache:
        def __init__(self, inner, root):
            self.inner = inner
            self.root = root
            self.missing_counts = set()

        def load(self, dataset_id: str):
            target = self.root / dataset_id
            if (target / "counts.npz").exists():
                return self.inner.load(dataset_id)
            self.missing_counts.add(dataset_id)
            meta = json.loads((target / "metadata.json").read_text())
            arr = np.load(target / "arrays.npz", allow_pickle=False)
            coords = arr["coordinates"].astype(np.float64)
            obs_ids = tuple(str(x) for x in arr["observation_ids"])
            feat_names = tuple(str(x) for x in arr["feature_names"])
            # Dummy 1-count sparse matrix so prepare_full30_data builds exact coords/context/splits
            dummy = sp.csr_matrix((len(obs_ids), len(feat_names)), dtype=np.float32)
            return types.SimpleNamespace(
                dataset_id=dataset_id,
                platform=meta["platform"],
                tissue=meta["tissue"],
                coordinates=coords,
                observation_ids=obs_ids,
                feature_names=feat_names,
                counts=dummy,
            )

    rcache = ResilientCache(base_cache, cache_root)
    data = mods["prepare_full30_data"](
        rcache,
        tuple(bridge["dataset_order_for_split"]),
        tuple(bridge["validation_dataset_ids_in_checkpoint_order"]),
        observations_per_dataset=int(cfg81["observations_per_dataset"]),
        n_features=len(features),
        seed=20260921,
        fixed_features=features,
    )
    expected_split_hash = json.loads(Path(curated_freeze[101]["config_path"]).read_text())["split_hash"]
    assert data.split_hash == expected_split_hash, f"split hash mismatch: {data.split_hash} != {expected_split_hash}"
    # Recompute nuisance_mean/std using only slides with real counts.npz
    valid_train_slides = [s for s in data.training if s.dataset not in rcache.missing_counts]
    real_libs = np.concatenate([s.train_library for s in valid_train_slides])
    data.nuisance_mean = float(real_libs.mean())
    data.nuisance_std = max(float(real_libs.std()), 1e-6)
    print(
        f"   Verified EXACT curated-68 split_hash={data.split_hash} | "
        f"training={len(data.training)} ({len(valid_train_slides)} with local counts), platforms={len(data.platforms)}",
        flush=True,
    )

    def fit_nuisance_real_only(full_data):
        from sklearn.linear_model import Ridge
        from smfvi.campaign_design import nuisance_design as _design
        designs, targets = [], []
        for slide in full_data.training:
            if slide.dataset in rcache.missing_counts:
                continue
            designs.append(_design(
                slide.train_x,
                full_data.platforms.index(slide.platform),
                full_data.tissues.index(slide.tissue),
                len(full_data.platforms),
                len(full_data.tissues),
            ))
            targets.append(slide.train_library)
        ridge = Ridge(alpha=10.0).fit(np.vstack(designs), np.concatenate(targets))
        for slide in full_data.training + full_data.validation:
            platform = mods["_platform_index"](full_data, slide.platform)
            tissue = full_data.tissues.index(slide.tissue)
            for part in ("train", "calibration", "evaluation"):
                coords = getattr(slide, f"{part}_x")
                pred = ridge.predict(_design(coords, platform, tissue, len(full_data.platforms), len(full_data.tissues))).astype(np.float32)
                setattr(slide, f"predicted_{part}_library", pred)

    fit_nuisance_real_only(data)

    # Also evaluate exact frozen MODEL_CURATED_68 on the 5/6 locally available fixed validation slides
    print("2. Auditing MODEL_CURATED_68 on the 5 locally available fixed validation slides...", flush=True)
    dev_rows = []
    for seed in SEEDS:
        item = curated_freeze[seed]
        cfg = json.loads(Path(item["config_path"]).read_text())
        model = mods["FullSMFVI30"](len(features), cfg["variant"], len(data.training), len(data.platforms))
        model.load_state_dict(torch.load(item["checkpoint_path"], map_location="cpu", weights_only=True))
        model.eval()
        for slide in data.validation:
            if slide.dataset in rcache.missing_counts:
                continue
            mean, _ = mods["predict_full_model"](model, data, slide, partition="evaluation", nuisance_policy=cfg["nuisance_policy"])
            truth = slide.evaluation_y.toarray().astype(np.float64)
            d = decompose_section(truth, mean, slide.feature_mask, slide.evaluation_x)
            d_clean = {k: v for k, v in d.items() if not k.endswith("_vec")}
            dev_rows.append({"model": "MODEL_CURATED_68", "seed": seed, "dataset": slide.dataset, "platform": slide.platform, **d_clean})
    dev_df = pd.DataFrame(dev_rows)
    dev_df.to_csv(OUT_DIR / "dev6_forensic_decomposition.csv", index=False)
    print("   Dev-6 MODEL_CURATED_68 summary:")
    print(dev_df.groupby("dataset")[["rmse", "rmse_flat_pred", "frac_mse_gene_mean", "frac_mse_spatial", "var_ratio_ratio_of_means", "var_ratio_median", "gene_pearson_macro", "moran_truth_top32", "moran_pred_top32"]].mean().to_string())

    # 3. Load all 25 GSE293065 osteosarcoma sections
    print("\n3. Auditing ALL 25 GSE293065 osteosarcoma sections (18 patients)...", flush=True)
    manifest = json.loads((GSE_COMPACT / "manifest.json").read_text())
    sections_meta = manifest["sections"]
    assert len(sections_meta) == 25

    if TISSUE not in data.tissues:
        data.tissues = (*data.tissues, TISSUE)

    # Preload compact arrays
    gse_arrays = {s["sample_accession"]: dict(np.load(s["npz"], allow_pickle=False)) for s in sections_meta}

    # Build two slide sets: exact support-only coord norm AND whole-slide coord norm
    slides_support = {}
    slides_whole = {}
    coord_extrap_stats = []
    for seed in SEEDS:
        for s in sections_meta:
            gsm = s["sample_accession"]
            b_sup = build_gse_slide(mods["Full30Slide"], gse_arrays[gsm], gsm, seed, coord_norm_mode="support")
            b_whl = build_gse_slide(mods["Full30Slide"], gse_arrays[gsm], gsm, seed, coord_norm_mode="whole_slide")
            slides_support[(seed, gsm)] = b_sup
            slides_whole[(seed, gsm)] = b_whl
            if seed == 101:
                ex = b_sup["eval_xy_scaled"][:, 0]
                coord_extrap_stats.append({
                    "sample_accession": gsm,
                    "donor_group": s["donor_group"],
                    "support_norm_eval_x_min": float(ex.min()),
                    "support_norm_eval_x_max": float(ex.max()),
                    "whole_norm_eval_x_min": float(b_whl["eval_xy_scaled"][:, 0].min()),
                    "whole_norm_eval_x_max": float(b_whl["eval_xy_scaled"][:, 0].max()),
                })
            data.validation.append(b_sup["slide"])
            data.validation.append(b_whl["slide"])

    fit_nuisance_real_only(data)
    coord_df = pd.DataFrame(coord_extrap_stats)
    coord_df.to_csv(OUT_DIR / "gse293065_coord_extrapolation.csv", index=False)
    print(f"   Coordinate extrapolation check (support-only norm): eval x range = [{coord_df['support_norm_eval_x_min'].mean():.3f}, {coord_df['support_norm_eval_x_max'].mean():.3f}] vs whole-slide [{coord_df['whole_norm_eval_x_min'].mean():.3f}, {coord_df['whole_norm_eval_x_max'].mean():.3f}]", flush=True)

    # Load all 3 frozen checkpoints
    models = {}
    cfgs = {}
    for seed in SEEDS:
        item = curated_freeze[seed]
        cfg = json.loads(Path(item["config_path"]).read_text())
        m = mods["FullSMFVI30"](len(features), cfg["variant"], len(data.training), len(data.platforms))
        m.load_state_dict(torch.load(item["checkpoint_path"], map_location="cpu", weights_only=True))
        m.eval()
        models[seed] = m
        cfgs[seed] = cfg

    # Run all diagnostic conditions on all 25 sections x 3 seeds
    conditions = [
        ("frozen_exact", "support", "predicted", False),
        ("whole_slide_coord_norm", "whole_slide", "predicted", False),
        ("nuisance_none", "support", "none", False),
        ("nuisance_const_support", "support", "support_derived", False),
        ("nuisance_oracle_lib", "support", "oracle", False),
        ("coords_frozen_nuisance_only", "support", "predicted", True),
        ("both_frozen_constant", "support", "support_derived", True),
    ]

    all_rows = []
    # Keep per-section gene-mean vectors for exact global-vs-section decomposition on frozen_exact
    global_t_means = {seed: [] for seed in SEEDS}
    global_p_means = {seed: [] for seed in SEEDS}
    # Keep one representative high-spot section for spatial heatmap visualization
    heatmap_cache = {}
    heatmap_targets = ("GSM8875083", "GSM8875084", "GSM8875096")

    for seed in SEEDS:
        model = models[seed]
        for s in sections_meta:
            gsm = s["sample_accession"]
            donor = s["donor_group"]
            b_sup = slides_support[(seed, gsm)]
            b_whl = slides_whole[(seed, gsm)]
            obs = b_sup["observed_mask"]
            truth = b_sup["target"]
            eval_xy = b_sup["eval_xy_native"]
            smed = b_sup["support_median"]

            for cond_name, norm_mode, n_pol, freeze_c in conditions:
                bundle = b_sup if norm_mode == "support" else b_whl
                raw_m, _ = predict_with_ablation(
                    mods, model, data, bundle["slide"],
                    nuisance_policy=n_pol, freeze_coords=freeze_c
                )
                pred = transform_to_support_median(raw_m, smed)
                dec = decompose_section(truth, pred, obs, eval_xy)
                if cond_name == "frozen_exact":
                    # Store on full 512 axis (with NaN for missing) for cross-section global decomposition
                    t_full = np.full(512, np.nan)
                    p_full = np.full(512, np.nan)
                    t_full[obs] = dec["t_mean_vec"]
                    p_full[obs] = dec["p_mean_vec"]
                    global_t_means[seed].append(t_full)
                    global_p_means[seed].append(p_full)
                    if seed == 101 and gsm in heatmap_targets:
                        heatmap_cache[gsm] = {
                            "donor": donor,
                            "eval_xy": eval_xy,
                            "support_xy": b_sup["support_xy_native"],
                            "truth": truth,
                            "pred": pred,
                            "support_expr": b_sup["support_expr"],
                            "obs": obs,
                        }
                dec_clean = {k: v for k, v in dec.items() if not k.endswith("_vec")}
                all_rows.append({
                    "condition": cond_name,
                    "seed": seed,
                    "sample_accession": gsm,
                    "donor_group": donor,
                    **dec_clean,
                })

            # Diagnostic reference baselines using legitimate support spots ONLY (zero eval leakage!)
            sup_mean = b_sup["support_expr"].mean(axis=0, keepdims=True)
            pred_sup_mean = np.repeat(sup_mean, len(truth), axis=0)
            dec_sm = decompose_section(truth, pred_sup_mean, obs, eval_xy)
            all_rows.append({
                "condition": "ref_support_gene_mean",
                "seed": seed,
                "sample_accession": gsm,
                "donor_group": donor,
                **{k: v for k, v in dec_sm.items() if not k.endswith("_vec")},
            })

            pred_idw = idw_predict(b_sup["support_xy_native"], b_sup["support_expr"], eval_xy, k=8)
            dec_idw = decompose_section(truth, pred_idw, obs, eval_xy)
            all_rows.append({
                "condition": "ref_support_spatial_idw8",
                "seed": seed,
                "sample_accession": gsm,
                "donor_group": donor,
                **{k: v for k, v in dec_idw.items() if not k.endswith("_vec")},
            })
            if seed == 101 and gsm in heatmap_targets:
                heatmap_cache[gsm]["pred_idw"] = pred_idw

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_DIR / "gse293065_forensic_section_ablations.csv", index=False)

    # Aggregate to 18 patient groups (equal weight per section within patient, then equal weight per patient)
    metric_cols = [
        "rmse", "rmse_flat_pred", "mse_total", "mse_gene_mean", "mse_within_spatial",
        "frac_mse_gene_mean", "frac_mse_spatial",
        "mean_var_truth", "mean_var_pred", "var_ratio_ratio_of_means", "var_ratio_median", "var_ratio_mean",
        "flattened_pearson", "gene_mean_pearson", "gene_pearson_macro",
        "moran_truth_top32", "moran_pred_top32", "moran_abs_error", "spatial_preservation",
    ]
    pat_df = res_df.groupby(["condition", "seed", "donor_group"], as_index=False)[metric_cols].mean()
    pat_df.to_csv(OUT_DIR / "gse293065_forensic_patient_ablations.csv", index=False)

    summary = pat_df.groupby("condition")[metric_cols].mean()
    summary.to_csv(OUT_DIR / "gse293065_forensic_summary.csv")

    # Verify exact reproduction against official GSE293065_CONFIRMATORY_MODELS.csv
    fe = summary.loc["frozen_exact"]
    print("\n=== EXACT REPRODUCTION CHECK (MODEL_CURATED_68 on 25 sections / 18 patients) ===")
    print(f"Recomputed patient-macro RMSE:         {fe['rmse']:.6f}  (official: 0.461031)")
    print(f"Recomputed flattened Pearson:          {fe['flattened_pearson']:.6f}  (official: 0.503939)")
    print(f"Recomputed within-gene spatial r:      {fe['gene_pearson_macro']:.6f}  (official: 0.004361)")
    print(f"Recomputed Moran abs error:            {fe['moran_abs_error']:.6f}  (official: 0.760245)")
    print(f"Recomputed spatial preservation:       {fe['spatial_preservation']:.6f}  (official: -0.020767)")

    # Three-way orthogonal MSE decomposition across cohort (Global Mean Bias vs Section Mean Shift vs Within-Section Spatial)
    three_way = []
    for seed in SEEDS:
        T_mat = np.stack(global_t_means[seed], axis=0)  # (25, 512)
        P_mat = np.stack(global_p_means[seed], axis=0)  # (25, 512)
        valid_g = np.all(np.isfinite(T_mat), axis=0)
        T_v = T_mat[:, valid_g]
        P_v = P_mat[:, valid_g]
        t_glob = T_v.mean(axis=0, keepdims=True)
        p_glob = P_v.mean(axis=0, keepdims=True)
        mse_global_bias = float(np.mean(np.square(p_glob - t_glob)))
        mse_section_shift = float(np.mean(np.square((P_v - p_glob) - (T_v - t_glob))))
        mse_gene_mean_check = float(np.mean(np.square(P_v - T_v)))
        assert abs((mse_global_bias + mse_section_shift) - mse_gene_mean_check) < 1e-10
        sub = res_df[(res_df["condition"] == "frozen_exact") & (res_df["seed"] == seed)]
        mse_sp = float(sub["mse_within_spatial"].mean())
        mse_tot = mse_gene_mean_check + mse_sp
        three_way.append({
            "seed": seed,
            "mse_global_gene_bias": mse_global_bias,
            "mse_section_mean_shift": mse_section_shift,
            "mse_within_section_spatial": mse_sp,
            "mse_total_common_genes": mse_tot,
            "share_global_bias": mse_global_bias / mse_tot,
            "share_section_shift": mse_section_shift / mse_tot,
            "share_within_spatial": mse_sp / mse_tot,
        })
    three_way_df = pd.DataFrame(three_way)
    three_way_df.to_csv(OUT_DIR / "gse293065_three_way_mse_decomposition.csv", index=False)

    print("\n=== THREE-WAY ORTHOGONAL MSE DECOMPOSITION (frozen_exact across 501 common genes x 25 sections) ===")
    print(three_way_df.to_string(index=False))

    print("\n=== DIAGNOSTIC ABLATION SUMMARY (18-patient macro means across 3 seeds) ===")
    show_cols = [
        "rmse", "rmse_flat_pred", "mse_gene_mean", "mse_within_spatial",
        "var_ratio_ratio_of_means", "var_ratio_median",
        "flattened_pearson", "gene_pearson_macro",
        "moran_truth_top32", "moran_pred_top32", "moran_abs_error",
    ]
    print(summary[show_cols].to_string())

    # Variance attribution: how much of predicted spatial variance comes from coords vs predicted nuisance?
    v_full = summary.loc["frozen_exact", "mean_var_pred"]
    v_coords_only = summary.loc["nuisance_const_support", "mean_var_pred"]
    v_nuis_only = summary.loc["coords_frozen_nuisance_only", "mean_var_pred"]
    v_truth = summary.loc["frozen_exact", "mean_var_truth"]
    print("\n=== SPATIAL VARIANCE ATTRIBUTION (within-section gene variance) ===")
    print(f"True within-section spatial variance (mean across genes):      {v_truth:.6f}")
    print(f"Predicted variance (frozen_exact):                             {v_full:.6f} ({100*v_full/v_truth:.3f}% of truth)")
    print(f"Predicted variance (coords only, constant nuisance):           {v_coords_only:.6f} ({100*v_coords_only/v_full:.1f}% of pred var)")
    print(f"Predicted variance (nuisance only, frozen coords):             {v_nuis_only:.6f} ({100*v_nuis_only/v_full:.1f}% of pred var)")
    print(f"Predicted variance (whole-slide coord norm, no extrap bug):    {summary.loc['whole_slide_coord_norm', 'mean_var_pred']:.6f}")

    # 4. Generate Diagnostic Spatial Heatmaps of Top Spatially Variable Genes
    print("\n4. Generating diagnostic spatial heatmaps and forensic summary figures...", flush=True)
    rep_gsm = "GSM8875083"  # STUDY_DONOR_01, 3799 spots, 597 eval spots
    hc = heatmap_cache[rep_gsm]
    obs = hc["obs"]
    obs_names = [features[i] for i in range(512) if obs[i]]
    T = hc["truth"][:, obs]
    P = hc["pred"][:, obs]
    P_idw = hc["pred_idw"][:, obs]
    xy = hc["eval_xy"]
    nbrs = cKDTree(xy).query(xy, k=7)[1][:, 1:]
    # Pick top 4 spatially variable genes by Moran's I * variance among informative genes
    var_t = np.var(T, axis=0)
    mi_t = np.asarray([moran_i(T[:, g], nbrs) for g in range(T.shape[1])])
    score_sv = np.nan_to_num(mi_t, nan=0.0) * var_t
    top4 = np.argsort(score_sv)[-4:][::-1]

    fig, axes = plt.subplots(4, 4, figsize=(14, 13.5), constrained_layout=True)
    col_titles = [
        "Measured Truth\n(Evaluation Region)",
        "Frozen SMFVI Prediction\n(Shared Color Scale)",
        "Frozen SMFVI Prediction\n(Zoomed 50x to Expose Ramp)",
        "Support Spatial IDW-8\n(Legitimate Support Only)",
    ]
    for row_i, g_idx in enumerate(top4):
        gname = obs_names[g_idx]
        tv = T[:, g_idx]
        pv = P[:, g_idx]
        iv = P_idw[:, g_idx]
        vmin, vmax = float(np.quantile(tv, 0.02)), float(np.quantile(tv, 0.98))
        r_smfvi = safe_corr(tv, pv)
        r_idw = safe_corr(tv, iv)
        vr = float(np.var(pv) / max(np.var(tv), 1e-12))
        mt_g = moran_i(tv, nbrs)
        mp_g = moran_i(pv, nbrs)

        panels = [
            (tv, vmin, vmax, f"{gname}\nMoran I={mt_g:.2f}, SD={np.std(tv):.2f}"),
            (pv, vmin, vmax, f"r={r_smfvi:+.3f}, VarRatio={vr:.4f}\nSD={np.std(pv):.3f} (collapsed)"),
            (pv, float(pv.min()), float(pv.max()) + 1e-6, f"Zoomed [{pv.min():.3f}, {pv.max():.3f}]\nMoran I={mp_g:.3f} (smooth ramp)"),
            (iv, vmin, vmax, f"IDW-8 r={r_idw:+.3f}\nSD={np.std(iv):.2f}"),
        ]
        for col_i, (vals, lo, hi, subtitle) in enumerate(panels):
            ax = axes[row_i, col_i]
            sc = ax.scatter(xy[:, 0], -xy[:, 1], c=vals, s=11, cmap="viridis", vmin=lo, vmax=hi, linewidths=0)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(col_titles[col_i] + "\n" + subtitle, fontsize=9.5, fontweight="bold")
            else:
                ax.set_title(subtitle, fontsize=9)
            cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=7.5)
    fig.suptitle(
        f"Phase 0 Forensic Audit: Spatial Variance Collapse on Osteosarcoma Section {rep_gsm} ({hc['donor']})\n"
        "Frozen MODEL_CURATED_68 (Seed 101) — Flat on True Scale, Pure Coordinate/Nuisance Ramp on Zoomed Scale",
        fontsize=12, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig_phase0_spatial_heatmaps.png", dpi=200)
    fig.savefig(OUT_DIR / "fig_phase0_spatial_heatmaps.svg")
    plt.close(fig)

    # Forensic 4-panel summary figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

    # Panel A: Orthogonal 3-way MSE decomposition
    ax = axes[0, 0]
    tw_mean = three_way_df[["mse_global_gene_bias", "mse_section_mean_shift", "mse_within_section_spatial"]].mean()
    labels_a = ["Global Gene-Mean\nBias", "Per-Section\nMean Shift", "Within-Section\nSpatial Pattern"]
    vals_a = [tw_mean["mse_global_gene_bias"], tw_mean["mse_section_mean_shift"], tw_mean["mse_within_section_spatial"]]
    shares_a = [100 * v / sum(vals_a) for v in vals_a]
    colors_a = ["#3b82f6", "#f59e0b", "#ef4444"]
    bars = ax.bar(labels_a, vals_a, color=colors_a, edgecolor="black", linewidth=0.8)
    for b, v, s_pct in zip(bars, vals_a, shares_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}\n({s_pct:.1f}%)", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_ylabel("Mean Squared Error (log1p scale)")
    ax.set_title("A. Orthogonal MSE Decomposition (25 Sections, 501 Common Genes)", fontweight="bold")
    ax.set_ylim(0, max(vals_a) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Distribution of Within-Section Spatial Variance Ratio across 25 sections
    ax = axes[0, 1]
    fe_sec = res_df[res_df["condition"] == "frozen_exact"].groupby("sample_accession")["var_ratio_ratio_of_means"].mean()
    ax.hist(np.log10(np.maximum(fe_sec.values, 1e-8)), bins=12, color="#6366f1", edgecolor="black", alpha=0.85)
    ax.axvline(np.log10(fe_sec.median()), color="#dc2626", linestyle="--", linewidth=2, label=f"Median ratio = {fe_sec.median():.5f}")
    ax.axvline(0.0, color="black", linestyle=":", linewidth=1.5, label="Ideal ratio = 1.0 (log10=0)")
    ax.set_xlabel(r"$\log_{10}(\mathrm{Var}_s(\hat{x}) / \mathrm{Var}_s(x))$")
    ax.set_ylabel("Number of Sections (n=25)")
    ax.set_title("B. Severe Within-Section Spatial Variance Collapse", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel C: True vs Predicted Moran's I across all 25 sections
    ax = axes[1, 0]
    sec_mi = res_df[res_df["condition"] == "frozen_exact"].groupby("sample_accession")[["moran_truth_top32", "moran_pred_top32"]].mean()
    ax.scatter(sec_mi["moran_truth_top32"], sec_mi["moran_pred_top32"], s=55, color="#0ea5e9", edgecolor="black", alpha=0.9)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect calibration ($I_{pred}=I_{true}$)")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Measured Ground-Truth Moran's I (Top 32 HVGs)")
    ax.set_ylabel("Frozen SMFVI Predicted Moran's I")
    ax.set_title("C. Over-Smoothed Coordinate Ramp Signature ($I_{pred} \\approx 0.99$)", fontweight="bold")
    ax.annotate(
        f"Mean $I_{{pred}}$ = {sec_mi['moran_pred_top32'].mean():.3f}\nMean $I_{{true}}$ = {sec_mi['moran_truth_top32'].mean():.3f}\n|Diff| = {fe['moran_abs_error']:.3f}",
        xy=(sec_mi["moran_truth_top32"].mean(), sec_mi["moran_pred_top32"].mean()),
        xytext=(0.45, 0.55),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=9, bbox=dict(boxstyle="round", facecolor="#fef3c7", edgecolor="#d97706"),
    )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panel D: Zero-retraining ablation comparison (RMSE & Within-Gene Spatial r)
    ax = axes[1, 1]
    order = [
        ("frozen_exact", "Frozen Exact\n(Confirmatory)"),
        ("whole_slide_coord_norm", "Fix Coord Norm\n([0,1] Whole Slide)"),
        ("nuisance_const_support", "Const Nuisance\n(Coords Only)"),
        ("coords_frozen_nuisance_only", "Frozen Coords\n(Nuisance Only)"),
        ("nuisance_oracle_lib", "Oracle Library\n(Upper Bound)"),
        ("ref_support_gene_mean", "Support Gene\nMean (0% Spatial)"),
        ("ref_support_spatial_idw8", "Support Spatial\nIDW-8 (k=8)"),
    ]
    y_pos = np.arange(len(order))
    rmses = [summary.loc[k, "rmse"] for k, _ in order]
    rs = [summary.loc[k, "gene_pearson_macro"] for k, _ in order]
    bar_colors = ["#dc2626" if i == 0 else ("#16a34a" if i >= 5 else "#64748b") for i in range(len(order))]
    bars = ax.barh(y_pos, rmses, color=bar_colors, edgecolor="black", alpha=0.88)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in order], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("18-Patient Macro RMSE (lower is better)")
    ax.set_title("D. Zero-Retraining Causal Diagnostic Ablations", fontweight="bold")
    for i, (rmse_v, r_v) in enumerate(zip(rmses, rs)):
        r_str = "undef" if np.isnan(r_v) else f"r={r_v:+.3f}"
        ax.text(rmse_v + 0.008, i, f"{rmse_v:.4f} ({r_str})", va="center", fontsize=8)
    ax.set_xlim(0, max(rmses) * 1.38)
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Phase 0 Forensic Diagnosis of the 0.004 Patient Spatial Correlation in GSE293065 (25 Sections / 18 Patients)",
        fontsize=12.5, fontweight="bold",
    )
    fig.savefig(OUT_DIR / "fig_phase0_forensic_decomposition.png", dpi=200)
    fig.savefig(OUT_DIR / "fig_phase0_forensic_decomposition.svg")
    plt.close(fig)

    # Save machine-readable audit JSON
    audit_json = {
        "reproduction_check": {
            "patient_macro_rmse": float(fe["rmse"]),
            "official_rmse": 0.461031,
            "flattened_pearson": float(fe["flattened_pearson"]),
            "official_flattened_pearson": 0.503939,
            "gene_pearson_macro": float(fe["gene_pearson_macro"]),
            "official_gene_pearson_macro": 0.004361,
            "moran_abs_error": float(fe["moran_abs_error"]),
            "official_moran_abs_error": 0.760245,
        },
        "three_way_mse_mean": three_way_df.mean().to_dict(),
        "coord_extrapolation_mean": {
            "support_norm_eval_x_min": float(coord_df["support_norm_eval_x_min"].mean()),
            "support_norm_eval_x_max": float(coord_df["support_norm_eval_x_max"].mean()),
            "whole_norm_eval_x_min": float(coord_df["whole_norm_eval_x_min"].mean()),
            "whole_norm_eval_x_max": float(coord_df["whole_norm_eval_x_max"].mean()),
        },
        "spatial_variance_attribution": {
            "mean_var_truth": float(v_truth),
            "mean_var_pred_frozen": float(v_full),
            "var_ratio_frozen": float(v_full / v_truth),
            "mean_var_pred_coords_only": float(v_coords_only),
            "mean_var_pred_nuisance_only": float(v_nuis_only),
        },
        "top4_heatmap_genes_GSM8875083": [obs_names[i] for i in top4],
    }
    (OUT_DIR / "phase0_audit_summary.json").write_text(json.dumps(audit_json, indent=2), encoding="utf-8")
    print("\nDONE! Phase 0 outputs saved to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
