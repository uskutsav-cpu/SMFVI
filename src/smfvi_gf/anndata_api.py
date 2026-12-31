"""Fully observed AnnData / SpatialData interface to the paired SMFVI-GF engine."""

from __future__ import annotations

from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch
from scipy import sparse
from scipy.spatial import cKDTree

from smfvi_ft import __version__
from smfvi_ft.model_smfvi_gf import coupled_modality_diffusion

from ._engine import Inputs, Settings, infer, probe_gap, train
from ._runtime import peak_rss_gib


def sparse_coupled_diffusion(coords, features, *, sigma=2.2, k=20, delta=None, time=1.0, order=12):
    """Apply the canonical CSR Chebyshev heat operator to a compact feature matrix."""
    return coupled_modality_diffusion(
        coords,
        features,
        sigma=sigma,
        k=k,
        delta=delta,
        time=time,
        order=order,
        diffusion="chebyshev",
    )


class _Matrix:
    """Keep the primary matrix in its input storage class. Materialize only requested rows."""

    def __init__(self, data, n):
        if sparse.issparse(data):
            data = data.tocsr(copy=False)
            values = data.data
        else:
            data = np.asarray(data)
            values = data
        if (
            data.ndim != 2
            or data.shape[0] != n
            or not data.shape[1]
            or values.dtype.kind not in "iuf"
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected a finite real matrix with one row per spot")
        self.data = data
        self.shape = data.shape
        self.counts = values.min(initial=0) >= 0
        if self.counts:
            totals = np.asarray(data.sum(axis=1, dtype=np.float64)).ravel()
            self.scale = (1e4 / np.maximum(totals, 1)).astype(np.float32)

    def rows(self, ix):
        x = self.data[ix]
        if sparse.issparse(x):
            x = x.toarray()
        x = np.asarray(x, dtype=np.float32)
        if self.counts:
            x = np.log1p(x * self.scale[ix, None])
        return torch.from_numpy(np.ascontiguousarray(x))

    def inverse(self, x, ix):
        if self.counts:
            # Limit the fitted fraction of the library to [0,1] per gene.
            return np.expm1(np.clip(x, 0, np.float32(np.log1p(1e4)))) / self.scale[ix, None]
        return x


def _compact(matrix, cfg):
    """Bound the width of the dense focal signal even for RNA-only input."""
    n, d = matrix.shape
    width = min(32, d)
    projection = None
    if d > width:
        rng = np.random.default_rng(cfg.seed)
        projection = rng.standard_normal((d, width), dtype=np.float32) / np.sqrt(np.float32(d))
    out = np.empty((n, width), dtype=np.float32)
    for start in range(0, n, cfg.batch_size):
        ix = slice(start, start + cfg.batch_size)
        block = matrix.rows(ix).numpy()
        out[ix] = block if projection is None else block @ projection
    out -= out.mean(0, dtype=np.float64).astype(np.float32)
    out /= np.maximum(out.std(0, dtype=np.float64), 1e-4).astype(np.float32)
    return out


def _prepare(adata, spatial_key, batch_key, aux_key, adata_aux, layer, cfg):
    n = adata.n_obs
    if n < 2 or adata.n_vars < 1:
        raise ValueError("Expected at least two spots and one variable")
    xy = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    if xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError("Spatial coordinates must be a finite (n_obs, 2) array")
    normalized = (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-8)
    if batch_key is None:
        labels = np.zeros(n, dtype=np.int64)
    else:
        series = adata.obs[batch_key]
        if series.isna().any():
            raise ValueError("Missing batch label")
        labels = series.factorize(sort=False)[0].astype(np.int64)
    if aux_key is not None and adata_aux is not None:
        raise ValueError("Specify either aux_key or adata_aux")
    target = _Matrix(adata.X if layer is None else adata.layers[layer], n)
    if adata_aux is not None:
        if not adata.obs_names.equals(adata_aux.obs_names):
            raise ValueError("adata_aux must have the same observation names in the same order")
        companion = _Matrix(adata_aux.X, n)
        source = "adata_aux.X"
    elif aux_key is not None:
        companion = _Matrix(adata.obsm[aux_key], n)
        source = f"obsm/{aux_key}"
    else:
        companion = target
        source = "primary"
    focal = _compact(companion, cfg)
    sigma = cfg.sigma
    if sigma is None:
        distances = cKDTree(xy).query(xy, k=2, workers=1)[0][:, 1]
        positive = distances[distances > 0]
        sigma = 2.2 * float(np.median(positive)) if len(positive) else 1.0
    heat = sparse_coupled_diffusion(
        xy, focal, sigma=sigma, delta=cfg.delta, k=cfg.k, order=cfg.order, time=cfg.time
    )
    inputs = Inputs(
        torch.from_numpy(normalized.astype(np.float32)),
        torch.from_numpy(focal),
        torch.from_numpy(heat),
        torch.from_numpy(labels),
    )
    params = {k: v for k, v in asdict(cfg).items() if v is not None}
    params.update(
        sigma=sigma,
        diffusion="chebyshev",
        spatial_key=spatial_key,
        batch_key=batch_key or "",
        layer=layer or "",
        companion=source,
        companion_width=focal.shape[1],
        transform="log1p_cp10k" if target.counts else "identity",
    )
    return inputs, target, params


def fit_anndata(
    adata,
    spatial_key="spatial",
    batch_key=None,
    aux_key=None,
    adata_aux=None,
    layer=None,
    store_reconstructed=True,
    copy=False,
    **model_kwargs,
):
    """Train on fully observed spots and return the annotated AnnData.

    The default mutates the input. Pass copy=True to leave it untouched.
    Nonnegative matrices use log1p counts per 10,000 during fitting. The
    reconstructed layer is returned on the input scale. Signed real arrays
    are treated as already transformed. Companion measurements can come
    from obsm or a row-aligned AnnData. Without either, use the primary view.

    Keyword settings include epochs, batch_size, seed, latent_dim, hidden_dim,
    lr, k, sigma (coordinate units), delta, order, time, rff_features,
    hsic_weight, c1_guardrail, audit_rows and audit_steps. See Settings for defaults.
    """
    start = perf_counter()
    cfg = Settings(**model_kwargs)
    if adata.isbacked:
        raise ValueError("Load backed AnnData into memory before fitting")
    if adata.is_view and not copy:
        raise ValueError("Use copy=True to fit an AnnData view")
    if copy:
        adata = adata.copy()
    inputs, target, params = _prepare(adata, spatial_key, batch_key, aux_key, adata_aux, layer, cfg)
    prepared = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(cfg.seed))
        field, c1, training = train(inputs, target, cfg)
        trained = perf_counter()
        embedding, latent, reconstruction, audit = infer(
            field, inputs, target, cfg, c1, store_reconstructed
        )
        gap = probe_gap(field, inputs, target, cfg)
    adata.obsm["X_smfvi_gf"] = embedding
    adata.obsm["X_smfvi_gf_bio"] = latent
    if store_reconstructed:
        adata.layers["smfvi_gf_reconstructed"] = reconstruction
    elif "smfvi_gf_reconstructed" in adata.layers:
        del adata.layers["smfvi_gf_reconstructed"]
    end = perf_counter()
    params["store_reconstructed"] = bool(store_reconstructed)
    adata.uns["smfvi_gf"] = dict(
        version=__version__,
        hyperparams=params,
        c1_status=c1["status"],
        c1=c1,
        training=training,
        delta_id=gap,
        **audit,
        wall_clock_sec=end - start,
        peak_rss_gib=peak_rss_gib(),
        phase_seconds={
            "graph_chebyshev": prepared - start,
            "training": trained - prepared,
            "inference_audit": end - trained,
        },
    )
    return adata


def fit_spatialdata(sdata, table_key="table", spatial_key="spatial", **kwargs):
    """Fit and return the selected AnnData table. No import of spatialdata is required."""
    return fit_anndata(sdata.tables[table_key], spatial_key=spatial_key, **kwargs)


def audit_gauge_identifiability(adata, *, refit=False, **fit_kwargs):
    """Read the recorded audit or fit an unfitted table on a copy to compute it.

    The Delta_ID summary is a finite adversarial search, not an upper bound.
    Set refit=True to recompute the audit with new fit arguments.
    """
    fresh = refit or "smfvi_gf" not in adata.uns
    if fresh:
        adata = fit_anndata(adata, copy=True, store_reconstructed=False, **fit_kwargs)
    elif fit_kwargs:
        raise ValueError("Pass refit=True to change fit settings for an existing audit")
    result = adata.uns["smfvi_gf"]
    if int(result["c2nl_rows"]) != adata.n_obs:
        raise ValueError("Stored audit covers different rows. Refit this table.")
    return {
        "source": "fit" if fresh else "stored",
        "version": str(result["version"]),
        "c2nl_rows": int(result["c2nl_rows"]),
        "c2nl_max_abs_error": float(result["c2nl_max_abs_error"]),
        "c1_status": str(result["c1_status"]),
        "delta_id": {
            k: v.item() if isinstance(v, np.generic) else v for k, v in result["delta_id"].items()
        },
    }
