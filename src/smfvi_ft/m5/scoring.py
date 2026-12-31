"""Post-prediction scoring. Truth is transformed here, never in the
estimator. Coordinate-only filters are identical for every method and
overlap width. Gene-level values retain constant genes with a validity flag.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .design import HEAT_ORDER, detail, graph_for


def center(x):
    return x - x.mean(axis=0, keepdims=True)


def correlations(x, y):
    """Column-wise Pearson. A constant prediction contributes zero correlation."""
    u, v = center(x), center(y)
    den = np.linalg.norm(u, axis=0) * np.linalg.norm(v, axis=0)
    num = np.einsum("ij,ij->j", u, v)
    return np.clip(np.divide(num, den, out=np.zeros_like(num), where=den > 1e-10), -1., 1.)


def _within(xy, block_um):
    ids = np.floor(xy / block_um).astype(np.int64)
    _, groups = np.unique(ids, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    g = sparse.csr_matrix((np.ones(len(groups)), (np.arange(len(groups)), groups)))
    count = np.asarray(g.sum(0)).reshape(-1, 1)
    return lambda x: x - g @ ((g.T @ x) / count)


def score(truth, predictions, xy, depth, pitch, block_um, *, chunk=8):
    """Report all methods on one common set of spatially variable query genes.

    Truth is log1p(raw count) with a per-gene z-score for RMSE. This is
    invariant to the *choice of overlap panel*. Predictions are already in
    A-standardized units and are not recalibrated on B.
    """
    if (truth.ndim != 2 or not np.isfinite(truth).all() or truth.min() < 0
            or len(xy) != len(truth) or depth.shape != (len(truth),)):
        raise ValueError("Invalid score-only observations")
    y = np.log1p(truth)
    scale = y.std(0)
    valid = scale > 1e-10
    if not valid.any():
        raise ValueError("No variable gene to score")
    z = center(y) / np.where(valid, scale, 1.)
    graph = graph_for(xy, np.zeros((len(xy), 1)), pitch)
    # Regress out only observable panel depth for the sensitivity analysis.
    log_depth = center(np.log1p(depth[:, None]))
    unit = log_depth / max(float(np.linalg.norm(log_depth)), 1e-12)
    within = _within(xy, block_um)

    def components(a):
        residual = a - unit @ (unit.T @ a)
        return dict(r=a, partial_r=residual, within_r=within(a), fine_r=detail(graph, a),
                    coarse_r=graph.heat(a, time=4., order=HEAT_ORDER))

    # Streaming over genes bounds memory on whole slides. The same operator
    # is applied to each column, with no caching of an N-by-N filter.
    if chunk is not None and (not isinstance(chunk, int) or chunk < 1):
        raise ValueError("Invalid scoring chunk")
    step = truth.shape[1] if len(truth) <= 8192 or chunk is None else chunk
    for method, pred in predictions.items():
        if pred.shape != z.shape or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions from {method}")
    parts = {method: [] for method in predictions}
    for start in range(0, z.shape[1], step):
        sl = slice(start, start + step)
        ref = components(z[:, sl])
        amp = np.linalg.norm(ref["fine_r"], axis=0)
        for method, pred in predictions.items():
            fields = components(np.asarray(pred[:, sl], dtype=np.float64))
            genes = {k: correlations(ref[k], v) for k, v in fields.items()}
            genes["rmse_z"] = np.sqrt(np.mean((z[:, sl] - pred[:, sl]) ** 2, axis=0))
            genes["fine_amplitude"] = np.divide(
                np.linalg.norm(fields["fine_r"], axis=0), amp,
                out=np.zeros_like(amp), where=amp > 1e-10)
            parts[method].append(genes)
    rows = {}
    for method, pieces in parts.items():
        genes = {k: np.concatenate([piece[k] for piece in pieces]) for k in pieces[0]}
        summary = {k: float(v[valid].mean()) for k, v in genes.items()}
        summary.update(n_scored=int(valid.sum()), n_eval=len(z))
        rows[method] = (summary, dict(genes, variable=valid))
    return rows, z
