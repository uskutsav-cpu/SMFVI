"""Post-freeze scoring on native RNA. No fitted or tuned quantity returns to training."""
from __future__ import annotations

import numpy as np

from .. import smfvi_fast_ops as ops
from ..m5.panels import digest
from ..m5.scoring import correlations
from .data import MARKERS, SEEDS, WIDTHS
from .fit import MODELS

LANDMARKS = 160
ENDPOINTS = ("rmse", "spatial_r", "rho_fine", "h0_w1", "h1_w1", "fine_r", "partial_r",
             "within_r", "common_r", "energy_error")


def landmarks(xy, pitch, seed):
    """Round robin over shuffled 5-by-5 strata. Selection uses positions only."""
    strata, ids = np.unique(ops.grid(xy, 5 * pitch), axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(ids.ravel() == i)) for i in rng.permutation(len(strata))]
    chosen = [g[k] for k in range(max(map(len, groups))) for g in groups if k < len(g)]
    return np.sort(np.asarray(chosen[:min(LANDMARKS, len(xy) // 2)], dtype=np.int64))


def _energy(x):
    return np.sum(np.square(x), axis=0, dtype=np.float64)


def score(case, x, predictions):
    """Open hidden B once all methods and poisoned refits have finished."""
    if any(p.flags.writeable for p in predictions.values.values()):
        raise ValueError("Predictions must be frozen before scoring")
    truth = ops.as_float(case.b.read(x.panel.hidden))
    y = np.log1p(truth)
    sd = y.std(0)
    valid = np.ptp(truth, axis=0) > 0
    if not valid.any():
        raise ValueError("No variable target gene")
    z = (y - y.mean(0)) / np.where(valid, sd, 1.)
    z[:, ~valid] = 0.
    xy, pitch = x.b_xy, x.b_pitch
    common = np.isin(x.panel.hidden, case.names[max(WIDTHS):]) & valid
    marker = {g: x.panel.hidden.index(g) for g in MARKERS[case.tissue]}
    if not common.any() or not all(valid[j] for j in marker.values()):
        raise ValueError("Unscorable common panel or hallmark")
    ids = landmarks(xy, pitch, case.seed)
    keep = {m: pred[:, valid] for m, pred in predictions.values.items()}
    topo, delta, bars = ops.topology(xy, z[:, valid], keep, pitch, ids)
    lattice = ops.lattice(xy, pitch)
    depth = np.log1p(x.b_x.sum(axis=1, keepdims=True))
    depth -= depth.mean(0)
    depth /= max(float(np.linalg.norm(depth)), 1e-8)

    def components(v):
        high = ops.fine_band(lattice, v, case.factor)
        within = v - ops.project_blocks(xy, x.a_pitch, v)
        partial = v - depth @ (depth.T @ v)
        return dict(spatial_r=v, fine_r=high, within_r=within, partial_r=partial)

    ref = components(z)
    truth_energy = _energy(ref["fine_r"])
    metrics, genes = {}, {}
    for method, predicted in predictions.values.items():
        fields = components(predicted)
        scores = {k: correlations(ref[k], v) for k, v in fields.items()}
        scores["rmse"] = np.sqrt(_energy(predicted - z) / len(z))
        energy = _energy(fields["fine_r"])
        ratio = float(energy[valid].sum() / truth_energy[valid].sum())
        totals = {k: float(v[valid].mean(dtype=np.float64)) for k, v in scores.items()}
        values = {g: float(scores["spatial_r"][j]) for g, j in marker.items()}
        h0, h1 = topo[method]
        totals.update(rho_fine=ratio, energy_error=abs(ratio - 1), h0_w1=h0, h1_w1=h1,
                      common_r=float(scores["spatial_r"][common].mean(dtype=np.float64)))
        if not np.isfinite(list(totals.values()) + list(values.values())).all():
            raise ArithmeticError("Non-finite measurement")
        metrics[method] = dict(totals, marker_r=values)
        genes[method] = {k: v.tolist() for k, v in dict(scores, energy=energy).items()}

    # Publish all named marker maps for one fixed seed, with no per-model rescaling.
    maps = None
    if case.seed == SEEDS[0]:
        columns = list(marker.values())
        maps = np.stack([v[:, columns] for v in [z, *(predictions.values[k] for k in MODELS)]], axis=2)
    # M5's bound belongs to its truncated inverse. It cannot be tested against
    # a neural predictor. Preserve the historical double precision here.
    y64 = np.log1p(truth.astype(float))
    z64 = (y64 - y64.mean(0)) / np.where(valid, y64.std(0), 1.)
    inverse_rmse = np.sqrt(np.mean((predictions.inverse - z64)**2, axis=0))
    receipt = dict(truth_sha256=digest(truth), landmarks_sha256=digest(xy[ids]), landmark_ids=ids.tolist(),
                   inverse_rmse=inverse_rmse.tolist(),
                   delta=delta, reference_bars=bars, valid=valid.tolist(), truth_energy=truth_energy.tolist(),
                   n_scored=int(valid.sum()), genes=genes)
    return metrics, receipt, maps
