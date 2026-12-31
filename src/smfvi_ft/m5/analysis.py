"""Equal-weight experimental units and paired inference for the M5 experiments."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from .fit import GF, MOSAIC, RIDGE

ENDPOINTS = ("r", "partial_r", "within_r", "fine_r")
METRICS = (*ENDPOINTS, "coarse_r", "rmse_z", "fine_amplitude")
GROUP = ["study", "factor", "width"]
BOOTSTRAPS = 20_000
BOOT_SEED = 20261231


def aggregate(scores):
    """Seeds/folds → assay → specimen/donor → study. Never pool positions."""
    keys = [*GROUP, "method", "unit"]
    by_assay = scores.groupby(keys + ["slide"], sort=True, observed=True)
    assays = by_assay[list(METRICS)].mean()
    assays["n_designs"] = by_assay.size()
    assays = assays.reset_index()
    by_unit = assays.groupby(keys, sort=True, observed=True)
    units = by_unit[list(METRICS)].mean()
    units["n_assays"] = by_unit.size()
    units["n_designs"] = by_unit.n_designs.sum()
    units = units.reset_index()
    rows = []
    groups = GROUP + ["method"]
    for group, frame in units.groupby(groups, sort=True, observed=True):
        row = dict(zip(groups, group, strict=True))
        row.update(n_units=len(frame), n_assays=int(frame.n_assays.sum()),
                   n_designs=int(frame.n_designs.sum()))
        values = frame.sort_values("unit")[list(METRICS)].to_numpy()
        for k, value in zip(METRICS, values.mean(0), strict=True):
            row[k] = float(value)
        # Use the same draws for every method and endpoint on these units.
        draws = resample_indices(len(frame))
        for i, name in enumerate(ENDPOINTS):
            lo, hi = np.quantile(values[:, i][draws].mean(1), [.025, .975])
            row[name + "_lo"], row[name + "_hi"] = float(lo), float(hi)
        rows.append(row)
    return assays, units, pd.DataFrame(rows)


def resample_indices(n):
    return np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOTSTRAPS, n))


def exact_paired(differences):
    """All 2^n signs under the paired sign-exchangeability null, including ties."""
    x = np.asarray(differences, dtype=np.float64)
    if x.ndim != 1 or not 0 < len(x) <= 18 or not np.isfinite(x).all():
        raise ValueError("Expected 1 to 18 finite, independent unit differences")
    signs = np.array(list(product((-1., 1.), repeat=len(x))))
    stats = np.abs((signs * x).mean(1))
    return float(np.mean(stats >= abs(x.mean())))


def holm(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not len(p) or not np.all((0 <= p) & (p <= 1)):
        raise ValueError("Expected a family of probabilities")
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p)
    adj[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adj


def primary_tests(units):
    """One family of eight paired comparisons on six independent specimen labels."""
    rows = []
    df = units[(units.study == "cross") & (units.width == 256)]
    draws = resample_indices(6)
    for metric in ENDPOINTS:
        pair = df.pivot(index="unit", columns="method", values=metric).sort_index()
        for baseline in (RIDGE, MOSAIC):
            d = (pair[GF] - pair[baseline]).to_numpy()
            if len(d) != 6 or not np.isfinite(d).all():
                raise ValueError("Unpaired or missing specimen")
            lo, hi = np.quantile(d[draws].mean(1), [.025, .975])
            rows.append(dict(method=GF, baseline=baseline, endpoint=metric,
                             n_specimens=len(d), wins=int((d > 0).sum()), difference=float(d.mean()),
                             ci_low=float(lo), ci_high=float(hi), sign_flips=2**len(d),
                             p_exact=exact_paired(d)))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_exact)
    return out
