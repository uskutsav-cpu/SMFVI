"""Prespecified scoring and expression-decile controls. No patient label arguments."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from hashlib import sha256

import numpy as np

from .common import check
from .lock import RULES


def standard(x):
    x = np.asarray(x, float)
    scale = x.std(axis=-1, ddof=1, keepdims=True)
    check(np.isfinite(x).all() and np.all(scale > 1e-12), "invalid or constant expression")
    return (x - x.mean(axis=-1, keepdims=True)) / scale


def symbol_key(symbol):
    return str(symbol).strip().upper()


def panel_matrix(symbols, expression, panel):
    """Join on uppercase keys, retaining the discovery spelling and the locked slot order."""
    symbols = [symbol_key(x) for x in symbols]
    check(len(set(symbols)) == len(symbols) == len(expression), "resolve duplicate symbols first")
    official = {symbol_key(g): g for g in panel}
    check(len(panel) == len(official) == RULES["null_universe"], "wrong model universe")
    rows = {official[s]: a for s, a in zip(symbols, expression, strict=True) if s in official}
    genes = sorted(g for g in panel if g in rows and np.isfinite(rows[g]).all()
                   and np.std(rows[g], ddof=1) > 1e-12)
    check(len(genes) >= 50, "insufficient assay mapping")
    raw = np.asarray([rows[g] for g in genes], dtype=float)
    mean = raw.mean(-1)
    ranks = np.argsort(np.argsort(mean, kind="stable"), kind="stable")
    bins = ranks * RULES["expression_bins"] // len(genes)
    return dict(genes=np.asarray(genes), expr=standard(raw), average=mean, bins=bins, ranks=ranks)


def coverage(weights, panel):
    names = panel["genes"].tolist()
    genes = sorted(set(weights).intersection(names))
    mass = sum(abs(weights[g]) for g in genes)
    fractions = []
    for sign in (1, -1):
        arm = {g for g, w in weights.items() if sign*w > 0}
        if arm:
            fractions.append(len(set(genes) & arm) / len(arm))
    allowed = mass >= RULES["minimum_mass"] and min(fractions) >= RULES["minimum_arm_fraction"]
    return dict(matched=len(genes), locked=len(weights), mass=float(mass),
                minimum_arm=min(fractions), omitted=" ".join(sorted(set(weights)-set(genes))),
                eligible=bool(allowed))


def matched_draws(index, bins, count, rng):
    """Match each signed slot without replacement. Break equidistant ties at random."""
    candidates = np.setdiff1d(np.arange(len(bins)), index)
    check(len(candidates) >= len(index), "inadequate random gene pool")
    out = np.empty((count, len(index)), dtype=np.int32)
    unused = np.ones((count, len(candidates)), dtype=bool)
    for j, idx in enumerate(index):
        dist = np.abs(bins[candidates] - bins[idx])
        cost = np.where(unused, dist + rng.random(unused.shape), np.inf)
        pick = cost.argmin(1)
        out[:, j] = candidates[pick]
        unused[np.arange(count), pick] = False
    check(not np.isin(out, index).any() and
          (np.diff(np.sort(out, axis=1), axis=1) > 0).all(), "overlapping control genes")
    return out


def score(panel, weights, cohort, name):
    info = coverage(weights, panel)
    check(info["eligible"], f"{cohort} {name} failed prespecified coverage")
    index = np.flatnonzero(np.isin(panel["genes"], list(weights)))
    w = np.array([weights[g] for g in panel["genes"][index]])
    code = sha256(f"M6|{cohort}|{name}".encode()).hexdigest()
    seed = int(code[:16], 16)
    x, n = panel["expr"], RULES["permutations"]
    draws = matched_draws(index, panel["bins"], n, np.random.default_rng(seed))
    observed = standard(w @ x[index])
    random = standard(np.einsum("k,bkn->bn", w, x[draws]))
    delta = panel["average"][draws] - panel["average"][index]
    info.update(seed_hex=code[:16], n_draws=n,
                draw_sha256=sha256(np.ascontiguousarray(draws, dtype="<i4").tobytes()).hexdigest(),
                fraction_exact_bin=float(np.mean(panel["bins"][draws] == panel["bins"][index])),
                mean_abs_rank_gap=float(np.mean(np.abs(panel["ranks"][draws] -
                                                        panel["ranks"][index]))/len(x)),
                mean_expression_gap=float(delta.mean()), mean_abs_expression_gap=float(np.abs(delta).mean()))
    return observed, random, info, draws


def empirical(observed, null, center=0.):
    values = np.asarray(null)
    check(len(values) == RULES["permutations"], "incomplete random controls")
    finite = np.isfinite(values)
    # A non-estimable numerical null cannot silently lower the tail probability.
    hits = (~finite) | (np.abs(values-center) >= abs(observed-center)-1e-12)
    q = np.quantile(values[finite], [.025, .5, .975])
    return dict(observed=float(observed), n=len(values), failed=int((~finite).sum()),
                extreme=int(hits.sum()), empirical_p=float((1 + hits.sum())/(1 + len(values))),
                null_lower=float(q[0]), null_median=float(q[1]), null_upper=float(q[2]))
