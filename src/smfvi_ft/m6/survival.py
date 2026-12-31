"""Outcome summaries and a batched univariate Efron solver for matched nulls.

Actual Cox fits and proportional hazards tests use R survival. This small
independent implementation checks the univariate fits and evaluates nulls
under exactly the same tied-death convention.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import numpy as np
from scipy.stats import chi2, mannwhitneyu, norm, rankdata

from .common import check


def outcome(time, event):
    t, e = np.asarray(time, float), np.asarray(event)
    check(t.ndim == e.ndim == 1 and len(t) == len(e) and np.isfinite(t).all() and
          (t >= 0).all() and np.isin(e, [0, 1]).all() and e.sum() > 0, "invalid survival endpoint")
    return t, e.astype(bool)


def c_index(time, event, risk):
    """High means higher risk. Event/censor ties count, two deaths tied in time do not."""
    t, e = outcome(time, event)
    a = np.asarray(risk, float)
    check(a.shape == t.shape and np.isfinite(a).all(), "invalid risk")
    pairs = e[:, None] & ((t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & ~e[None, :]))
    check(pairs.any(), "no comparable pairs")
    return float(.5 + .5 * np.sign((a[:, None] - a[None, :])[pairs]).mean())


def efron_risks(t, e):
    """One denominator per death, ordered by time and fraction removed in a tie."""
    deaths = np.sort(t[e])
    starts = np.searchsorted(deaths, deaths, side="left")
    sizes = np.searchsorted(deaths, deaths, side="right") - starts
    weights = (t[None, :] >= deaths[:, None]).astype(float)
    tied = (t[None, :] == deaths[:, None]) & e[None, :]
    weights -= ((np.arange(len(starts)) - starts) / sizes)[:, None] * tied
    return weights


def cox_batch(time, event, x):
    """Rows are pre-standardized continuous scores. Invalid estimates stay missing."""
    t, e = outcome(time, event)
    a = np.atleast_2d(np.asarray(x, float))
    check(a.shape[1] == len(t) and np.isfinite(a).all(), "score matrix")
    risks = efron_risks(t, e).T.copy()
    target = a[:, e].sum(1)
    beta = np.zeros(len(a))
    converged = np.zeros(len(a), bool)
    valid = a.std(1) > 1e-10
    for _ in range(80):
        linear = beta[:, None] * a
        w = np.exp(linear-linear.max(1)[:, None])
        total = w @ risks
        valid &= total.min(1) > 1e-250
        total[~valid] = 1.
        first = (w*a) @ risks / total
        info = ((w*a*a) @ risks / total - first**2).sum(1)
        gradient = target - first.sum(1)
        valid &= (info > 1e-10) & (np.abs(beta) < 40)
        step = np.divide(gradient, info, out=np.zeros_like(info), where=valid)
        converged |= valid & (np.abs(step) < 1e-10)
        if (converged | ~valid).all():
            break
        active = valid & ~converged
        beta[active] += np.clip(step[active], -1., 1.)
    use = valid & converged
    se = np.full(len(a), np.nan)
    se[use] = 1/np.sqrt(info[use])
    beta[~use] = np.nan
    return beta, se, beta/se


def strata(score):
    x = np.asarray(score, float)
    check(np.isfinite(x).all() and x.std() > 0, "constant or missing signature")
    cut = np.quantile(x, [1/3, .5, 2/3], method="linear")
    return (x > cut[1]).astype(int), np.searchsorted(cut[[0, 2]], x, side="left"), cut


def logrank(time, event, group):
    """Hypergeometric death-time covariance, including tied failures and censoring."""
    t, e = outcome(time, event)
    _, g = np.unique(group, return_inverse=True)
    k = g.max()+1
    check(k >= 2 and len(g) == len(t), "empty strata")
    obs = np.zeros(k)
    var = np.zeros((k, k))
    for at in np.unique(t[e]):
        risk = np.bincount(g[t >= at], minlength=k)
        failures = np.bincount(g[(t == at) & e], minlength=k)
        n, d = risk.sum(), failures.sum()
        p = risk/n
        obs += failures - d*p
        if n > 1:
            var += d * (n-d)/(n-1) * (np.diag(p) - np.outer(p, p))
    rank = np.linalg.matrix_rank(var, tol=1e-10)
    check(rank == k-1, "non-estimable log-rank contrast")
    stat = float(obs[:-1] @ np.linalg.solve(var[:-1, :-1], obs[:-1]))
    ordinal = np.arange(k, dtype=float)
    z = float(ordinal @ obs / np.sqrt(ordinal @ var @ ordinal))
    return dict(chisq=stat, df=int(rank), p=float(chi2.sf(stat, rank)),
                trend_z=z, trend_p=float(2 * norm.sf(abs(z))))


def km_curve(time, event):
    """Post-step KM curve, Greenwood log-log limits and pre-event numbers at risk."""
    t = np.asarray(time, float)
    e = np.asarray(event, int)
    check(len(t) == len(e) and len(t) > 0 and np.isin(e, (0, 1)).all(), "empty curve")
    probability, greenwood = 1., 0.
    rows = []
    for at in np.unique(t):
        n = int((t >= at).sum())
        d = int(e[t == at].sum())
        c = int((t == at).sum()) - d
        probability *= (n-d)/n
        if 0 < probability < 1:
            greenwood += d/(n*(n-d))
            span = norm.ppf(.975)*np.sqrt(greenwood)/abs(np.log(probability))
            mid = np.log(-np.log(probability))
            lo, hi = np.exp(-np.exp([mid+span, mid-span]))
        else:
            lo = hi = probability
        rows.append(dict(time=float(at), risk=n, deaths=d, censored=c, survival=probability,
                         lower=float(lo), upper=float(hi)))
    return rows


def auc_batch(case, scores):
    """Directional empirical AUC. Scores increase towards the positive class."""
    x = np.atleast_2d(scores)
    l = np.asarray(case)
    check(x.shape[1] == len(l) and set(l) == {0, 1} and np.isfinite(x).all(), "case/score axis")
    n = l.sum()
    ranks = rankdata(x, axis=1, method="average")
    return (ranks[:, l == 1].sum(1) - n*(n+1)/2) / (n*(len(l)-n))


def metastasis(case, scores):
    x = np.asarray(scores)
    case = np.asarray(case)
    auc = float(auc_batch(case, x)[0])
    pos, neg = x[case == 1], x[case == 0]
    u = mannwhitneyu(pos, neg, alternative="two-sided", use_continuity=True, method="asymptotic")
    check(np.isclose(u.statistic/(len(pos)*len(neg)), auc), "Mann-Whitney direction")
    comp = (np.sign(pos[:, None] - neg[None, :])+1)*.5
    # Nonparametric DeLong variance for one ROC curve, bounded normal interval.
    se = np.sqrt(comp.mean(0).var(ddof=1)/len(neg) + comp.mean(1).var(ddof=1)/len(pos))
    lo, hi = np.clip(auc + norm.ppf(.975)*np.array([-se, se]), 0., 1.)
    return dict(cases=len(pos), controls=len(neg), auc=auc, lower=float(lo), upper=float(hi),
                mann_whitney_u=float(u.statistic), p=float(u.pvalue))


def paired_discrimination(scores, *, seed, time=None, event=None, case=None):
    """Paired patient bootstrap of fixed-direction C or AUC. No marker or Cox refit.

    A multinomial draw counts how often each patient appears in a resample.
    The product of two counts gives the multiplicity of that pair. AUC draws
    preserve the original numbers of cases and controls in an outcome-selected
    study. Intervals are descriptive, conditional on each scored cohort.
    """
    rng = np.random.default_rng(seed)
    reps = 2000
    if case is None:
        t, e = outcome(time, event)
        n = len(t)
        pairs = e[:, None] & ((t[:, None] < t[None, :]) |
                             ((t[:, None] == t[None, :]) & ~e[None, :]))
        groups = [np.arange(n)]
    else:
        y = np.asarray(case)
        check(set(y) == {0, 1} and time is None and event is None, "binary outcome required")
        n = len(y)
        pairs = (y[:, None] == 1) & (y[None, :] == 0)
        groups = [np.flatnonzero(y == i) for i in (0, 1)]
    check(pairs.any(), "no comparable pairs")
    freq = np.ones((reps+1, n), float)
    for idx in groups:
        freq[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1./len(idx)), size=reps)

    def aggregate(matrix):
        return np.sum((freq @ matrix) * freq, axis=1)

    denom = aggregate(pairs)
    valid = denom > 0
    check(valid[0] and valid.sum() > .99*reps, "too few informative resamples")
    values = {}
    for name, raw in scores.items():
        v = np.asarray(raw, float)
        check(v.shape == (n,) and np.isfinite(v).all(), "pairing axis")
        credit = (1+np.sign(v[:, None]-v[None, :])) * .5
        values[name] = aggregate(pairs * credit)[valid] / denom[valid]
        point = c_index(time, event, v) if case is None else auc_batch(case, v)[0]
        check(np.isclose(values[name][0], point), "paired estimator disagrees")
    out = {}
    for name, v in values.items():
        row = dict(n=n, seed=seed, resamples=reps, informative=len(v)-1)
        for key, data in (("fixed", v), ("minus_proliferation", v-values["Proliferation"]),
                          ("gf_minus_score", values.get("SMFVI_GF", np.full_like(v, np.nan))-v)):
            if np.isfinite(data).all():
                low, high = np.quantile(data[1:], [.025, .975])
                row.update({key: data[0], key+"_lo": low, key+"_hi": high})
            else:
                row.update({key: None, key+"_lo": None, key+"_hi": None})
        out[name] = row
    return out
