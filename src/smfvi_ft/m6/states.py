"""Learn state profiles only on training patients, swap intact patient-site units."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from .common import CONTROL, LUNG, PRIMARY, check


def holm(values):
    p = np.asarray(values, dtype=float)
    check(p.ndim == 1 and np.all((0 <= p) & (p <= 1)), "invalid p-values")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def randomizations(keys):
    """All within-pair swaps times all allocations of singleton patients."""
    counts = Counter(k[0] for k in keys)
    check(len(set(keys)) == len(keys) and all(k[1] in (PRIMARY, LUNG) for k in keys),
          "expected one row per patient and site")
    y = np.array([s == LUNG for _, s in keys], dtype=int)
    paired = [[i for i, k in enumerate(keys) if k[0] == p] for p in sorted(counts) if counts[p] == 2]
    singles = [i for i, k in enumerate(keys) if counts[k[0]] == 1]
    labels = []
    for swaps in product([0, 1], repeat=len(paired)):
        for a in combinations(singles, int(y[singles].sum())):
            new = np.zeros(len(keys), dtype=int)
            for pair, swap in zip(paired, swaps, strict=True):
                new[pair[swap]] = 1
            new[list(a)] = 1
            labels.append(new)
    yperm = np.asarray(labels)
    fact = np.flatnonzero((yperm == y).all(axis=1))
    check(len(fact) == 1, "labels absent or repeated")
    yperm[[0, fact[0]]] = yperm[[fact[0], 0]]
    return yperm


def means(x, y):
    """Rows in x correspond to independent site units, columns in y to these rows."""
    pos = y @ x / y.sum(axis=1, keepdims=True)
    neg = (1-y) @ x / (1-y).sum(axis=1, keepdims=True)
    return pos, neg


def contrast_scores(area, labels, train):
    pos, neg = means(area[train], labels[:, train])
    d = pos - neg
    u = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    return u @ area[~train].T - np.sum(u * (pos+neg)/2, axis=1, keepdims=True)


def auc_per_row(scores, labels):
    """Mann–Whitney representation with half credit for exact ties."""
    pairs = labels[:, :, None] * (1-labels[:, None, :])
    diff = scores[:, :, None] - scores[:, None, :]
    return ((np.sign(diff)+1)*pairs).sum((1, 2)) / (2*pairs.sum((1, 2)))


def marker_weights(genes, loadings):
    """Symmetric mass, preserving direction. The sort is deterministic under ties."""
    check(len(genes) == len(loadings) and np.isfinite(loadings).all(), "bad marker axis")
    chosen = {}
    for sign in (1, -1):
        candidates = [i for i, x in enumerate(loadings) if sign*x > 0]
        keep = sorted(candidates, key=lambda i: (-sign*loadings[i], genes[i]))[:12]
        check(len(keep) == 12, "insufficient signed support")
        norm = float(np.abs(loadings[keep]).sum())
        for i in keep:
            chosen[str(genes[i])] = .5 * float(loadings[i]) / norm
    check(len(chosen) == 24 and not set(chosen).intersection(CONTROL), "invalid signed marker set")
    return chosen


@dataclass
class Fit:
    area: np.ndarray
    assignments: dict
    section_area: dict
    genes: np.ndarray
    centers: np.ndarray
    bulk: np.ndarray


class Discovery:
    """A patch has one vote per unit of area. Patients have equal training mass."""

    def __init__(self, sections, data, genes):
        self.info = {s["gsm"]: (s["patient_id"], s["lesion_site"]) for s in sections}
        self.genes = np.asarray(genes)
        self.data = data
        self.primary = [g for g, (_, s) in self.info.items() if s in (PRIMARY, LUNG)]
        self.keys = sorted(set(self.info[g] for g in self.primary))
        self.patients = np.asarray([p for p, _ in self.keys])
        self.labels = randomizations(self.keys)
        check(set(data) == set(self.info), "incomplete section series")

    def collapse(self, raw):
        return np.vstack([np.mean([raw[g] for g in self.primary if self.info[g] == key], 0)
                          for key in self.keys])

    def fit(self, exclude=None):
        selected = [g for g in self.primary if self.info[g][0] != exclude]
        n_sections = Counter(self.info[g][0] for g in selected)
        observed = np.array([np.max([self.data[g]["detect"] for g in selected
                                     if self.info[g][0] == p], 0) for p in n_sections])
        keep = ((observed >= .01).sum(0) >= 4) & ~np.isin(self.genes, CONTROL)
        check(keep.sum() >= 24, "insufficient common marker support")
        x = np.vstack([self.data[g]["profile"][:, keep] for g in selected])
        w = np.concatenate([self.data[g]["counts"] / (self.data[g]["counts"].sum() *
                            n_sections[self.info[g][0]]) for g in selected])
        check(np.isclose(w.sum(), len(n_sections)), "unequal patient weight")
        center = np.average(x, axis=0, weights=w)
        scale = np.maximum(np.sqrt(np.average((x-center)**2, axis=0, weights=w)), .1)
        km = KMeans(n_clusters=6, random_state=6006, n_init=20).fit((x-center)/scale, sample_weight=w)
        area, assignments = {}, {}
        for gsm, d in self.data.items():
            local = np.argmin(cdist((d["profile"][:, keep]-center)/scale, km.cluster_centers_), axis=1)
            assigned = np.r_[local, -1][d["patch_ids"]]
            area[gsm] = np.bincount(assigned[assigned >= 0], minlength=6) / len(assigned)
            assignments[gsm] = assigned.astype(np.int8)
        bulk = self.collapse({g: v["bulk"][keep] for g, v in self.data.items()})
        return Fit(self.collapse(area), assignments, area, self.genes[keep], km.cluster_centers_, bulk)

    def signature(self, fit, train, bulk=False):
        if bulk:
            x = fit.bulk[train]
            scale = np.maximum(x.std(0), .1)
            lung, primary = means((x-x.mean(0))/scale, self.labels[:1, train])
            vector = (lung-primary)[0]
        else:
            lung, primary = means(fit.area[train], self.labels[:1, train])
            vector = (lung-primary)[0] @ fit.centers
        return marker_weights(fit.genes, vector), vector

    def audit(self):
        fit = self.fit()
        n = len(self.keys)
        weights, vector = self.signature(fit, np.ones(n, bool))
        scores = np.zeros_like(self.labels, dtype=float)
        marker_counts = Counter()
        folds = []
        for p in sorted(set(self.patients)):
            train = self.patients != p
            inside = self.fit(exclude=p)
            scores[:, ~train] = contrast_scores(inside.area, self.labels, train)
            subset = self.signature(inside, train)[0]
            marker_counts.update((gene, np.sign(weight)) for gene, weight in subset.items())
            folds.append(dict(held_patient=p, training_patients=len(set(self.patients[train])),
                              training_genes=len(inside.genes), weights=subset))
        auc = auc_per_row(scores, self.labels)
        p_auc = np.mean(np.abs(auc-.5) >= abs(auc[0]-.5)-1e-12)
        lung, primary = means(fit.area, self.labels)
        differences = lung - primary
        maximum = np.max(np.abs(differences), axis=1)
        states = []
        for j in range(6):
            observed = abs(differences[0, j])
            closest = np.argsort(-fit.centers[j], kind="stable")[:5]
            states.append(dict(state=j+1, primary=primary[0, j], lung=lung[0, j],
                               difference=differences[0, j],
                               exact_p=np.mean(np.abs(differences[:, j]) >= observed-1e-12),
                               maxT_p=np.mean(maximum >= observed-1e-12),
                               leading_genes=" ".join(fit.genes[closest])))
        summary = dict(n_patients=len(folds), site_units=n, permutations=len(auc),
                       max_shift=maximum[0], maxT_p=np.mean(maximum >= maximum[0]-1e-12),
                       lopo_auc=auc[0], lopo_p=p_auc, eligible_genes=len(fit.genes))
        stability = {gene: marker_counts[(gene, np.sign(weight))] for gene, weight in weights.items()}
        return dict(fit=fit, weights=weights, vector=vector, scores=scores[0], folds=folds,
                    summary=summary, states=states, stability=stability, auc_null=auc, max_null=maximum)
