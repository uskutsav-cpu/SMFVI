"""Identical held-gene readouts, physical domains and patch profiles for all models."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from itertools import combinations
import json

import numpy as np
from scipy import sparse
from scipy.linalg import eigh, solve
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from ..m2.cache import read
from ..m2.protocol import Inputs, digest
from ..sparse_diffusion import build_coupled_graph
from .common import CACHE, OFFICIAL, RESULT, SEEDS, check, sha, zscore
from .smfvi_fast_ops import (chebyshev_bandpass_filter, fast_morans_i_sparse, fast_rff_hsic,
                             physical_adjacency, sparse_landmark_coupled_ph)
from .spatial_data import assay, observed, panels


def load_section(row):
    gsm = row["gsm"]
    with np.load(CACHE / "inputs" / f"{gsm}.npz", allow_pickle=False) as raw:
        x = Inputs.unpack(raw)
    check(digest(x.pack()) == row["input_sha256"], "bad input")
    a, b, held = panels()
    c, lib, mm = assay(gsm)
    check(np.array_equal(x.mm, mm[x.train].astype(np.float32)), "spot alignment")
    check(np.array_equal(c[x.train][:, np.r_[a, b]], np.c_[x.counts, x.raw[0]]), "gene alignment")
    check(np.array_equal(x.library, lib[x.train] - c[x.train][:, held].sum(1)), "library alignment")
    y = np.log1p(c[x.train][:, held] * (1e4 / x.library[:, None]))
    keep = (y > 0).mean(0) >= .01
    check(keep.sum() >= 3, "insufficient held-out assay")
    return x, y[:, keep]


def pca(x, d):
    a = np.asarray(x, dtype=float)
    a = a - a.mean(0)
    if a.shape[1] <= d:
        return a
    n = a.shape[1]
    v = eigh(a.T @ a, subset_by_index=(n-d, n-1))[1]
    return a @ v[:, ::-1]


def read_fits(x, row, model):
    if model == "PCA":
        return [pca(zscore(observed(x)), 16)], []
    arrays, ledger = [], []
    reference = json.loads((RESULT.parent / "m2/smoke_receipts.json").read_text())
    for seed in SEEDS:
        path = CACHE / model / f"{row['gsm']}_{seed}.npz"
        if model in OFFICIAL:
            meta, a = read(path)
            keys = ["source_sha256", "adapter_sha256", "runtime_sha256", "implementation", "versions"]
            if model == "SpaMosaic":
                keys.append("annoy_probe_sha256")
            check(all(meta[k] == reference[model][k] for k in keys), "official receipt mismatch")
        else:
            with np.load(path, allow_pickle=False) as f:
                a = dict(f)
            meta = json.loads(str(a.pop("metadata")))
            check(meta["payload_sha256"] == digest(a), "corrupt GF fit")
        check(meta["input_sha256"] == row["input_sha256"] and meta["model"] == model and
              meta["seed"] == seed and meta["gsm"] == row["gsm"], "fit key mismatch")
        check(all(v in (1, None) for v in meta["threads"].values()), "thread policy")
        check(np.array_equal(a["train_id"], x.train) and np.array_equal(a["coords_mm"], x.mm)
              and len(a["latent"]) == x.n and np.isfinite(a["latent"]).all(), "embedding alignment")
        arrays.append(a["latent"].astype(float))
        ledger.append(dict(meta, spots=x.n, dimension=arrays[-1].shape[1], sha256=sha(path)))
    return arrays, ledger


def folds(mm):
    """Five balanced groups of physical tiles. The buffer clears all first-ring edges."""
    tile = np.floor((mm.astype(float)+1e-6) / .5).astype(int)
    _, ids, counts = np.unique(tile, axis=0, return_inverse=True, return_counts=True)
    ids = ids.reshape(-1)
    capacity = np.zeros(5, int)
    partition = np.full(len(mm), -1, dtype=int)
    rng = np.random.default_rng(6005)
    for i in rng.permutation(len(counts)):
        fold = capacity.argmin()
        partition[ids == i] = fold
        capacity[fold] += counts[i]
    check(capacity.min() > 0, "empty tile fold")
    pairs = []
    for j in range(5):
        va = np.flatnonzero(partition == j)
        distance = cKDTree(mm[va]).query(mm, k=1, workers=1)[0]
        tr = np.flatnonzero(distance > .10001)
        check(len(tr) > 20 and not np.intersect1d(ids[tr], ids[va]).size, "tile leakage")
        pairs.append((tr, va))
    return pairs


def probe(z, y, pairs, graph):
    """Only apply trained linear maps to the withheld assay in each validation tile."""
    pred, base = np.zeros_like(y), np.zeros_like(y)
    z = np.asarray(z, float)
    for tr, va in pairs:
        u = (z - z[tr].mean(0)) / np.maximum(z[tr].std(0), 1e-8)
        mu = y[tr].mean(0)
        coefs = solve(u[tr].T @ u[tr] + 10. * np.eye(u.shape[1]),
                      u[tr].T @ (y[tr]-mu), assume_a="pos")
        pred[va], base[va] = u[va] @ coefs + mu, mu
    valid = (pred.std(0) > 1e-10) & (y.std(0) > 1e-10)
    check(valid.any(), "constant readout")
    cor = (zscore(pred[:, valid]) * zscore(y[:, valid])).mean(0)
    rel = np.sqrt(np.sum((pred-y)**2) / np.sum((base-y)**2))
    gap = np.abs(fast_morans_i_sparse(pred, graph)-fast_morans_i_sparse(y, graph))
    return pred, dict(pearson=float(cor.mean()), relative_rmse=float(rel),
                      measured=y.shape[1], defined=int(valid.sum()), moran_mae=float(np.nanmean(gap)))


def normalize_energy(x):
    x = x - x.mean(0)
    return x / max(np.sqrt(np.mean(np.sum(x*x, axis=1))), 1e-12)


def local_domains(z, mm):
    graph = build_coupled_graph(mm, z, sigma=.15, k=12)
    smooth = graph.heat(z, 2., order=20)
    band = chebyshev_bandpass_filter(graph, z)
    joint = np.c_[normalize_energy(smooth), .4 * normalize_energy(band)]
    classes = KMeans(n_clusters=6, n_init=20, random_state=6004).fit_predict(joint)
    return classes, float(np.sum(band**2) / np.sum(z**2))


def patches(classes, graph):
    i, j = graph.nonzero()
    keep = classes[i] == classes[j]
    g = sparse.csr_matrix((np.ones(keep.sum()), (i[keep], j[keep])), shape=graph.shape)
    n, ids = connected_components(g, directed=False)
    ok = np.bincount(ids) >= 7
    remap = np.full(n, -1, dtype=np.int32)
    remap[ok] = np.arange(ok.sum())
    check(ok.any(), "no connected domain")
    return remap[ids], float(keep.mean())


def patch_data(ids, x):
    c = np.c_[x.counts, x.raw[0]].astype(float)
    good = ids >= 0
    select = sparse.csr_matrix((np.ones(good.sum()), (ids[good], np.flatnonzero(good))),
                               shape=(ids.max()+1, len(ids)))
    lib = select @ x.library
    bulk = np.log1p(c.sum(0) * (1e4 / x.library.sum()))
    profiles = np.log1p((select @ c) * (1e4 / lib[:, None])) - bulk
    return dict(patch_ids=ids, counts=np.bincount(ids[good]), profile=profiles,
                bulk=bulk, detect=(c > 0).mean(0), train_id=x.train)


def evaluate(row, model):
    x, y = load_section(row)
    runs, receipts = read_fits(x, row, model)
    graph = physical_adjacency(x.mm)
    pairs = folds(x.mm)
    pred, seeds, classes = [], [], []
    for seed, z in zip(SEEDS if len(runs) > 1 else (0,), runs, strict=True):
        estimated, stats = probe(z, y, pairs, graph)
        pred.append(estimated)
        base_z = pca(z, 16)
        cls, _ = local_domains(base_z, x.mm)
        classes.append(cls)
        seeds.append(dict(model=model, gsm=row["gsm"], seed=seed, **stats,
                          depth_hsic=fast_rff_hsic(base_z, np.log1p(x.library))))
    combined = pca(np.hstack([normalize_energy(z) for z in runs]), 16)
    local, band_energy = local_domains(combined, x.mm)
    ids, coherence = patches(local, graph)
    a = patch_data(ids, x)
    stability = [adjusted_rand_score(i, j) for i, j in combinations(classes, 2)]
    topology = sparse_landmark_coupled_ph(x.mm, y, np.mean(pred, axis=0))
    stats = dict(model=model, gsm=row["gsm"], spots=x.n, seeds=len(seeds),
                 **{k: float(np.mean([r[k] for r in seeds])) for k in
                    ("pearson", "relative_rmse", "moran_mae", "depth_hsic")},
                 patches=len(a["counts"]), coverage=float((ids >= 0).mean()),
                 adjacency_agreement=coherence, band_energy=band_energy,
                 seed_ari=float(np.mean(stability)) if stability else None, **topology)
    return a, stats, seeds, receipts
