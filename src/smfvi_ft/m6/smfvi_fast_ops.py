"""Sparse section-local diagnostics used for M6 micro-niche discovery.

CSR operators are inherited from the canonical sparse implementation. Distances
for PH are computed along the full sparse graph, only between fixed landmarks.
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
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from ..sparse_diffusion import chebyshev_filter
from .common import check


def chebyshev_bandpass_filter(graph, signal, low=.18, high=.7, degree=32):
    """Jackson approximation of 1[low ≤ 1-S ≤ high], with zero DC response."""
    check(0 < low < high < 2 and isinstance(degree, int) and degree >= 2, "invalid band")
    k = np.arange(degree + 1, dtype=float)
    upper, lower = np.arccos(1 - high), np.arccos(1 - low)
    c = np.empty_like(k)
    c[0] = (upper - lower) / np.pi
    j = k[1:]
    c[1:] = 2 * (np.sin(upper * j) - np.sin(lower * j)) / (np.pi * j)
    angle = np.pi / (degree + 2)
    damp = ((degree + 2 - k) * np.cos(k * angle)
            + np.sin(k * angle) / np.tan(angle)) / (degree + 2)
    c *= damp
    c[0] -= c.sum()  # T_k(1)=1. Remove only the residual constant response.
    root = np.sqrt(np.where(graph.degree > 0, graph.degree, 1.))
    if np.ndim(signal) == 2:
        root = root[:, None]
    return chebyshev_filter(graph.normalized, root * signal, c) / root


def physical_adjacency(mm):
    """Undirected first-ring Visium graph. Gaps are left open."""
    ij = cKDTree(mm).query_pairs(.10001, output_type="ndarray")
    g = sparse.csr_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), shape=(len(mm),)*2)
    return g + g.T


def fast_morans_i_sparse(x, adjacency):
    """Per-channel Moran I, with undefined constants represented by NaN."""
    check(sparse.issparse(adjacency) and adjacency.sum() > 0, "empty graph")
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    x = x - x.mean(0)
    den = np.einsum("ij,ij->j", x, x)
    num = np.einsum("ij,ij->j", x, adjacency @ x)
    ratio = np.divide(num, den, out=np.full_like(den, np.nan), where=den > 1e-15)
    return len(x) / adjacency.sum() * ratio


def fast_rff_hsic(x, y, seed=6002, width=128):
    """Normalized biased HSIC via centered Gaussian random Fourier features."""
    rng = np.random.default_rng(seed)
    def features(a):
        a = np.asarray(a, float).reshape(len(a), -1)
        dist = pdist(a[rng.choice(len(a), min(len(a), 256), replace=False)])
        if not (dist > 0).any():
            return np.zeros((len(a), width))
        w = rng.normal(size=(a.shape[1], width)) / np.median(dist[dist > 0])
        f = np.cos(a @ w + rng.uniform(0, 2 * np.pi, width))
        return f - f.mean(0)
    check(len(x) == len(y) and width > 0, "invalid HSIC input")
    a, b = features(x), features(y)
    den = np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)
    return float(np.linalg.norm(a.T @ b)**2 / den) if den else 0.


def edge_distances(features, src, dst):
    """Stream edge differences to bound the temporary storage of the feature block."""
    out = np.empty(len(src), float)
    for start in range(0, len(src), 4096):
        s = slice(start, start+4096)
        out[s] = np.linalg.norm(features[src[s]] - features[dst[s]], axis=1)
    return out


def sparse_landmark_coupled_ph(mm, truth, fitted, sigma=.15, landmarks=96, seed=6003):
    """Bottleneck error of finite H0/H1 on the same landmarks in the largest tissue island.

    Identical radii, positions and target-derived feature scale for both diagrams.
    Limit Dijkstra workspace to eight sources. Exclude disconnected islands instead
    of adding artificial bridges. The fraction represented is always reported.
    """
    from gudhi import bottleneck_distance
    from ripser import ripser

    g = physical_adjacency(mm)
    _, groups = connected_components(g, directed=False)
    rows = np.flatnonzero(groups == np.bincount(groups).argmax())
    check(len(rows) > 2 and sigma > 0 and landmarks >= 3, "invalid tissue geometry")
    sel = np.sort(np.random.default_rng(seed).choice(rows, min(len(rows), landmarks), replace=False))
    i, j = sparse.triu(g, 1).nonzero()
    ds = np.linalg.norm(mm[i] - mm[j], axis=1) / sigma
    dx = edge_distances(truth, i, j)
    delta = float(np.median(dx[dx > 0])) if np.any(dx > 0) else 1.

    def diagrams(dist):
        w = sparse.csr_matrix((np.hypot(ds, dist / delta), (i, j)), shape=g.shape)
        w = w + w.T
        d = np.vstack([dijkstra(w, directed=False, indices=sel[b:b+8])[:, sel]
                       for b in range(0, len(sel), 8)])
        check(np.isfinite(d).all(), "disconnected landmarks")
        dgms = ripser((d + d.T) / 2., distance_matrix=True, maxdim=1)["dgms"]
        return [a[np.isfinite(a).all(axis=1)].astype(float) for a in dgms]
    t, p = diagrams(dx), diagrams(edge_distances(fitted, i, j))
    out = dict(landmarks=len(sel), island_fraction=len(rows)/len(mm), edge_delta=delta)
    for dim, (a, b) in enumerate(zip(t, p, strict=True)):
        out[f"h{dim}_bottleneck"] = float(bottleneck_distance(a, b, e=1e-7))
        out[f"h{dim}_truth_persistence"] = float(np.diff(a, axis=1).sum())
        out[f"h{dim}_readout_persistence"] = float(np.diff(b, axis=1).sum())
    return out
