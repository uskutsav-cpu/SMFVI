"""Bounded-width CPU operations for registered expression transfer.

The model path is float32. cKDTree uses double precision for its index and
the frozen M5 certificate retains its own numerical precision. No diffusion
or interpolation step constructs a dense all-sites matrix.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .m5.design import SCENARIO, highpass_coefficients
from .m5.panels import digest
from .sparse_diffusion import chebyshev_filter

K = 12
BAND_ORDER = 48


def as_float(x):
    return np.ascontiguousarray(x, dtype=np.float32)


def standardize(x, floor=.1):
    x = as_float(x)
    return (x - x.mean(0)) / np.maximum(x.std(0), floor)


def sparse_hash(p):
    return digest(p.shape, p.indptr, p.indices, p.data)


def grid(coords_um, sigma_um):
    """Half-open cells with origin at the same physical (0, 0) at every pitch."""
    if not np.isfinite(sigma_um) or sigma_um <= 0:
        raise ValueError("Pitch must be finite and positive")
    xy = as_float(coords_um)
    if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError("Expected finite (n, 2) physical locations")
    return np.floor(xy / sigma_um).astype(np.int64)


def bins(coords_um, sigma_um):
    """Return bin centers and a sparse operator summing occupied cells exactly."""
    cells, inv = np.unique(grid(coords_um, sigma_um), axis=0, return_inverse=True)
    n = len(coords_um)
    membership = sparse.csr_matrix((np.ones(n, np.float32), (inv.ravel(), np.arange(n))),
                                   shape=(len(cells), n))
    return as_float((cells + .5) * sigma_um), membership


def project_blocks(coords_um, parent_um, x):
    """Lift block means to their member locations, including partial blocks."""
    _, m = bins(coords_um, parent_um)
    size = np.diff(m.indptr).astype(np.float32)[:, None]
    return m.T @ ((m @ as_float(x)) / size)


def _nearest(ref, xy, k):
    # At most k feature/coordinate neighbors per site. KD lookup is single-threaded.
    width = min(k, len(ref))
    dist, idx = cKDTree(ref).query(xy, k=list(range(1, width + 1)), workers=1)
    return as_float(dist), idx


def _rows(indices, values, ncols):
    n, k = indices.shape
    return sparse.csr_matrix((as_float(values).ravel(), indices.ravel(),
                              np.arange(n + 1) * k), shape=(n, ncols))


def interpolate(coords_a_um, coords_b_um, sigma_a_um, y):
    """Local Gaussian interpolation, stabilized for isolated target tiles."""
    grid(coords_a_um, sigma_a_um)
    grid(coords_b_um, sigma_a_um)
    dist, idx = _nearest(coords_a_um, coords_b_um, min(K, len(coords_a_um) - 1))
    log_w = -.5 * np.square(dist / sigma_a_um)
    w = np.exp(log_w - log_w.max(1, keepdims=True))
    return _rows(idx, w / w.sum(1, keepdims=True), len(coords_a_um)) @ as_float(y)


def coupled_walk(coords_um, x_ov, sigma_um, *, k=K, delta=None):
    """Lazy random walk P on an overlap-only, symmetrized Gaussian graph.

    Scaling and bandwidth use only the supplied section. The holding probability
    keeps the focal observation visible in one step. Isolates are absorbing.
    """
    xy, x = as_float(coords_um), as_float(x_ov)
    grid(xy, sigma_um)
    n = len(xy)
    if (n < 3 or x.ndim != 2 or len(x) != n or x.shape[1] < 1 or not np.isfinite(x).all()
            or len(np.unique(xy, axis=0)) != n or not isinstance(k, int) or k < 1):
        raise ValueError("Expected distinct sites with matching observed features")
    if delta is not None and (delta <= 0 or not np.isfinite(delta)):
        raise ValueError("Invalid feature bandwidth")
    k = min(k, n - 2)
    dist, idx = _nearest(xy, xy, k + 1)
    # Unique coordinates guarantee that the first returned neighbor is self.
    dist, idx = dist[:, 1:], idx[:, 1:]
    d2 = np.empty(dist.shape, np.float32)
    for start in range(0, n, 256):
        sl = slice(start, start + 256)
        diff = x[sl, None] - x[idx[sl]]
        d2[sl] = np.einsum("ijk,ijk->ij", diff, diff)
    delta2 = max(float(np.median(d2)), 1e-4) if delta is None else delta**2
    w = np.exp(-.5 * (np.square(dist / sigma_um) + d2 / delta2))
    w = _rows(idx, w, n)
    w = (w + w.T).tocsr()
    degree = np.asarray(w.sum(axis=1)).ravel()
    scale = np.divide(.25, degree, out=np.zeros_like(degree), where=degree > 0)
    w.data *= np.repeat(scale, np.diff(w.indptr))
    w.setdiag(np.where(degree > 0, .75, 1.).astype(np.float32))
    w.eliminate_zeros()
    w.sort_indices()
    return w


def c1_weight(query, reference):
    """M4a top-five cosine cross/within guard via unit-vector nearest neighbors."""
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    a, b = unit(as_float(reference)), unit(as_float(query))
    if len(a) < 2 or len(b) < 3:
        raise ValueError("Insufficient support")
    _, near = _nearest(a, b, min(5, len(a) - 1))
    _, inner = _nearest(b, b, min(6, len(b) - 1))
    # A tie may put self later or outside the returned set. Remove by index.
    key = (inner == np.arange(len(b))[:, None])
    order = np.argsort(key, axis=1, kind="stable")[:, :-1]
    inner = np.take_along_axis(inner, order, axis=1)
    cross = np.einsum("id,ikd->ik", b, a[near]).mean(1)
    within = np.einsum("id,ikd->ik", b, b[inner]).mean(1)
    ratio = np.where(within > 0, cross / np.maximum(within, 1e-4), 0.)
    return np.clip((ratio - .52) / .28, 0., 1.)[:, None]


def overlap_features(counts):
    """One section at a time, without a whole-transcriptome size factor."""
    x = as_float(counts)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Invalid visible counts")
    return standardize(np.log1p(np.column_stack((x, x.sum(1)))))


def ridge_weights(x, y, penalty):
    """Only the feature-width Gram matrix is dense."""
    gram = x.T @ x
    gram.flat[::len(gram) + 1] += len(x) * penalty
    return np.linalg.solve(gram, x.T @ y)


def panel_ridge(a_x, b_x, y):
    """Float32 version of M5 log CP10K, source PCA and standardized PC ridge."""
    def cp(x):
        x = as_float(x)
        return standardize(np.log1p(x * 1e4 / np.maximum(x.sum(1, keepdims=True), 1.)))

    a, b = cp(a_x), cp(b_x)
    _, s, vt = np.linalg.svd(a, full_matrices=False)
    proj = vt[:32].T / np.maximum(s[:32] / np.float32(np.sqrt(len(a))), .5)
    return b @ proj @ ridge_weights(a @ proj, y, .05)


def m5_certificate(visible):
    """Call the published count-level certificate verbatim, including its A check."""
    from .m5.certificate import panel_certificate

    x = visible
    return panel_certificate(a_x=x.a_x, a_y=x.a_y, b_x=x.b_x, a_xy=x.a_xy, b_xy=x.b_xy,
                             overlap=x.panel.overlap, hidden=x.panel.hidden,
                             a_pitch=x.a_pitch, b_pitch=x.b_pitch, **SCENARIO)


def m5_linear_readout(x):
    """The specified M5 inverse for checking bound scale, separate from the neural GF."""
    from .m5.design import preflight
    from .m5.design import standardize as m5_standardize

    design = preflight(x.a_x.astype(float), x.a_xy.astype(float), x.a_pitch,
                       x.b_x.astype(float), x.b_xy.astype(float), x.b_pitch)
    labels = m5_standardize(np.log1p(x.a_y.astype(float)))
    outcome = design.b.basis @ design.inverse.solve(labels / np.sqrt(len(labels)))
    if not np.isfinite(outcome).all():
        raise ArithmeticError("Invalid certificate readout")
    outcome.setflags(write=False)
    return outcome, design.fingerprint()


def lattice(coords_um, sigma_um):
    """Reflect absent cardinal neighbors. The resulting S is symmetric stochastic."""
    cells = grid(coords_um, sigma_um)
    lookup = {tuple(p): i for i, p in enumerate(cells.tolist())}
    if len(lookup) != len(cells):
        raise ValueError("Repeated fine grid cell")
    steps = ((-1, 0), (1, 0), (0, -1), (0, 1))
    edges = np.array([[lookup.get((x + dx, y + dy), i) for dx, dy in steps]
                      for (x, y), i in lookup.items()], dtype=np.int32)
    s = _rows(edges, np.full(edges.shape, .25, np.float32), len(cells))
    s.sum_duplicates()
    return s


def fine_band(s, signal, factor):
    """Jackson-Chebyshev band from the axial coarse Nyquist cutoff to λ=2."""
    if factor not in (2, 3):
        raise ValueError("Expected factor 2 or 3")
    cutoff = .5 * (1. - np.cos(np.pi / factor))
    return chebyshev_filter(s, as_float(signal), highpass_coefficients(cutoff, BAND_ORDER))


def diagram(xy, z, sigma_um, delta):
    """Exact Rips H0/H1 on the small common landmark set in the joint metric."""
    from ripser import ripser
    from scipy.spatial.distance import pdist

    joint = np.column_stack((xy / sigma_um, z / delta))
    d = as_float(pdist(joint))
    edges = sparse.coo_matrix((d, np.triu_indices(len(xy), 1)), shape=(len(xy), len(xy)))
    dgms = ripser(edges, distance_matrix=True, maxdim=1)["dgms"]
    return [as_float(v[np.isfinite(v).all(1)]) for v in dgms]


def topology(xy, truth, predictions, pitch, ids):
    """W1 with Euclidean ground cost and diagonal matching, one scale for all methods."""
    from persim import wasserstein
    from scipy.spatial.distance import pdist

    c = xy[ids]
    delta = max(float(np.median(pdist(truth[ids]))), 1e-6)
    target = diagram(c, truth[ids], 2. * pitch, delta)
    distances = {}
    for key, pred in predictions.items():
        measured = diagram(c, pred[ids], 2. * pitch, delta)
        distances[key] = tuple(float(wasserstein(x, y)) if len(x) + len(y) else 0.
                               for x, y in zip(target, measured, strict=True))
    return distances, delta, [len(d) for d in target]
