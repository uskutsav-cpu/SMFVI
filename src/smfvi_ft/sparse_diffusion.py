"""Sparse spatial-feature kernels and Chebyshev graph filters.

The paired expert uses the original directed, non-self row transition. Heat
diffusion uses the symmetric normalized adjacency S of the averaged affinity.
They are different operators. Only the latter is used for higher polynomials,
where self-adjointness and the spectral interval [-1, 1] are essential.

No all-pairs matrix, graph power, eigensolver or dense identity is needed.
With k neighbors, width d and degree p, applying a filter takes O(p N k d)
work and O(N k + N d) space for inference. Neighbor search is separate.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import sparse
from scipy.fft import dct
from scipy.spatial import cKDTree
from scipy.special import ive
import torch


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def coupled_affinity(
    coords: np.ndarray, features: np.ndarray, *, sigma: float, delta: float | None = None,
    k: int = 20, block_edges: int = 32768,
) -> sparse.csr_matrix:
    """Directed Gaussian k-NN affinity, excluding self by index even on ties.

    An omitted delta uses the median non-self squared feature distance as
    delta squared, as in the Phase 4 companion expert. Distances are evaluated
    only on edges. Chunking avoids a global [spots, neighbors, channels] array.
    This function consumes *observed* features only in a prediction pipeline.
    """
    xy = np.asarray(coords, dtype=np.float64)
    x = np.asarray(features)
    if (xy.ndim != 2 or x.ndim != 2 or len(xy) != len(x) or not all(xy.shape)
            or x.shape[1] == 0 or x.dtype.kind not in "iuf"
            or not np.isfinite(xy).all() or not np.isfinite(x).all()):
        raise ValueError("Expected finite coordinates and features with matching nonempty rows")
    if x.dtype != np.float32:
        x = x.astype(np.float64, copy=False)
    sigma = _positive(sigma, "sigma")
    if delta is not None:
        delta = _positive(delta, "delta")
        limits = np.finfo(x.dtype)
        if not float(limits.tiny) <= delta * delta <= float(limits.max):
            raise ValueError("Squared delta is outside the feature precision range")
    n = len(x)
    k = min(_integer(k, "k"), n - 1)
    block_edges = _integer(block_edges, "block_edges")
    if not k:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    index_type = np.int32 if n * k <= np.iinfo(np.int32).max else np.int64
    indices = np.empty(n * k, dtype=index_type)
    spatial = np.empty(n * k, dtype=np.float64)
    feature_sq = np.empty(n * k, dtype=x.dtype)
    tree = cKDTree(xy)
    block = max(1, block_edges // k)
    for start in range(0, n, block):
        end = min(n, start + block)
        distances, neighbors = tree.query(xy[start:end], k=k + 1, workers=1)
        if not np.isfinite(distances).all():
            raise ValueError("Spatial distances exceed floating point range")
        self_ids = np.arange(start, end)[:, None]
        if np.array_equal(neighbors[:, :1], self_ids):
            neighbors = neighbors[:, 1:]
            distances = distances[:, 1:]
        else:
            # With coincident points self can be at any rank, or absent.
            keep = neighbors != self_ids
            keep[:, -1] &= ~keep[:, :-1].all(1)
            neighbors = neighbors[keep].reshape(-1, k)
            distances = distances[keep].reshape(-1, k)
        edges = slice(start * k, end * k)
        indices[edges] = neighbors.ravel()
        # A ratio above the floating-point range has exactly zero Gaussian
        # weight at this precision. Coincident neighbors still have weight 1.
        with np.errstate(over="ignore"):
            spatial[edges] = np.exp(-0.5 * (distances.ravel() / sigma) ** 2)
        try:
            with np.errstate(over="raise"):
                diff = x[start:end, None, :] - x[neighbors]
                np.square(diff, out=diff)
                feature_sq[edges] = diff.sum(axis=2).ravel()
        except FloatingPointError as error:
            raise ValueError("Squared feature distances exceed floating point range") from error
    scale = max(float(np.median(feature_sq)), 1e-4) if delta is None else delta * delta
    # Preserve float32 exponentiation on the historic training inputs.
    feature_sq *= -0.5
    with np.errstate(over="ignore"):
        feature_sq /= scale
    np.exp(feature_sq, out=feature_sq)
    spatial *= feature_sq
    indptr = np.arange(n + 1, dtype=index_type) * k
    return sparse.csr_matrix((spatial, indices, indptr), shape=(n, n))


def coupled_transition(
    coords: np.ndarray, features: np.ndarray, *, sigma: float = 2.2, delta: float | None = None,
    k: int = 20, block_edges: int = 32768,
) -> sparse.csr_matrix:
    """Reproduce the one-hop paired expert in CSR, including its tiny-sum fallback."""
    p = coupled_affinity(coords, features, sigma=sigma, delta=delta, k=k, block_edges=block_edges)
    if p.nnz:
        w = p.data.reshape(len(coords), -1)
        mass = w.sum(axis=1, keepdims=True)
        np.divide(w, mass, out=w, where=mass > 1e-8)
        w[mass.ravel() <= 1e-8] = 1.0 / w.shape[1]
    return p


@dataclass(frozen=True)
class CoupledGraph:
    """S = D^(-1/2) W D^(-1/2) and the degrees after symmetrization."""
    normalized: sparse.csr_matrix
    degree: np.ndarray

    @property
    def nbytes(self) -> int:
        s = self.normalized
        return s.data.nbytes + s.indices.nbytes + s.indptr.nbytes + self.degree.nbytes

    @property
    def laplacian(self) -> sparse.csr_matrix:
        return sparse.eye(self.normalized.shape[0], format="csr") - self.normalized

    def heat(self, signal: np.ndarray, time: float = 1., *, order: int = 24,
             random_walk: bool = True) -> np.ndarray:
        """Apply exp(-time L). The default similarity transform preserves constants."""
        a = np.asarray(signal)
        if a.ndim not in (1, 2) or len(a) != len(self.degree):
            raise ValueError("Signal and graph sizes differ")
        if not random_walk:
            return chebyshev_heat(self.normalized, a, time, order=order)
        root = np.sqrt(np.where(self.degree > 0, self.degree, 1.))
        if a.ndim == 2:
            root = root[:, None]
        return chebyshev_heat(self.normalized, a * root, time, order=order) / root


def build_coupled_graph(
    coords: np.ndarray, features: np.ndarray, *, sigma: float, delta: float | None = None,
    k: int = 20, block_edges: int = 32768, absorb_isolates: bool = True,
) -> CoupledGraph:
    """Build a normalized symmetric CSR graph with at most 2Nk + N entries.

    Isolated rows stay fixed under heat diffusion. The historical clipped
    lazy-walk diagnostic instead treats them as zero rows (absorb_isolates=False).
    """
    w = coupled_affinity(coords, features, sigma=sigma, delta=delta, k=k, block_edges=block_edges)
    w = (w + w.T).tocsr()
    w.data *= 0.5
    degree = np.asarray(w.sum(axis=1)).ravel()
    # Only zero mass is isolated for heat. Dropping a positive edge at just
    # one endpoint would violate S sqrt(D) = sqrt(D) on its neighbors.
    # The legacy spectral observable retains the original 1e-12 cutoff.
    isolated = (degree == 0) if absorb_isolates else (degree <= 1e-12)
    degree[isolated] = 0.
    inverse = np.divide(1., np.sqrt(degree), out=np.zeros_like(degree), where=~isolated)
    w.data *= np.repeat(inverse, np.diff(w.indptr))
    w.data *= inverse[w.indices]
    w.eliminate_zeros()
    if absorb_isolates and isolated.any():
        w = (w + sparse.diags(isolated.astype(float), format="csr")).tocsr()
    w.sort_indices()
    return CoupledGraph(w, degree)


def torch_sparse(matrix, *, dtype=torch.float32, device=None) -> torch.Tensor:
    """Convert a SciPy sparse operator to coalesced COO without a dense intermediary."""
    if not sparse.issparse(matrix):
        raise TypeError("Expected a SciPy sparse matrix")
    m = matrix.tocoo()
    indices = torch.as_tensor(np.vstack((m.row, m.col)), dtype=torch.long, device=device)
    values = torch.as_tensor(m.data, dtype=dtype, device=device)
    return torch.sparse_coo_tensor(indices, values, m.shape, device=device, check_invariants=True).coalesce()


def heat_coefficients(time: float, order: int = 24) -> np.ndarray:
    """Chebyshev coefficients of exp[-time (1-x)] on [-1,1], including c0."""
    order = _integer(order, "order", 0)
    if not np.isfinite(time) or time < 0:
        raise ValueError("time must be finite and nonnegative")
    c = ive(np.arange(order + 1), float(time))
    c[1:] *= 2
    if not np.isfinite(c).all():
        raise ValueError("time is outside the supported Bessel range")
    return c


def _terms(operator, signal, order):
    """Stream T_j(S)X with two recurrence states. Never form T_j(S)."""
    if isinstance(operator, torch.Tensor):
        if operator.layout not in (torch.sparse_coo, torch.sparse_csr):
            raise TypeError("Expected a sparse COO or CSR tensor")
        if not isinstance(signal, torch.Tensor) or not signal.is_floating_point():
            raise TypeError("Expected a floating point torch signal")
        def multiply(x):
            return torch.sparse.mm(operator, x)
    else:
        if not sparse.issparse(operator):
            raise TypeError("Expected a sparse operator")
        signal = np.asarray(signal)
        def multiply(x):
            return operator @ x
    if (signal.ndim not in (1, 2) or operator.shape != (len(signal), len(signal))
            or not len(signal)):
        raise ValueError("Expected a square operator and a matching vector or matrix")
    vector = signal.ndim == 1
    prev = signal[:, None] if vector else signal
    yield signal
    if order == 0:
        return
    cur = multiply(prev)
    yield cur[:, 0] if vector else cur
    for _ in range(2, order + 1):
        prev, cur = cur, 2 * multiply(cur) - prev
        yield cur[:, 0] if vector else cur


def chebyshev_filter(normalized, signal, coefficients):
    """Apply sum_j c_j T_j(S) to a NumPy or torch signal (autograd supported)."""
    c = np.asarray(coefficients, dtype=np.float64)
    if c.ndim != 1 or not len(c) or not np.isfinite(c).all():
        raise ValueError("Expected finite Chebyshev coefficients")
    terms = _terms(normalized, signal, len(c) - 1)
    result = float(c[0]) * next(terms)
    for coeff, term in zip(c[1:], terms, strict=True):
        result = result + float(coeff) * term
    return result


def chebyshev_heat(normalized, signal, time: float = 1., *, order: int = 24):
    """Filter a signal with the truncated heat kernel for normalized L = I - S."""
    return chebyshev_filter(normalized, signal, heat_coefficients(time, order))


def lazy_power_coefficients(taus, rho: float, order: int) -> np.ndarray:
    """Gauss-Chebyshev projection of the historic *clipped* lazy-walk powers.

    Transforming lazy powers of S without positive-part clipping would silently
    change the observable when rho > 1/2. Project the whole function instead.
    """
    order = _integer(order, "order")
    if not 0 <= rho <= 1:
        raise ValueError("rho must lie in [0, 1]")
    taus = np.asarray(taus, dtype=float)
    if taus.ndim != 1 or not len(taus) or not np.isfinite(taus).all() or np.any(taus <= 0):
        raise ValueError("Expected positive finite diffusion times")
    nodes = max(4096, 8 * (order + 1))
    grid = np.cos(np.pi * (np.arange(nodes) + 0.5) / nodes)
    vals = np.clip(1 - rho + rho * grid, 0., 1.) ** taus[:, None]
    coeff = dct(vals, type=2, axis=1)[:, :order + 1] / nodes
    coeff[:, 0] *= 0.5
    return coeff


def chebyshev_trace(
    normalized, coefficients, *, probes: int | None = 32, seed: int = 0, block_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate normalized traces of several filters with shared Rademacher probes.

    Returns the trace estimates and probe standard errors. probes=None streams
    all coordinate vectors for a bounded small-system polynomial check. This
    deterministic check has no sampling error and is deliberately size-limited.
    """
    if not sparse.issparse(normalized) or normalized.shape[0] != normalized.shape[1]:
        raise TypeError("Expected a square sparse operator")
    n = normalized.shape[0]
    c = np.atleast_2d(np.asarray(coefficients, dtype=float))
    if not n or c.ndim != 2 or not all(c.shape) or not np.isfinite(c).all():
        raise ValueError("Empty graph or invalid coefficients")
    block_size = _integer(block_size, "block_size")
    if probes is None and n > 512:
        raise ValueError("Complete coordinate tracing is limited to 512 spots")
    count = n if probes is None else _integer(probes, "probes", 2)
    rng = np.random.default_rng(seed)
    samples = np.empty((len(c), count))
    for start in range(0, count, block_size):
        end = min(start + block_size, count)
        if probes is None:
            v = np.zeros((n, end - start))
            v[np.arange(start, end), np.arange(end - start)] = 1.
        else:
            # Draw in probe-major order for reproducibility across block sizes.
            v = rng.integers(0, 2, size=(end - start, n)).T.astype(float, order="C")
            v *= 2.
            v -= 1.
        moments = np.empty((c.shape[1], end - start))
        for j, term in enumerate(_terms(normalized, v, c.shape[1] - 1)):
            moments[j] = np.einsum("ij,ij->j", v, term)
        samples[:, start:end] = (c @ moments) / (1 if probes is None else n)
    stderr = np.zeros(len(c)) if probes is None else samples.std(1, ddof=1) / np.sqrt(count)
    return samples.mean(1), stderr
