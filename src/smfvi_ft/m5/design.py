"""Construct and audit the observable design before training.

No label argument exists here. The source basis is projected into both
slides. Within-slide overlap scaling is transductive. The two spatial
operators have no cross-slide edges. All dense factorizations are on
feature-width designs, never spot-by-spot graphs.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ..sparse_diffusion import CoupledGraph, build_coupled_graph, chebyshev_filter
from ..transferability import TransferOperator
from .panels import digest

K = 12
PCS = 32
HEAT_ORDER = 16
BAND_ORDER = 24
REGULARIZE = .025
SCENARIO = dict(radius=1., noise=.05, drift=0., tolerance=.25)


def standardize(x, floor=.1):
    return (x - x.mean(0)) / np.maximum(x.std(0), floor)


def grouped(x, labels, transform):
    if labels is None or np.unique(labels).size == 1:
        return transform(x)
    y = np.empty_like(x, dtype=np.float64)
    for label in np.unique(labels):
        rows = labels == label
        y[rows] = transform(x[rows])
    return y


def log_panel(x):
    """No size factor from any excluded gene. Retain zero-overlap rows."""
    counts = np.asarray(x, dtype=np.float64)
    out = 1e4 * counts
    out /= np.maximum(counts.sum(1, keepdims=True), 1.)
    return np.log1p(out, out=out)


def highpass_coefficients(cutoff=.5, order=BAND_ORDER):
    """Jackson-damped step at normalized Laplacian λ=cutoff. Set DC exactly to zero."""
    if not 0. < cutoff < 2. or not isinstance(order, int) or order < 1:
        raise ValueError("Expected 0 < cutoff < 2 and positive order")
    theta = np.arccos(1. - cutoff)
    j = np.arange(1, order + 1)
    angle = np.pi / (order + 2.)
    damping = ((order + 2 - j) * np.cos(j * angle) +
               np.sin(j * angle) / np.tan(angle)) / (order + 2.)
    tail = -2. * np.sin(theta * j) / (np.pi * j) * damping
    return np.r_[-tail.sum(), tail]


def detail(graph, signal):
    """High-frequency component in signal coordinates, including irregular sampling."""
    root = np.sqrt(np.where(graph.degree > 0., graph.degree, 1.))
    if signal.ndim == 2:
        root = root[:, None]
    return chebyshev_filter(graph.normalized, signal * root, highpass_coefficients()) / root


def graph_for(xy, x, pitch, sections=None):
    if sections is None or np.unique(sections).size == 1:
        return build_coupled_graph(xy, x, sigma=1.6 * pitch, k=K)
    # Sections can have overlapping coordinate origins. Never connect two sections.
    rows = [np.flatnonzero(sections == label) for label in np.unique(sections)]
    graphs = [graph_for(xy[ix], x[ix], pitch) for ix in rows]
    order = np.argsort(np.concatenate(rows))
    mat = sparse.block_diag([g.normalized for g in graphs], format="csr")
    degree = np.concatenate([g.degree for g in graphs])
    return CoupledGraph(mat[order][:, order], degree[order])


@dataclass(frozen=True)
class Field:
    focal: np.ndarray
    local: np.ndarray
    broad: np.ndarray
    depth: np.ndarray
    graph: CoupledGraph

    @property
    def basis(self):
        return np.column_stack((np.ones(len(self.focal)), self.focal, self.local))

    def fingerprint(self):
        g = self.graph.normalized
        return digest(self.focal, self.local, self.broad, self.depth,
                      g.indptr, g.indices, g.data, self.graph.degree)


def _field(x, xy, counts, pitch, sections=None):
    graph = graph_for(xy, x, pitch, sections)
    local = graph.heat(x, time=1.25, order=HEAT_ORDER)
    broad = graph.heat(x, time=4., order=HEAT_ORDER)
    depth = grouped(np.log1p(counts.sum(1, keepdims=True)), sections, standardize)
    return Field(x, local, broad, depth, graph)


@dataclass(frozen=True)
class Design:
    a: Field
    b: Field
    inverse: TransferOperator
    projection: np.ndarray

    @cached_property
    def audit(self):
        # RMS scaling preserves the same shared coefficients at unequal n.
        b = self.b.basis / np.sqrt(len(self.b.focal))
        whole = self.inverse.certificate(b, **SCENARIO)
        # Replace the request in place, in channel batches on large sections.
        # The original whole-field certificate stores only scalar diagnostics.
        step = 8 if len(b) > 8192 else b.shape[1]
        for j in range(0, b.shape[1], step):
            b[:, j:j + step] = detail(self.b.graph, b[:, j:j + step])
        fine = self.inverse.certificate(b, **SCENARIO)
        # Separate geometric diagnostic. It is not a theorem about domain shift.
        x = self.a.focal[:, :8]
        ref = cKDTree(x)
        radius = np.quantile(ref.query(x, k=2, workers=1)[0][:, 1], .95)
        near = ref.query(self.b.focal[:, :8], k=1, workers=1)[0]
        return dict(whole.record(), fine_defect=fine.defect, fine_gain=fine.noise_gain,
                    fine_bound=fine.error_bound, fine_certified=fine.certified,
                    fine_identifiable=fine.identifiable,
                    supported_fraction=float(np.mean(near <= radius)),
                    a_edges=self.a.graph.normalized.nnz, b_edges=self.b.graph.normalized.nnz)

    def fingerprint(self):
        return digest(self.projection, self.inverse.singular,
                      self.a.fingerprint(), self.b.fingerprint())


def source_design(a_x, a_xy, a_pitch, sections):
    """Fit the source projection and linear inverse without any B data."""
    ax = grouped(log_panel(a_x), sections, standardize)
    _, s, vt = np.linalg.svd(ax, full_matrices=False)
    p = min(PCS, len(s))
    # Fit only to A. A lower bound on component scale limits amplification.
    projection = vt[:p].T / np.maximum(s[:p] / np.sqrt(len(ax)), .5)
    a = _field(ax @ projection, a_xy, a_x, a_pitch, sections)
    inverse = TransferOperator.from_design(a.basis / np.sqrt(len(ax)), rcond=REGULARIZE)
    return a, inverse, projection


def preflight(a_x, a_xy, a_pitch, b_x, b_xy, b_pitch, *, sections=None):
    """Evaluate the certificate from allowed panels and coordinates alone."""
    if (a_x.ndim != 2 or b_x.ndim != 2 or a_x.shape[1] != b_x.shape[1]
            or min(*a_x.shape, *b_x.shape) < 1
            or not np.isfinite([a_pitch, b_pitch]).all() or min(a_pitch, b_pitch) <= 0
            or not all(np.isfinite(x).all() and x.min() >= 0. for x in (a_x, b_x))):
        raise ValueError("Expected two nonempty matched count panels and positive pitches")
    if sections is not None and (sections.shape != (len(a_x),) or not np.isfinite(sections).all()):
        raise ValueError("Expected one section ID per source row")
    a, inverse, projection = source_design(a_x, a_xy, a_pitch, sections)
    bx = log_panel(b_x)
    scale = np.maximum(bx.std(0), .1)
    bx -= bx.mean(0)
    bx /= scale
    focal = bx @ projection
    del bx
    b = _field(focal, b_xy, b_x, b_pitch)
    design = Design(a, b, inverse, projection)
    _ = design.audit
    return design
