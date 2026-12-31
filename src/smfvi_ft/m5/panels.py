"""Raw assay boundary. Only a physical coordinate array and a positive
allow-list of untransformed counts can cross from B to the estimator.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import cached_property
from hashlib import sha256

import numpy as np
from scipy import sparse


def digest(*values):
    """Include shape and dtype so different alignments cannot share a receipt."""
    h = sha256()
    for v in values:
        a = np.ascontiguousarray(v)
        if a.dtype.hasobject:
            raise TypeError("Cannot hash object arrays")
        h.update(repr((a.shape, a.dtype.str)).encode())
        if a.size:
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


@dataclass(frozen=True)
class Panel:
    overlap: tuple[str, ...]
    hidden: tuple[str, ...]

    def __post_init__(self):
        names = self.overlap + self.hidden
        if (not self.overlap or not self.hidden or len(set(names)) != len(names)
                or not all(isinstance(g, str) and g for g in names)):
            raise ValueError("Panels must be nonempty, unique and disjoint")


@dataclass(frozen=True)
class Assay:
    """Reader-side raw material. Never an input to a predictor or certificate.

    'bins' has one column per native observation. Its nonzero entries are
    ones derived from coordinates alone. Multiplication occurs *after*
    column selection, even when all cells of a Xenium bin are available.
    """
    names: tuple[str, ...]
    raw: sparse.csr_matrix
    xy: np.ndarray
    bins: sparse.csr_matrix | None = None

    def __post_init__(self):
        if not sparse.isspmatrix_csr(self.raw) or self.raw.shape[1] != len(self.names):
            raise ValueError("Expected a raw CSR matrix with one column per name")
        if self.xy.shape != (len(self.xy), 2) or not np.isfinite(self.xy).all():
            raise ValueError("Expected finite (x, y) coordinates in microns")
        if self.bins is None:
            if len(self.xy) != self.raw.shape[0]:
                raise ValueError("Missing target locations")
        elif (self.bins.shape != (len(self.xy), self.raw.shape[0])
              or not np.all(self.bins.data == 1)
              or np.any(self.bins.getnnz(axis=1) == 0)
              or np.any(self.bins.getnnz(axis=0) != 1)):
            raise ValueError("Bins must partition the selected native rows")

    @cached_property
    def column(self):
        # Ambiguous feature names cannot be assigned to either panel.
        n = Counter(self.names)
        return {g: j for j, g in enumerate(self.names) if n[g] == 1}

    def read(self, names):
        columns = [self.column[g] for g in names]
        selected = self.raw[:, columns].astype(np.float64)
        if self.bins is not None:
            selected = self.bins @ selected
        # A fresh allocation prevents accidental access to excluded columns.
        return selected.toarray(order="C")

    def poisoned(self, hidden):
        """Overwrite even structural zeros, changing values and sparse layout."""
        idx = np.asarray([self.column[g] for g in hidden])
        keep = np.ones(self.raw.shape[1], dtype=bool)
        keep[idx] = False
        head = self.raw[:, keep]
        payload = np.full((self.raw.shape[0], len(idx)), 1e12, dtype=np.float64)
        payload[::2, ::2] = np.nan
        payload[1::2, 1::2] = -1e12
        order = np.argsort(np.r_[np.flatnonzero(keep), idx])
        raw = sparse.hstack([head, sparse.csr_matrix(payload)], format="csr")[:, order]
        return replace(self, raw=raw)


@dataclass(frozen=True)
class Visible:
    """The entire estimator input. There is no B label or B library field."""
    panel: Panel
    a_xy: np.ndarray
    a_x: np.ndarray
    a_y: np.ndarray
    b_xy: np.ndarray
    b_x: np.ndarray
    a_pitch: float
    b_pitch: float
    a_sections: np.ndarray

    def __post_init__(self):
        na, nb = len(self.a_xy), len(self.b_xy)
        p, g = len(self.panel.overlap), len(self.panel.hidden)
        if (min(na, nb) < 2 or self.a_xy.shape != (na, 2) or self.b_xy.shape != (nb, 2)
                or self.a_x.shape != (na, p) or self.b_x.shape != (nb, p)
                or self.a_y.shape != (na, g) or self.a_sections.shape != (na,)
                or not np.isfinite([self.a_pitch, self.b_pitch]).all()
                or min(self.a_pitch, self.b_pitch) <= 0):
            raise ValueError("Missing, misaligned or empty observations")
        for a in (self.a_xy, self.b_xy, self.a_x, self.a_y, self.b_x, self.a_sections):
            if not np.isfinite(a).all():
                raise ValueError("Non-finite allowed input")
        if any(np.min(a) < 0 for a in (self.a_x, self.b_x, self.a_y)):
            raise ValueError("Counts must be nonnegative")

    def fingerprint(self):
        return digest(self.panel.overlap, self.panel.hidden, self.a_xy, self.b_xy,
                      self.a_x, self.a_y, self.b_x, self.a_pitch, self.b_pitch, self.a_sections)


def publish(a: Assay, b: Assay, panel: Panel, a_pitch: float, b_pitch: float,
            *, sections=None) -> Visible:
    # Positive slicing is the first count operation on platform B.
    bx = b.read(panel.overlap)
    if sections is None:
        sections = np.zeros(len(a.xy), dtype=np.int32)
    return Visible(panel, a.xy.copy(), a.read(panel.overlap), a.read(panel.hidden),
                   b.xy.copy(), bx, a_pitch, b_pitch, sections.copy())


def paired_panel(candidates, source, *, width, held_out, seed, markers=()):
    """Freeze a nested panel using only source counts and assay vocabulary.

    Split the source-abundant pool by seeded permutation. Target marker
    identities are declared up front. No target expression is inspected.
    """
    candidates = sorted(set(candidates).intersection(source.column))
    if not set(markers).issubset(candidates) or len(markers) > held_out:
        raise ValueError("Unavailable declared marker")
    cols = [source.column[n] for n in candidates]
    abundance = np.asarray(source.raw[:, cols].sum(axis=0, dtype=np.float64)).ravel()
    ranked = [candidates[j] for j in np.argsort(-abundance, kind="stable")
              if abundance[j] > 0 and candidates[j] not in markers]
    if len(ranked) < width + held_out - len(markers):
        raise ValueError(f"Only {len(ranked)} eligible source genes")
    pool = ranked[:width + held_out - len(markers)]
    draw = np.random.default_rng(seed).permutation(len(pool))
    names = tuple(pool[j] for j in draw)
    return Panel(names[:width], tuple(markers) + names[width:])
