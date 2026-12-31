"""A count-panel interface to the conditional, pre-training transferability check."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .design import REGULARIZE, grouped, preflight, standardize
from .panels import Panel

REQUIRED = {"overlap", "hidden", "a_x", "b_x", "a_xy", "b_xy", "a_pitch", "b_pitch"}
OPTIONAL = {"a_y", "a_sections"}


def _names(x):
    names = np.asarray(x)
    if names.ndim != 1 or names.dtype.kind != "U":
        raise ValueError("Gene IDs must be one-dimensional Unicode arrays")
    return tuple(names.tolist())


def _array(a, shape, *, counts):
    a = np.asarray(a)
    if (a.shape != shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
            or (counts and np.min(a) < 0)):
        raise ValueError("Invalid values or shape in the visible panel")
    return np.asarray(a, dtype=float)


def _pitch(v):
    x = np.asarray(v)
    if x.ndim or x.dtype.kind not in "iuf" or not np.isfinite(x) or x <= 0.:
        raise ValueError("Expected a scalar positive pitch in micrometres")
    return float(x)


def compatible_bound(check, minimum_noise):
    """Smallest value of the stated upper bound across A-compatible noise budgets.

    A lower bound on the certificate's value is never a lower bound on the
    prediction error. This calculation fixes the decoder, radius and drift.
    """
    return (check["defect"] * check["radius"] + check["drift"]
            + check["noise_gain"] * minimum_noise)


def panel_certificate(*, a_x, b_x, a_xy, b_xy, a_pitch, b_pitch, overlap, hidden,
                      radius, noise, drift, tolerance, a_y=None, a_sections=None):
    """Compute the M5 graph-design certificate without fitting the neural field.

    x contains raw overlap counts, in the same order in A and B. Coordinates
    and pitches are in µm. Only A may have a label matrix, with columns in
    hidden order. The operator check never uses those labels. The optional
    feasibility diagnostic tests the radius on each A gene independently.
    """
    limits = np.asarray([radius, noise, drift, tolerance])
    if (limits.shape != (4,) or limits.dtype.kind not in "iuf" or
            not np.isfinite(limits).all() or min(limits) < 0):
        raise ValueError("Supply finite, nonnegative scalar error budgets")
    radius, noise, drift, tolerance = map(float, limits)
    p = Panel(_names(overlap), _names(hidden))
    na, nb = len(a_xy), len(b_xy)
    if min(na, nb) < 2:
        raise ValueError("Expected at least two sites on each platform")
    ax = _array(a_x, (na, len(p.overlap)), counts=True)
    bx = _array(b_x, (nb, len(p.overlap)), counts=True)
    axy = _array(a_xy, (na, 2), counts=False)
    bxy = _array(b_xy, (nb, 2), counts=False)
    sections = None if a_sections is None else _array(a_sections, (na,), counts=False)
    design = preflight(ax, axy, _pitch(a_pitch), bx, bxy, _pitch(b_pitch), sections=sections)
    report = dict(design.audit, radius=radius, noise=noise, drift=drift, tolerance=tolerance)
    bound = radius * report["defect"] + noise * report["noise_gain"] + drift
    fine = radius * report["fine_defect"] + noise * report["fine_gain"] + drift
    if not np.isfinite([bound, fine]).all():
        raise ArithmeticError("Error budget outside floating-point range")
    report.update(error_bound=bound, certified=bound <= tolerance,
                  fine_bound=fine, fine_certified=fine <= tolerance,
                  design_sha256=design.fingerprint(), rcond=REGULARIZE,
                  n_a=na, n_b=nb, width=len(p.overlap), hidden_genes=list(p.hidden),
                  interpretation="Conditional linear inverse only. Target drift is assumed.")
    report["source_check"] = None
    if a_y is not None:
        y = _array(a_y, (na, len(p.hidden)), counts=True)
        labels = grouped(np.log1p(y), sections, standardize) / np.sqrt(na)
        least = design.inverse.minimum_source_noise(labels, radius=radius)
        report["source_check"] = {
            gene: dict(minimum_noise=float(v), feasible=bool(v <= noise + 1e-10),
                       least_compatible_bound=float(compatible_bound(report, v)),
                       operator_and_source=bool(bound <= tolerance and v <= noise + 1e-10))
            for gene, v in zip(p.hidden, least, strict=True)}
    return report


def from_archive(path, *, radius, noise, drift, tolerance):
    """Fail closed on a B label, a full-library covariate or an unknown field."""
    with np.load(Path(path), allow_pickle=False) as z:
        names = set(z.files)
        if len(names) != len(z.files) or not REQUIRED <= names <= REQUIRED | OPTIONAL:
            raise ValueError("The archive must contain only the documented visible inputs")
        arrays = {k: z[k] for k in names}
    return panel_certificate(**arrays, radius=radius, noise=noise, drift=drift, tolerance=tolerance)
