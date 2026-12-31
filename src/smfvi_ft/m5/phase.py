"""Controlled q × q recovery with exactly one observed coarse aggregate.

Each column is a field on a different block. The additional rows are
idealized scalar overlap measurements with known loadings. A gene on
a real slide need not give even one such independent measurement.
"""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
from scipy.fft import dct

from ..transferability import TransferOperator, critical_overlap

SEEDS = (101, 202, 303, 404, 505)
FACTORS = tuple(range(1, 9))
WIDTHS = tuple(range(65))
FAMILIES = ("independent", "duplicated", "attenuated", "blind")
NOISE = (0., .01, .05, .15)
TOLERANCE = .25
SAMPLES = 32


def _normalized(x):
    return x / np.linalg.norm(x, axis=0, keepdims=True)


def block(q, seed, max_width):
    """Orthonormal tensor DCT, ordered by radial frequency, with a fixed DC row."""
    rng = np.random.default_rng([q, seed])
    f = dct(np.eye(q), norm="ortho", axis=0)
    frequency = np.add.outer(np.arange(q) ** 2, np.arange(q) ** 2).ravel()
    modes = np.kron(f, f)[np.argsort(frequency, kind="stable")]
    d = q * q
    smooth = (1. + np.sort(frequency)) ** (-.25)
    x = _normalized(modes.T @ (smooth[:, None] * rng.normal(size=(d, SAMPLES))))
    noise = rng.normal(size=(1 + max_width, SAMPLES))
    return modes, x, noise


def observations(modes, width, family):
    """Nested prefixes, including exact duplicates and an unobservable last mode."""
    d = len(modes)
    idx = np.arange(width)
    if family == "duplicated":
        idx = idx // 2
    elif family == "blind":
        idx = idx % max(d - 2, 1)
    elif family not in ("independent", "attenuated"):
        raise ValueError(f"Unknown family {family}")
    # Once the available contrasts are exhausted additional rows repeat DC.
    idx = np.where(idx < d - 1, idx + 1, 0)
    panel = modes[idx]
    if family == "attenuated":
        panel = panel * (0.02 ** (idx / max(d - 1, 1)))[:, None]
    return np.vstack([modes[0], panel])


def sweep(factors=FACTORS, widths=WIDTHS, seeds=SEEDS, families=FAMILIES, noises=NOISE):
    """Full factorial. A bound check is per simulated field, never just on a mean."""
    for q, seed in product(factors, seeds):
        modes, truth, noise = block(q, seed, max(widths))
        d = q * q
        t = np.eye(d)
        for m, family in product(widths, families):
            a = observations(modes, m, family)
            inverse = TransferOperator.from_design(a)
            cert = inverse.certificate(t, noise=0., radius=1., drift=0., tolerance=TOLERANCE)
            critical = critical_overlap(1, d)
            expected = {"independent": m, "duplicated": (m + 1) // 2,
                        "attenuated": m, "blind": min(m, max(d - 2, 0))}[family]
            if cert.rank != min(d, 1 + expected) or cert.identifiable != (expected >= critical):
                raise ArithmeticError("Numerical and theoretical phase disagree")
            witness = inverse.blind_direction(t)
            if (witness is None) != cert.identifiable:
                raise ArithmeticError("Missing or spurious kernel witness")
            gap = 0. if witness is None else float(np.linalg.norm(a @ witness))
            if gap > 1e-10:
                raise ArithmeticError("The two witness fields have distinct observations")
            weakest = inverse.right[:, -1] if witness is None else witness
            clean, unit_noise = a @ truth, _normalized(noise[:m + 1])
            for eps in noises:
                check = replace(cert, noise=eps)
                minimax = inverse.full_field_minimax(noise=eps, radius=1.)
                hard = weakest * minimax
                # Opposite fields ±hard can both be measured as zero within
                # the stated noise ball. This is a worst-case construction.
                cancellation = float(np.linalg.norm(a @ hard))
                if (abs(np.linalg.norm(hard) - minimax) > 1e-10 or
                        abs(cancellation - inverse.minimum_stretch * minimax) > 1e-10 or
                        cancellation > eps + 1e-10 or minimax > check.error_bound + 1e-10):
                    raise ArithmeticError("Bad minimax pair or upper bound")
                pred = inverse.solve(clean + eps * unit_noise)
                err = np.linalg.norm(pred - truth, axis=0)
                if np.max(err) > check.error_bound + 1e-10:
                    raise ArithmeticError("Noise bound violated")
                yield dict(factor=q, modes=d, overlap=m, family=family, seed=seed,
                           noise=eps, critical=critical, rank=cert.rank,
                           identifiable=cert.identifiable, certified=check.certified,
                           null_defect=cert.relative_null_defect, witness_residual=gap,
                           noise_gain=cert.noise_gain, bound=check.error_bound,
                           minimum_stretch=inverse.minimum_stretch, minimax_error=minimax,
                           cancellation_noise=cancellation, attainable=minimax <= TOLERANCE,
                           rms_error=float(np.sqrt(np.mean(err ** 2))),
                           max_error=float(np.max(err)), n_fields=SAMPLES)
