"""Spatial count simulation with independent source and target fields.

A disk or square aperture averages latent sinusoidal programs before the
log link. Known gene loadings are for generative-model diagnostics only.
The actual fitting pipeline sees counts and physical locations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import j1

from ..transferability import transferability_certificate
from .design import SCENARIO
from .panels import Assay, Panel

PITCHES = (12, 16, 25, 55)
WIDTHS = (4, 8, 16, 32, 64)
DEPTHS = (2, 20)
CONDITIONS = ("shared", "blind")
WAVELENGTHS = (800., 600., 420., 260., 160., 100., 70., 42.)


def grid(side, pitch):
    arr = np.arange(side, dtype=float) * pitch
    return np.stack(np.meshgrid(arr, arr), axis=-1).reshape(-1, 2)


def aperture(frequencies, width, *, disk):
    """Fourier response of a centered uniform disk (diameter) or square (side)."""
    if not disk:
        return np.prod(np.sinc(width * frequencies), axis=1)
    k = np.pi * width * np.linalg.norm(frequencies, axis=1)
    return np.divide(2. * j1(k), k, out=np.ones_like(k), where=k != 0.)


def field(xy, width, seed, *, disk):
    rng = np.random.default_rng([seed, int(disk), 71])
    angles = rng.uniform(0., 2. * np.pi, size=(3, len(WAVELENGTHS)))
    modes = np.column_stack((np.cos(angles.ravel()), np.sin(angles.ravel())))
    freq = modes / np.tile(WAVELENGTHS, 3)[:, None]
    phase = rng.uniform(0., 2. * np.pi, size=len(freq))
    waves = np.cos(2. * np.pi * xy @ freq.T + phase) * aperture(freq, width, disk=disk)
    return np.sqrt(2. / 3.) * waves.reshape(len(xy), 3, -1).sum(1)


@dataclass(frozen=True)
class Simulation:
    a: Assay
    b: Assay
    overlap: tuple[str, ...]
    hidden: tuple[str, ...]
    loadings: np.ndarray
    requested: np.ndarray
    twin_gap: float

    def plan(self, width):
        return Panel(self.overlap[:width], self.hidden)

    def oracle(self, width):
        """Log-rate operator diagnostic, conditional on known noiseless loadings."""
        return transferability_certificate(self.loadings[:width], self.requested, **SCENARIO)


def simulate(pitch, depth, condition, seed):
    if pitch not in PITCHES or depth not in DEPTHS or condition not in CONDITIONS:
        raise ValueError("Unsupported simulation condition")
    xa = grid(16, 100.)
    xb = grid(round(768. / pitch), pitch)
    a = field(xa, 55., seed, disk=True)
    b = field(xb, pitch, seed, disk=False)
    rng = np.random.default_rng([seed, 111])
    overlap = tuple(f"O{j:02d}" for j in range(max(WIDTHS)))
    hidden = tuple(f"Y{j:02d}" for j in range(16))

    def directions(n):
        raw = rng.normal(size=(n, len(WAVELENGTHS)))
        return raw / np.linalg.norm(raw, axis=1, keepdims=True)

    # Keep all targets fixed across panel widths and support conditions.
    requested = np.vstack((np.eye(len(WAVELENGTHS)), directions(8)))
    loadings = directions(len(overlap))
    twin_gap = 0.
    if condition == "blind":
        loadings[:, 4:] = 0.
        loadings /= np.linalg.norm(loadings, axis=1, keepdims=True)
        twin = b.copy()
        twin[:, 4:] *= -1
        if not np.array_equal(twin @ loadings.T, b @ loadings.T):
            raise ArithmeticError("A blind mode affected the observable panel")
        # Half-separation in noise-free log-rate RMS units, not a count RMSE.
        twin_gap = .5 * np.sqrt(np.mean((.6 * (b - twin) @ requested.T) ** 2))

    def draw(z, xy, level, source):
        def counts(weights, group):
            # Independent random streams keep target draws exactly paired.
            key = [seed, int(source), 0 if source else pitch, depth, group]
            rates = level * np.exp(.6 * z @ weights.T)
            return np.random.default_rng(key).poisson(rates)
        values = np.column_stack((counts(loadings, 0), counts(requested, 1)))
        return Assay(overlap + hidden, sparse.csr_matrix(values), xy)

    return Simulation(draw(a, xa, 10 * depth, True), draw(b, xb, depth, False),
                      overlap, hidden, loadings, requested, float(twin_gap))
