"""Pre-training identifiability and stability of a specified shared linear readout.

Only the two operators are needed. No labels, neural weights or held-out
outcomes enter the certificate. The calculation is exact in real arithmetic
for fixed operators and conditional bounds. Floating-point rank decisions
are reported separately from deliberate regularization.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np


def critical_overlap(coarse_modes: int, requested_modes: int) -> int:
    """Sharp threshold for the independent nested-mode model only."""
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0
           for n in (coarse_modes, requested_modes)):
        raise ValueError("Mode counts must be nonnegative integers")
    return max(0, int(requested_modes) - int(coarse_modes))


def _matrix(a, name):
    x = np.asarray(a)
    if (x.ndim != 2 or not all(x.shape) or x.dtype.kind not in "iuf"
            or not np.isfinite(x).all()):
        raise ValueError(f"{name} must be a finite, nonempty real matrix")
    return np.asarray(x, dtype=np.float64)


def _norm(x):
    return float(np.linalg.svd(x, compute_uv=False)[0]) if x.size else 0.


def _nonnegative(**limits):
    if any(not np.isfinite(x) or x < 0 for x in limits.values()):
        raise ValueError("Expected finite nonnegative " + ", ".join(limits))


@dataclass(frozen=True)
class TransferabilityCertificate:
    """Conditional error = defect × radius + noise_gain × noise + drift.

    Norms are Euclidean for one gene and Frobenius for a matrix of genes.
    A pass is a sufficient tolerance check. A failed bound is inconclusive
    about accuracy. "identifiable" uses the numerical rank of A, and
    "retained_rank" also applies the user's regularization cutoff.
    """
    dimension: int
    rank: int
    retained_rank: int
    rank_rtol: float
    cutoff: float
    identifiable: bool
    relative_null_defect: float
    request_norm: float
    defect: float
    noise_gain: float
    noise: float
    radius: float
    drift: float
    tolerance: float

    @property
    def error_bound(self):
        return self.defect * self.radius + self.noise_gain * self.noise + self.drift

    @property
    def certified(self):
        return self.error_bound <= self.tolerance

    def record(self):
        return dict(asdict(self), error_bound=self.error_bound, certified=self.certified)


@dataclass(frozen=True)
class TransferOperator:
    """Factorized truncated pseudoinverse. Never forms a target-by-source matrix."""
    left: np.ndarray
    singular: np.ndarray
    right: np.ndarray
    rank: int
    retained: int
    rtol: float
    cutoff: float

    @classmethod
    def from_design(cls, source, *, rcond: float = 0.):
        a = _matrix(source, "source")
        if not np.isfinite(rcond) or not 0 <= rcond < 1:
            raise ValueError("rcond must be in [0,1)")
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        rtol = float(max(a.shape) * np.finfo(np.float64).eps)
        rank = int(np.sum(s > s[0] * rtol))
        cutoff = max(rtol, rcond) * float(s[0])
        return cls(u, s, vt.T, rank, int(np.sum(s > cutoff)), rtol, cutoff)

    def _request(self, request):
        t = _matrix(request, "request")
        if t.shape[1] != self.right.shape[0]:
            raise ValueError("source and request must act on the same coefficient space")
        return t

    def _residual(self, t, rank):
        if rank == t.shape[1]:
            return np.zeros_like(t)
        v = self.right[:, :rank]
        return t - (t @ v) @ v.T

    def certificate(self, request, *, noise: float, radius: float,
                    drift: float, tolerance: float) -> TransferabilityCertificate:
        """Bound ||T A⁺ y - truth|| for y = A w + e and truth = T w + d.

        Requires ||e|| ≤ noise, ||w|| ≤ radius and ||d|| ≤ drift. In
        particular a bound with drift=0 asserts *no* platform-specific
        deviation. Callers must supply this explicitly.
        """
        _nonnegative(noise=noise, radius=radius, drift=drift, tolerance=tolerance)
        t = self._request(request)
        k = self.retained
        norm = _norm(t)
        null = _norm(self._residual(t, self.rank)) if self.rank < t.shape[1] else 0.
        relative = null / norm if norm else 0.
        defect = null if k == self.rank else _norm(self._residual(t, k))
        # The omitted right factor U_kᵀ has orthonormal rows.
        gain = _norm((t @ self.right[:, :k]) / self.singular[:k])
        if not np.isfinite([norm, relative, defect, gain]).all():
            raise ArithmeticError("Non-finite spectral calculation")
        return TransferabilityCertificate(
            t.shape[1], self.rank, k, self.rtol, self.cutoff,
            relative <= 32 * self.rtol, relative, norm, defect, gain,
            float(noise), float(radius), float(drift), float(tolerance),
        )

    @property
    def minimum_stretch(self):
        """Smallest output norm on the input unit sphere, using numerical rank."""
        return float(self.singular[-1]) if self.rank == self.right.shape[0] else 0.

    def full_field_minimax(self, *, noise: float, radius: float):
        """Sharp Euclidean error for recovering the entire input vector.

        Applies to the radius ball, identity request and zero drift. No
        arbitrary requested operator or shared-readout model is implied.
        The best decoder is either zero or the *untruncated* least-squares
        inverse, independent of the user cutoff. The lower bound comes
        from two opposite states on the weakest direction, both consistent
        with the zero observation. See sharp_noisy_block_threshold in Lean.
        """
        _nonnegative(noise=noise, radius=radius)
        s = self.minimum_stretch
        return min(float(radius), float(noise) / s) if s else float(radius)

    def blind_direction(self, request):
        """Unit right singular vector of the numerical null residual, or None."""
        t = self._request(request)
        if self.rank == t.shape[1]:
            return None
        residual = self._residual(t, self.rank)
        _, s, vt = np.linalg.svd(residual, full_matrices=False)
        if s[0] <= 32 * self.rtol * _norm(t):
            return None
        v = self.right[:, :self.rank]
        witness = vt[0] - v @ (v.T @ vt[0])
        return witness / np.linalg.norm(witness)

    def _observed(self, observed):
        y = np.asarray(observed)
        if y.ndim not in (1, 2) or len(y) != len(self.left):
            raise ValueError("Expected one label vector per source row")
        return _matrix(y.reshape(len(y), -1), "observed"), y.ndim == 1

    def minimum_source_noise(self, observed, *, radius: float, joint: bool = False):
        """Smallest possible ||Aw-y|| for ||w|| ≤ radius.

        By default each observed column has an independent radius. With
        joint=True use one Frobenius radius and residual for the whole array.
        This pre-fit falsification check uses the observation only. It
        considers the full numerical rank, independent of the decoder's
        cutoff. A feasible budget says nothing about target-side drift.
        """
        _nonnegative(radius=radius)
        y, vector = self._observed(observed)
        u = self.left[:, :self.rank]
        s = self.singular[:self.rank, None]
        if radius == 0 or self.rank == 0:
            return float(np.linalg.norm(y)) if vector or joint else np.linalg.norm(y, axis=0)
        else:
            z = u.T @ y
            if joint:
                # The multiplier is shared by all columns. Row norms in the
                # singular basis retain both squared Frobenius norms exactly.
                outside_span = np.linalg.norm(y - u @ z)
                z = np.linalg.norm(z, axis=1, keepdims=True)
            coef = z / s
            active = np.linalg.norm(coef, axis=0) > radius
            if active.any():
                # The trust-region solution has entries s*z / (s² + λ).
                # Its norm decreases with λ. ||s*z|| / radius is an upper bracket.
                numer = s * z[:, active]
                hi = np.linalg.norm(numer, axis=0) / radius
                lo = np.zeros_like(hi)
                # A large leading mode can put the initial upper bracket
                # many orders above the smallest squared singular value.
                # Resolve the smallest denominator to double precision even
                # then. A fixed number of halvings can reject feasible data.
                if not np.isfinite(hi).all() or np.any(hi <= 0.):
                    raise ArithmeticError("Rescale the source design and observations")
                bits = int(np.ceil(np.log2(hi.max()) - 2 * np.log2(s[-1, 0])))
                for _ in range(max(80, 55 + bits)):
                    mid = lo + (hi - lo) / 2.
                    outside = np.linalg.norm(numer / (s * s + mid), axis=0) > radius
                    lo = np.where(outside, mid, lo)
                    hi = np.where(outside, hi, mid)
                coef[:, active] = numer / (s * s + hi)
            if joint:
                return float(np.hypot(outside_span, np.linalg.norm(z - s * coef)))
            noise = np.linalg.norm(y - u @ (s * coef), axis=0)
        return float(noise[0]) if vector else noise

    def solve(self, observed):
        """Minimum-norm coefficients from observed A-side values only."""
        matrix, vector = self._observed(observed)
        k = self.retained
        w = self.right[:, :k] @ ((self.left[:, :k].T @ matrix) / self.singular[:k, None])
        return w[:, 0] if vector else w


def transferability_certificate(source, request, *, noise: float, radius: float,
                                drift: float, tolerance: float, rcond: float = 0.):
    """Compute the certificate before fitting. Inputs have shape (rows, features)."""
    return TransferOperator.from_design(source, rcond=rcond).certificate(
        request, noise=noise, radius=radius, drift=drift, tolerance=tolerance,
    )


def resolution_frontier(source, bands, *, noise: float, radius: float,
                        drift: float, tolerance: float, rcond: float = 0.):
    """Check coarse-to-fine requests in order, under a uniform per-band budget.

    A prefix passes only if EVERY included band passes. A later easy band
    cannot make up for a missed contrast. This works with dependent bands
    and never builds the stacked target or assumes an ordering of eigenvectors.
    Supply an iterable of (label, matrix) pairs, coarsest first.
    """
    op = TransferOperator.from_design(source, rcond=rcond)
    rows = []
    identified = True
    worst = 0.
    for label, matrix in bands:
        check = op.certificate(matrix, noise=noise, radius=radius,
                               drift=drift, tolerance=tolerance)
        identified = identified and check.identifiable
        worst = max(worst, check.error_bound)
        rows.append(dict(band=label, **check.record(), prefix_bound=worst,
                         prefix_certified=worst <= tolerance, prefix_identifiable=identified))
    if not rows:
        raise ValueError("Supply at least one requested band")
    return rows
