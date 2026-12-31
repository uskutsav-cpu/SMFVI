"""A second, explicit latent-program model tying the mode law to real panel width."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..transferability import TransferOperator
from .benchmark import key
from .cohorts import WIDTHS
from .design import standardize
from .panels import Panel, digest, publish
from .phase import SEEDS
from .scoring import score

PROGRAMS = (8, 16, 32, 64)


@dataclass(frozen=True)
class Dictionary:
    """Fixed gene loadings, learned once from the complete coarse panel only."""
    panel: Panel
    vectors: np.ndarray

    @classmethod
    def from_source(cls, source, panel):
        x = source.read(panel.overlap + panel.hidden)
        _, s, vt = np.linalg.svd(standardize(np.log1p(x)), full_matrices=False)
        if len(s) < max(PROGRAMS) or s[max(PROGRAMS)-1] < 1e-10 * s[0]:
            raise ValueError("Insufficient independent source programs")
        return cls(panel, vt[:max(PROGRAMS)].T.copy())

    def operators(self, width, rank):
        if not 0 < width <= len(self.panel.overlap) or rank not in PROGRAMS:
            raise ValueError("Unsupported program rank or panel width")
        h = len(self.panel.hidden)
        a = self.vectors[:width, :rank] / np.sqrt(width)
        t = self.vectors[-h:, :rank] / np.sqrt(h)
        return TransferOperator.from_design(a), t

    @property
    def scenario(self):
        # RMS per observed or hidden entry. On A the mean squared norm of
        # all 304 standardized entries is at most 304. B may differ.
        return dict(radius=float(np.sqrt(len(self.vectors))), noise=.05, drift=0., tolerance=.25)


def frontier(library, rank):
    """Check every prefix. Only the exact zero-noise criterion must be monotone."""
    seen = False
    for m in range(1, len(library.panel.overlap) + 1):
        op, t = library.operators(m, rank)
        cert = op.certificate(t, **library.scenario)
        if seen and not cert.identifiable:
            raise ArithmeticError("Inconsistent numerical rank on a nested panel")
        seen |= cert.identifiable
        yield dict(programs=rank, width=m, rank=cert.rank, identifiable=cert.identifiable,
                   relative_null_defect=cert.relative_null_defect, gain=cert.noise_gain,
                   bound=cert.error_bound, operator_pass=cert.certified)


def infer(library, b_overlap, rank):
    """Use the measured B matrix alone. The same unknown program vector
    explains all genes at each position under this model. No query labels,
    physical features, neural weights or A/B registration are needed here.
    """
    n, m = b_overlap.shape
    op, t = library.operators(m, rank)
    h = len(t)
    y = standardize(np.log1p(b_overlap)).T / np.sqrt(n * m)
    cert = op.certificate(t, **library.scenario)
    minimum = op.minimum_source_noise(y, radius=cert.radius, joint=True)
    values = (t @ op.solve(y)).T * np.sqrt(n * h)
    return values, dict(minimum_observation_noise=minimum, feasible=minimum <= cert.noise + 1e-10,
                        gain=cert.noise_gain, bound=cert.error_bound, identifiable=cert.identifiable,
                        operator_pass=cert.certified, prediction_sha256=digest(values))


def experiment(case, seed):
    """Only score after all twenty predictions for this panel have been frozen."""
    if case.study != "cross":
        raise ValueError("The program study is a regional sensitivity analysis")
    full = case.plan(seed)
    lib = Dictionary.from_source(case.a, full)
    info = dict(slide=case.slide, unit=case.unit, seed=seed, library_sha256=digest(lib.vectors))
    boundaries = [dict(info, **row) for rank in PROGRAMS for row in frontier(lib, rank)]
    replay = seed == SEEDS[0]
    poison = case.b.poisoned(full.hidden) if replay else None
    pending = []
    for width in WIDTHS:
        p = Panel(full.overlap[:width], full.hidden)
        raw = publish(case.a, case.b, p, case.pitch_a, case.pitch_b)
        name = key(case.study, case.slide, case.fold, case.pitch_a, seed, width)
        allowed = raw.fingerprint()
        if replay:
            changed = publish(case.a, poison, p, case.pitch_a, case.pitch_b)
            if allowed != changed.fingerprint():
                raise AssertionError("Program release changed on poisoned B")
        predictions, checks = {}, {}
        for rank in PROGRAMS:
            values, check = infer(lib, raw.b_x, rank)
            diff = None
            if replay:
                other, repeated = infer(lib, changed.b_x, rank)
                diff = float(np.max(np.abs(other - values)))
                if diff != 0. or repeated != check:
                    raise AssertionError("Program prediction changed on poisoned B")
            predictions[rank] = values
            checks[rank] = dict(info, run=name, width=width, programs=rank, allowed_sha256=allowed,
                                replay=replay, max_abs_diff=diff, **check)
        pending.append((predictions, raw.b_x.sum(1), checks))
    truth = case.b.read(full.hidden)
    target_id = digest(truth)
    assays = []
    for predictions, depth, checks in pending:
        results, z = score(truth, predictions, case.b.xy, depth, case.pitch_b, 55.)
        for rank, values in predictions.items():
            macro, _ = results[rank]
            rms = float(np.sqrt(np.mean((values - z) ** 2)))
            assays.append(dict(checks[rank], truth_sha256=target_id, field_rms=rms, **macro))
    return dict(frontier=boundaries, assays=assays)
