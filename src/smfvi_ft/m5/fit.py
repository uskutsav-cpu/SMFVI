"""A-only fits on observable panels. The neural field and the linear
certificate are separate estimators. Neither has access to fine target genes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from ..model_smfvi_gf import SMFVI_GF
from .design import Design, grouped, preflight, standardize
from .panels import Visible, digest

EPOCHS = 60
GF = "SMFVI_GF"
NO_GRAPH = "GF_no_graph"
TSVD = "Certified_design_TSVD"
RIDGE = "Panel_ridge"
SHUFFLED = "Shuffled_source"
MEAN = "Mean"
DEPTH = "Overlap_depth"
MOSAIC = "SpaMosaic"
METHODS = (GF, NO_GRAPH, TSVD, RIDGE, SHUFFLED, DEPTH, MEAN)


def inspect_design(x: Visible):
    return preflight(x.a_x, x.a_xy, x.a_pitch, x.b_x, x.b_xy, x.b_pitch, sections=x.a_sections)


def response(x: Visible):
    """Per-section standardized log counts use only coarse labels."""
    return grouped(np.log1p(x.a_y), x.a_sections, standardize)


def ridge(a, b, y, penalty=.05):
    # The input PCs and log-depth are centered. Fit a penalized slope.
    lhs = a.T @ a + (len(a) * penalty) * np.eye(a.shape[1])
    return b @ np.linalg.solve(lhs, a.T @ y)


def _neural(design, y, seed, *, graph, epochs):
    """Same architecture, initialization, epochs and loss with or without graph context."""
    torch.manual_seed(seed)
    width = design.a.focal.shape[1]
    # Unregistered tissues have no shared origin. Supply broad local context
    # to the spatial expert, never absolute positions from a different donor.
    # No supervised B batch or technical effect is available here.
    model = SMFVI_GF(mod_dim=width, tech_dim=0, out_dim=y.shape[1], spatial_dim=width,
                     c1_guardrail=True, diffusion="chebyshev")
    if not model.c1_guardrail:
        raise RuntimeError("C1 guardrail disabled")

    def inputs(field):
        x = field.focal
        values = (field.broad, x, field.local) if graph else (x, x, x)
        return tuple(torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32) for a in values)

    train = inputs(design.a)
    labels = torch.as_tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
    model.train()
    for _ in range(epochs):
        out = model(*train, neutral_tech=True, sample=True)
        loss = F.mse_loss(out["mean"], labels) + .01 * out["kl"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3., error_if_nonfinite=True)
        opt.step()
    model.eval()
    with torch.no_grad():
        # Chunk only the pointwise decoder. The CSR graph and its context
        # were already computed over the whole section, including tile edges.
        parts = inputs(design.b)
        predicted = np.concatenate([
            model(*(v[start:start + 8192] for v in parts),
                  neutral_tech=True, sample=False)["mean"].numpy()
            for start in range(0, len(parts[0]), 8192)
        ])
    return predicted, digest(*(v.detach().numpy() for v in model.state_dict().values()))


@dataclass(frozen=True)
class Predictions:
    values: dict[str, np.ndarray]
    weights: dict[str, str]

    def fingerprint(self):
        return {k: digest(v) for k, v in self.values.items()}


def fit(design: Design, y, seed, *, epochs=EPOCHS):
    if (not isinstance(epochs, int) or epochs <= 0 or y.ndim != 2 or not y.shape[1]
            or len(y) != len(design.a.focal) or not np.isfinite(y).all()):
        raise ValueError("Expected finite A-only response and positive epochs")
    a, b = design.a, design.b
    coefficients = design.inverse.solve(y / np.sqrt(len(y)))
    shuffled = np.random.default_rng(seed).permutation(len(y))
    plain = ridge(a.focal, b.focal, y)
    values = {
        MEAN: np.zeros_like(plain),
        DEPTH: ridge(a.depth, b.depth, y),
        RIDGE: plain,
        SHUFFLED: ridge(a.focal, b.focal, y[shuffled]),
        TSVD: b.basis @ coefficients,
    }
    weights = {}
    for key, use_graph in ((GF, True), (NO_GRAPH, False)):
        values[key], weights[key] = _neural(design, y, seed, graph=use_graph, epochs=epochs)
    if not all(np.isfinite(v).all() and v.shape == plain.shape for v in values.values()):
        raise ArithmeticError("Invalid prediction")
    return Predictions(values, weights)


def canary(clean, poisoned, design, result, seed, *, epochs=EPOCHS):
    """Rebuild every local stage from the poisoned raw target's allowed release."""
    if clean.fingerprint() != poisoned.fingerprint():
        raise AssertionError("Target poisoning changed the allowed release")
    check = inspect_design(poisoned)
    if design.fingerprint() != check.fingerprint() or design.audit != check.audit:
        raise AssertionError("Target poisoning changed preprocessing or the certificate")
    replay = fit(check, response(poisoned), seed, epochs=epochs)
    diff = max(float(np.max(np.abs(value - replay.values[key]))) for key, value in result.values.items())
    if diff != 0. or result.fingerprint() != replay.fingerprint() or result.weights != replay.weights:
        raise AssertionError("Poisoned-target canary failed")
    return dict(max_abs_diff=diff, allowed_sha256=clean.fingerprint(), design_sha256=design.fingerprint(),
                predictions=result.fingerprint(), parameters=result.weights)
