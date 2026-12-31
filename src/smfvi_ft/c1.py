"""Training-support guardrail for fully observed multi-batch integration.

C1 is a support assumption. A cosine neighbor score can restrict alignment
where support looks poor, but cannot certify identifiability. Neither the
overlap estimator nor the readout receives cell-type or marker labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional as F

from .gauge_theory import hsic_rbf

if TYPE_CHECKING:
    from .model_smfvi_gf import SMFVIGF_Paired


def estimate_unsupervised_c1_overlap(
    X_features: np.ndarray,
    batch_labels: np.ndarray,
    *,
    k_top: int = 5,
    threshold: float = 0.52,
    span: float = 0.28,
    block_size: int = 256,
) -> dict[str, np.ndarray | float]:
    """M1 cross/within cosine support, in row blocks with bounded memory.

    This exact search is quadratic in *time*. It only runs once per multi-
    section integration fit, never in the sparse spatial operator. A missing
    within- or cross-batch comparison gives zero pull. Small groups use all
    available neighbors, with the three-anchor mean shortened if necessary.
    """
    x = np.asarray(X_features, dtype=np.float64)
    b = np.asarray(batch_labels)
    if (x.ndim != 2 or not all(x.shape) or b.shape != (len(x),)
            or not np.isfinite(x).all()
            or (b.dtype.kind in "fc" and not np.isfinite(b).all())):
        raise ValueError("Expected finite features [spots, channels] and one batch per spot")
    if (not all(isinstance(k, Integral) and k > 0 for k in (k_top, block_size))
            or not np.isfinite((threshold, span)).all() or span <= 0):
        raise ValueError("Invalid overlap settings")
    n = len(x)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    ratio = np.zeros(n)
    anchors = np.full((n, min(3, k_top)), -1, dtype=np.int64)
    valid = np.zeros(n, dtype=bool)
    if np.unique(b).size > 1:
        for start in range(0, n, block_size):
            end = min(start + block_size, n)
            ix = np.arange(start, end)
            sim = x[start:end] @ x.T
            same = b[start:end, None] == b[None, :]
            sim[np.arange(len(ix)), ix] = -np.inf
            k = min(k_top, n - 1)
            cross = np.where(same, -np.inf, sim)
            # Use the original partial sort, followed by descending cosine.
            top = np.argpartition(cross, -k, axis=1)[:, -k:]
            vals = np.take_along_axis(cross, top, axis=1)
            order = np.argsort(-vals, axis=1)
            top = np.take_along_axis(top, order, axis=1)
            vals = np.take_along_axis(vals, order, axis=1)
            width = min(k, anchors.shape[1])
            anchors[ix, :width] = np.where(np.isfinite(vals[:, :width]), top[:, :width], -1)
            inner = np.partition(np.where(same, sim, -np.inf), -k, axis=1)[:, -k:]
            n_cross = np.isfinite(vals).sum(axis=1)
            n_inner = np.isfinite(inner).sum(axis=1)
            cross_mean = np.where(np.isfinite(vals), vals, 0).sum(1) / np.maximum(n_cross, 1)
            within_mean = np.where(np.isfinite(inner), inner, 0).sum(1) / np.maximum(n_inner, 1)
            valid[ix] = (n_cross > 0) & (n_inner > 0) & (within_mean > 0)
            ratio[ix] = np.where(valid[ix], cross_mean / np.maximum(within_mean, 1e-4), 0)
    weights = np.where(valid, np.clip((ratio - threshold) / span, 0, 1), 0).astype(np.float32)
    return dict(ratio=ratio.astype(np.float32), weights=weights, anchor_idx=anchors,
                median_ratio=float(np.median(ratio)), active_fraction=float(np.mean(weights > 0)),
                mean_weight=float(weights.mean()))


def c1_guardrailed_alignment_loss(
    z_bio: torch.Tensor, batch_oh: torch.Tensor, w_c1: torch.Tensor,
    anchor_idx: torch.Tensor, rng: np.random.Generator,
) -> torch.Tensor:
    """M1 loss. A zero-weight spot has no direct alignment or HSIC gradient."""
    total = w_c1.sum()
    if float(total) < 1:
        return z_bio.sum() * 0
    keep = anchor_idx >= 0
    neighbors = z_bio.detach()[anchor_idx.clamp_min(0)]
    anchors = (neighbors * keep[..., None]).sum(1) / keep.sum(1, keepdim=True).clamp_min(1)
    penalty = 0.65 * ((w_c1 * (z_bio - anchors).square().mean(-1)).sum() / total)
    high = torch.nonzero(w_c1 > 0.35, as_tuple=True)[0].cpu().numpy()
    if len(high) >= 32:
        sub = rng.choice(high, min(192, len(high)), replace=False)
        if torch.unique(batch_oh[sub], dim=0).shape[0] > 1:
            penalty = penalty + (0.04 * float(w_c1.mean())) * hsic_rbf(z_bio[sub], batch_oh[sub])
    return penalty


def support_preserving_readout(
    latent: np.ndarray, companion: np.ndarray, mean_overlap: float,
) -> np.ndarray:
    """Retain measured companion variation at low support without using RNA markers.

    Center each block and match total variance before attenuating the observed
    block by the unsupported fraction. Project back to the original latent
    width, keeping the integration comparison dimension-matched.
    """
    z = np.asarray(latent, dtype=np.float64)
    m = np.asarray(companion, dtype=np.float64)
    if (z.ndim != 2 or m.ndim != 2 or len(z) != len(m) or not all(z.shape)
            or not all(m.shape) or not 0 <= mean_overlap <= 1
            or not np.isfinite(z).all() or not np.isfinite(m).all()):
        raise ValueError("Invalid latent, companion or mean overlap")
    if mean_overlap == 1:
        return z.copy()
    z = z - z.mean(0)
    m = m - m.mean(0)
    zn, mn = np.linalg.norm(z), np.linalg.norm(m)
    if mn == 0:
        return z
    gain = (1 - mean_overlap) * (zn if zn > 0 else mn) / mn
    joined = np.column_stack((z, gain * m))
    u, s, _ = np.linalg.svd(joined, full_matrices=False)
    d = z.shape[1]
    reduced = u[:, :d] * s[:d]
    return np.pad(reduced, ((0, 0), (0, d - reduced.shape[1])))


@dataclass(frozen=True)
class IntegrationResult:
    """Use embedding for comparison. latent retains the unmodified encoder output."""
    embedding: np.ndarray
    latent: np.ndarray
    mean_overlap: float
    weights: np.ndarray


def fit_integration(
    model: SMFVIGF_Paired, coords: np.ndarray, companion: np.ndarray,
    target: np.ndarray, batch_labels: np.ndarray, *, seed: int,
    support_features: np.ndarray | None = None, epochs: int = 150,
    global_hsic_weight: float | None = None,
) -> IntegrationResult:
    """Fit an initialized paired model on a fully observed integration cohort.

    For reproducible initialization set the torch seed *before* creating the
    model. The single-section prediction task does not call this function.
    """
    if global_hsic_weight is not None and model.c1_guardrail:
        raise ValueError("Global HSIC requires the explicit c1_guardrail=False ablation")
    weight = 0.35 if global_hsic_weight is None else global_hsic_weight
    if not np.isfinite(weight) or weight < 0 or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("Invalid global HSIC weight or epoch count")
    param = next(model.parameters())
    dtype = np.float64 if param.dtype == torch.float64 else np.float32
    arrays = [np.asarray(a, dtype=dtype) for a in (coords, companion, target)]
    batches = np.asarray(batch_labels)
    n = batches.size
    widths = (model.spatial_dim or 2, model.mod_dim, model.out_dim)
    if (not n or batches.ndim != 1 or any(
            a.shape != (n, width) or not np.isfinite(a).all()
            for a, width in zip(arrays, widths, strict=True))):
        raise ValueError("Invalid integration rows or feature dimensions")
    levels, labels = np.unique(batches, return_inverse=True)
    if len(levels) != model.tech_dim:
        raise ValueError("tech_dim must equal the number of batches")
    features = np.hstack(arrays[1:]) if support_features is None else support_features
    support = estimate_unsupervised_c1_overlap(features, batches)
    options = dict(device=param.device, dtype=param.dtype)
    ct, mt, yt = (torch.as_tensor(a, **options) for a in arrays)
    bt = torch.as_tensor(np.eye(len(levels), dtype=dtype)[labels], **options)
    weights = torch.as_tensor(support["weights"], **options)
    anchors = torch.as_tensor(support["anchor_idx"], device=param.device)
    rng = np.random.default_rng(seed + (1000 if model.c1_guardrail else 0))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    model.train()
    for _ in range(epochs):
        out = model(ct, mt, mt, bt, sample=True)
        loss = F.mse_loss(out["mean"], yt) + 0.005 * out["kl"]
        if model.c1_guardrail:
            loss = loss + c1_guardrailed_alignment_loss(out["z_bio"], bt, weights, anchors, rng)
        elif weight and len(levels) > 1:
            sub = rng.choice(n, min(256, n), replace=False)
            loss = loss + weight * hsic_rbf(out["z_bio"][sub], bt[sub])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        model.refresh_gauge_anchor(ct, mt, mt, bt)
        latent = model(ct, mt, mt, bt, neutral_tech=True, sample=False)["z_bio"].cpu().numpy()
    embedding = latent
    if model.c1_guardrail and len(levels) > 1:
        embedding = support_preserving_readout(latent, companion, support["mean_weight"])
    return IntegrationResult(embedding, latent, support["mean_weight"], support["weights"])
