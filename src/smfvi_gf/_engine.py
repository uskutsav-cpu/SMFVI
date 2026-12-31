"""Mini-batch extensions to the canonical paired model and C1 objective."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from smfvi_ft import SMFVI_GF
from smfvi_ft.c1 import estimate_unsupervised_c1_overlap, support_preserving_readout
from smfvi_ft.gauge_theory import compute_identifiability_gap


@dataclass(frozen=True)
class Settings:
    epochs: int = 20
    batch_size: int = 512
    latent_dim: int = 16
    hidden_dim: int = 64
    lr: float = 0.003
    seed: int = 17
    k: int = 20
    sigma: float | None = None
    delta: float | None = None
    order: int = 12
    time: float = 1.0
    rff_features: int = 128
    hsic_weight: float = 0.04
    c1_guardrail: bool = True
    audit_steps: int = 16
    audit_rows: int = 128

    def __post_init__(self):
        for key in (
            "epochs",
            "batch_size",
            "latent_dim",
            "hidden_dim",
            "k",
            "order",
            "rff_features",
            "audit_steps",
            "audit_rows",
            "seed",
        ):
            value = getattr(self, key)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < (0 if key == "seed" else 1)
            ):
                raise ValueError(f"Invalid {key}")
        if self.rff_features % 2:
            raise ValueError("rff_features must be even for paired sine and cosine features")
        if not isinstance(self.c1_guardrail, bool):
            raise TypeError("c1_guardrail must be a boolean")
        for key in ("lr", "time", "hsic_weight"):
            value = getattr(self, key)
            if not np.isfinite(value) or value < 0 or (key == "lr" and value == 0):
                raise ValueError(f"Invalid {key}")


class RFFHSIC:
    """Approximate the normalized RBF HSIC in smfvi_ft.gauge_theory.

    A fixed Gaussian draw and paired cos/sin features avoid phase noise.
    Centering the features centers the implicit kernel. The normalized
    statistic uses three small cross-products, never an N by N kernel.
    """

    def __init__(self, dx, dy, features, seed):
        gen = torch.Generator().manual_seed(seed)
        self.wx = torch.randn(dx, features // 2, generator=gen)
        self.wy = torch.randn(dy, features // 2, generator=gen)

    @staticmethod
    def _features(x, w, sigma):
        if sigma is None:
            # Linear-size median heuristic. The input is already shuffled.
            d2 = (x.detach() - x.detach().roll(1, 0)).square().sum(1)
            sigma = d2.median().clamp_min(1e-4).sqrt()
        angles = x @ w / sigma
        phi = torch.cat([angles.cos(), angles.sin()], dim=1)
        return phi - phi.mean(0)

    def __call__(self, x, y, *, sigma_x=None, sigma_y=None):
        if len(x) < 4:
            return x.sum() * 0
        a = self._features(x, self.wx, sigma_x)
        b = self._features(y, self.wy, sigma_y)
        numerator = (a.T @ b).square().sum()
        norm = torch.linalg.vector_norm(a.T @ a) * torch.linalg.vector_norm(b.T @ b)
        return numerator / norm.clamp_min(1e-8)


class AnchoredField(nn.Module):
    """Paired PoE with a pointwise anchor over observed batch categories.

    The canonical paired forward supplies the sampled biological prediction
    and posterior mean z. Center the *nonlinear* decoder contrasts at each
    fixed z, using a uniform reference over levels, even for unbalanced data.
    The same differentiable projection is used by the Delta_ID probes.
    """

    def __init__(self, mod_dim, out_dim, levels, cfg):
        super().__init__()
        self.field = SMFVI_GF(
            mod_dim,
            levels,
            out_dim,
            latent_dim=cfg.latent_dim,
            hidden_dim=cfg.hidden_dim,
            c1_guardrail=cfg.c1_guardrail,
            diffusion="chebyshev",
        )
        self.register_buffer("reference", torch.eye(levels))

    def forward(self, coords, focal, coupled, labels):
        out = self.field(coords, focal, coupled, neutral_tech=True, sample=self.training)
        z = out["z_bio"]
        h = len(self.reference)
        # Subtracting the context average cancels the common D(z,0) term.
        grid = self.field.dec(
            torch.cat(
                [
                    z[:, None, :].expand(-1, h, -1),
                    self.reference[None].expand(len(z), -1, -1),
                ],
                dim=-1,
            )
        )
        delta = grid - grid.mean(dim=1, keepdim=True)
        effect = delta[torch.arange(len(z)), labels]
        return out["bio_mean"] + effect, out["bio_mean"], z, out["kl"], delta


@dataclass
class Block:
    index: np.ndarray
    weights: torch.Tensor
    anchors: torch.Tensor
    eligible: torch.Tensor

    def alignment(self, z, labels, field, rff, cfg):
        """M4a anchor loss, with normalized RFF-HSIC on supported rows."""
        total = self.weights.sum()
        if total < 1:
            return z.sum() * 0, False
        valid = self.anchors >= 0
        near = z.detach()[self.anchors.clamp_min(0)]
        center = (near * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        loss = 0.65 * (self.weights * (z - center).square().mean(1)).sum() / total
        high = self.eligible
        use_hsic = (
            len(high) >= 32 and cfg.hsic_weight > 0 and torch.unique(labels[high]).numel() > 1
        )
        if use_hsic:
            hsic = rff(z[high], field.reference[labels[high]], sigma_y=2**0.5)
            loss = loss + cfg.hsic_weight * self.weights.mean() * hsic
        return loss, use_hsic


def support_blocks(focal, labels, cfg, rng):
    """Fix shuffled neighborhoods once. The exact cosine search is block-local."""
    n = len(labels)
    blocks = []
    active = 0
    mass = 0.0
    multiple = labels.max() > 0
    # Equal-sized partitions avoid a tiny unsupported tail.
    for ix in np.array_split(rng.permutation(n), (n + cfg.batch_size - 1) // cfg.batch_size):
        if multiple and cfg.c1_guardrail:
            support = estimate_unsupervised_c1_overlap(focal[ix], labels[ix])
            weights = torch.from_numpy(support["weights"])
            anchors = torch.from_numpy(support["anchor_idx"])
        else:
            weights = torch.zeros(len(ix))
            anchors = torch.empty(len(ix), 0, dtype=torch.long)
        active += int(torch.count_nonzero(weights))
        mass += float(weights.sum())
        blocks.append(Block(ix, weights, anchors, torch.where(weights > 0.35)[0]))
    status = "disabled" if not cfg.c1_guardrail else "single_batch"
    if multiple and cfg.c1_guardrail:
        status = "active" if active else "no_overlap"
    return blocks, {
        "status": status,
        "active_fraction": active / n,
        "mean_weight": mass / n,
        "blocks": len(blocks),
        "scope": "shuffled_block_cosine",
        "k_top": 5,
        "threshold": 0.52,
        "span": 0.28,
    }


@dataclass
class Inputs:
    coords: torch.Tensor
    focal: torch.Tensor
    coupled: torch.Tensor
    labels: torch.Tensor

    def rows(self, ix):
        return self.coords[ix], self.focal[ix], self.coupled[ix], self.labels[ix]


def train(inputs, target, cfg):
    rng = np.random.default_rng(cfg.seed)
    blocks, c1 = support_blocks(inputs.focal.numpy(), inputs.labels.numpy(), cfg, rng)
    levels = int(inputs.labels.max()) + 1
    field = AnchoredField(inputs.focal.shape[1], target.shape[1], levels, cfg).float()
    rff = RFFHSIC(cfg.latent_dim, levels, cfg.rff_features, cfg.seed + 1)
    optimizer = torch.optim.AdamW(field.parameters(), lr=cfg.lr, weight_decay=1e-3)
    field.train()
    hsic_steps = 0
    trace = []
    visits = np.zeros(len(inputs.labels), dtype=np.int64)
    for _ in range(cfg.epochs):
        objective = 0.0
        for j in rng.permutation(len(blocks)):
            block = blocks[j]
            ix = block.index
            batch = inputs.rows(ix)
            optimizer.zero_grad(set_to_none=True)
            prediction, _, z, kl, _ = field(*batch)
            alignment, used = block.alignment(z, batch[-1], field, rff, cfg)
            loss = F.mse_loss(prediction, target.rows(ix)) + 0.005 * kl + alignment
            loss.backward()
            nn.utils.clip_grad_norm_(field.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
            objective += float(loss.detach()) * len(ix)
            visits[ix] += 1
            hsic_steps += int(used)
        trace.append(objective / len(visits))
    if not np.all(visits == cfg.epochs):
        raise RuntimeError("Incomplete epoch coverage")
    field.eval()
    return (
        field,
        c1,
        {
            "epochs": cfg.epochs,
            "steps": len(blocks) * cfg.epochs,
            "rff_hsic_steps": hsic_steps,
            "spot_visits": int(visits.sum()),
            "min_visits": int(visits.min()),
            "max_visits": int(visits.max()),
            "loss_first": trace[0],
            "loss_last": trace[-1],
            "dtype": "float32",
        },
    )


@torch.inference_mode()
def infer(field, inputs, target, cfg, c1, store_reconstructed):
    n, genes = target.shape
    latent = np.empty((n, cfg.latent_dim), np.float32)
    reconstructed = np.empty((n, genes), np.float32) if store_reconstructed else None
    maximum = 0.0
    effect_max = 0.0
    checked = 0
    for start in range(0, n, cfg.batch_size):
        ix = slice(start, min(n, start + cfg.batch_size))
        pred, _, z, _, delta = field(*inputs.rows(ix))
        # Reduce only over technical conditions, then maximize over spots AND genes.
        residual = float(delta.mean(dim=1).abs().amax())
        if not residual < 1e-5 or not torch.isfinite(pred).all():
            raise FloatingPointError(f"C2-NL or prediction failure at row {start}: {residual}")
        maximum = max(maximum, residual)
        effect_max = max(effect_max, float(delta.abs().amax()))
        checked += len(z)
        latent[ix] = z.numpy()
        if store_reconstructed:
            reconstructed[ix] = target.inverse(pred.numpy(), ix)
    if c1["status"] in ("active", "no_overlap"):
        embedding = support_preserving_readout(
            latent, inputs.focal.numpy(), c1["mean_weight"]
        ).astype(np.float32)
    else:
        embedding = latent.copy()
    if not np.isfinite(embedding).all() or not np.isfinite(latent).all():
        raise FloatingPointError("Nonfinite embedding")
    return (
        embedding,
        latent,
        reconstructed,
        {
            "c2nl_max_abs_error": maximum,
            "c2nl_rows": checked,
            "max_abs_technical_effect": effect_max,
            "reference_levels": len(field.reference),
            "reference_measure": "uniform_over_observed_levels",
        },
    )


def probe_gap(field, inputs, target, cfg):
    """Feasible lower bound using the canonical adversarial orbit optimizer."""
    rng = np.random.default_rng(cfg.seed + 2)
    ix = rng.choice(target.shape[0], min(cfg.audit_rows, target.shape[0]), replace=False)
    batch = inputs.rows(ix)
    if len(ix) * target.shape[1] < 2:
        raise ValueError("Delta_ID requires at least two scalar observations")
    result = compute_identifiability_gap(
        field,
        lambda m: m(*batch)[0],
        lambda m: m(*batch)[1],
        target.rows(ix),
        seed=cfg.seed,
        n_restarts=2,
        n_steps=cfg.audit_steps,
    )
    metrics = {k: v for k, v in asdict(result).items() if v is not None}
    if not all(np.isfinite(v) for v in metrics.values()):
        raise FloatingPointError("Nonfinite Delta_ID probe")
    return dict(
        **metrics,
        rows=len(ix),
        steps=cfg.audit_steps,
        restarts=2,
        method="projected_gradient_lower_bound",
    )
