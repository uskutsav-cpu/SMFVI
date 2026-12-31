"""Single-section SMFVI-GF training with a separate query-RNA-free input boundary."""
from __future__ import annotations

from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .baselines import build_spatial_basis
from .model_smfvi_gf import SMFVI_GF
from .sparse_diffusion import build_coupled_graph, torch_sparse
from .spatial_topology import build_spatial_diffusion_operator, multiscale_topology_loss_torch


@dataclass(frozen=True)
class PairedFold:
    """Only companion-side covariates can span the training and query spots."""
    tr_idx: np.ndarray
    va_idx: np.ndarray
    xy_all: np.ndarray
    coord_all: np.ndarray
    mf_all: np.ndarray
    tech_all: np.ndarray
    y_tr: np.ndarray
    y_mu: np.ndarray
    y_sd: np.ndarray

    @classmethod
    def from_phase4(cls, values):
        return cls(**{f.name: values[f.name] for f in fields(cls)})

    def __post_init__(self):
        n, nt = len(self.xy_all), len(self.tr_idx)
        numeric = (self.xy_all, self.coord_all, self.mf_all, self.tech_all,
                   self.y_tr, self.y_mu, self.y_sd)
        if any(not np.isfinite(a).all() for a in numeric):
            raise ValueError("Non-finite paired input")
        idx = np.concatenate([self.tr_idx, self.va_idx])
        if (not nt or not len(self.va_idx) or idx.ndim != 1 or idx.dtype.kind not in "iu"
                or idx.min() < 0 or idx.max() >= n or len(np.unique(idx)) != len(idx)):
            raise ValueError("Overlapping or invalid training and query indices")
        if (self.coord_all.shape != (n, 2) or self.xy_all.shape != (n, 2)
                or any(a.ndim != 2 or len(a) != n for a in (self.mf_all, self.tech_all))
                or self.y_tr.ndim != 2 or len(self.y_tr) != nt or not self.y_tr.shape[1]
                or self.y_mu.shape not in ((self.y_tr.shape[1],), (1, self.y_tr.shape[1]))
                or self.y_sd.shape != self.y_mu.shape
                or np.any(self.y_sd <= 0)):
            raise ValueError("Misaligned inputs or RNA outside training rows")


class LaplacianConsistency(nn.Module):
    """Optional high-frequency amplitude term, fitted to training RNA only.

    The graph is determined by the measured companion. Its normalized
    Laplacian acts on the leading training-RNA PCs. Matching RMS per PC is
    a differentiable surrogate for local variation, not a homology loss.
    """

    def __init__(self, xy, companion, target, *, sigma: float, k: int = 20):
        super().__init__()
        if len(xy) != len(target):
            raise ValueError("Laplacian consistency requires the training subgraph")
        graph = build_coupled_graph(xy, companion, sigma=sigma, k=k)
        lap = torch_sparse(graph.laplacian, dtype=target.dtype, device=target.device)
        self.register_buffer("laplacian", lap)
        basis = np.linalg.svd(target.detach().cpu().numpy(), full_matrices=False)[2][:16].T
        self.register_buffer("basis", torch.as_tensor(basis, dtype=target.dtype, device=target.device))
        with torch.no_grad():
            self.register_buffer("reference", self._amplitude(target))

    def _amplitude(self, signal):
        diff = torch.sparse.mm(self.laplacian, signal @ self.basis)
        return (diff.square().mean(0) + 1e-6).sqrt()

    def forward(self, prediction):
        return (self._amplitude(prediction) - self.reference).square().mean()


def train_paired(
    fold: PairedFold, *, seed: int, mux: bool = False, epochs: int | None = None,
    laplacian_weight: float = 0., diffusion: str = "one_step", c1_guardrail: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the frozen Phase 4 protein or upgraded Mux recipe on one section.

    A single section has no cross-batch penalty in either mode. The optional
    Laplacian term is independent of the C1 policy. All RNA-dependent state
    (including the gauge anchor and PCA) uses only the training partition.
    """
    if epochs is None:
        epochs = 110 if mux else 90
    if (not isinstance(epochs, Integral) or epochs <= 0 or not np.isfinite(laplacian_weight)
            or laplacian_weight < 0):
        raise ValueError("Invalid training configuration")
    torch.manual_seed(seed)
    tr, va = fold.tr_idx, fold.va_idx
    sigma, fine, coarse = (2., 1.2, 4.5) if mux else (2.2, 1.5, 5.5)
    spatial = build_spatial_basis(fold.coord_all, n_knots_side=5).astype(np.float32)
    model = SMFVI_GF(fold.mf_all.shape[1], fold.tech_all.shape[1], fold.y_tr.shape[1],
                     spatial_dim=spatial.shape[1], diffusion=diffusion, c1_guardrail=c1_guardrail)
    coupled = model.coupled_features(fold.xy_all, fold.mf_all, sigma=sigma)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=4e-3 if mux else 3e-3)

    def inputs(rows):
        return tuple(torch.as_tensor(a[rows], dtype=torch.float32)
                     for a in (spatial, fold.mf_all, coupled, fold.tech_all))

    observed = inputs(tr)
    target = torch.as_tensor(fold.y_tr, dtype=torch.float32)
    xy = fold.xy_all[tr]
    pf = torch_sparse(build_spatial_diffusion_operator(xy, fine, k_neighbors=16)[1])
    pc = torch_sparse(build_spatial_diffusion_operator(xy, coarse, k_neighbors=32)[1])
    optional = None
    if laplacian_weight:
        optional = LaplacianConsistency(xy, fold.mf_all[tr], target, sigma=sigma)
    model.train()
    for _ in range(epochs):
        out = model(*observed, sample=True)
        # Match the historical autograd accumulation order, including creation
        # of the reconstruction node before the two spectral loss branches.
        reconstruction = F.mse_loss(out["mean"], target)
        hp, lp = multiscale_topology_loss_torch(out["mean"], target, pf, pc, energy_weight=0.04)
        loss = reconstruction + 0.16 * hp + 0.04 * lp + 0.01 * out["kl"]
        if optional is not None:
            loss = loss + laplacian_weight * optional(out["mean"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        opt.step()

    model.eval()
    model.refresh_gauge_anchor(*observed)
    with torch.no_grad():
        out = model(*inputs(va), sample=False)
    return out["mean"].numpy() * fold.y_sd + fold.y_mu, out["z_bio"].numpy()
