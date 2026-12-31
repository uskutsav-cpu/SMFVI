"""M6 composition of canonical C1, sparse transition and pointwise C2-NL modules."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import inspect

import numpy as np
from torch import nn
from torch.nn import functional as F

from ..c1 import c1_guardrailed_alignment_loss, estimate_unsupervised_c1_overlap
from ..model_smfvi_gf import SMFVI_GF, SeparableNonlinearInteractionHead, ZeroMeanGaugeHead
from ..sparse_diffusion import coupled_transition
from .common import check, sha
from .spatial_data import pc_views

PARAMETERS = dict(epochs=120, k=12, sigma_mm=.15, rank=4, latent=16, learning_rate=.002,
                  latent_l2=.1, max_grad_norm=1., schedule="cosine",
                  weight_decay=.001, kl=.005, c1_guardrail=True, technical_reference="depth quartiles")


def source_hashes():
    return {name: sha(inspect.getfile(f)) for name, f in
            (("field", Field), ("model", SMFVI_GF), ("c1", c1_guardrailed_alignment_loss),
             ("sparse", coupled_transition))}


class Field(nn.Module):
    """Retain the native biological decoder, with separate centered technical heads."""

    def __init__(self, width=48, levels=4):
        super().__init__()
        # tech_dim=0 disables the marginal paired-model correction. Technical
        # dependence is represented once, by the exact pointwise heads below.
        self.bio = SMFVI_GF(width, 0, width, latent_dim=PARAMETERS["latent"], c1_guardrail=True)
        self.offset = ZeroMeanGaugeHead(levels, width)
        self.interact = SeparableNonlinearInteractionHead(
            PARAMETERS["latent"], levels, width, rank=PARAMETERS["rank"])

    def technical(self, z, tech):
        return self.offset(tech) + self.interact(z, tech)

    @torch.no_grad()
    def anchor_error(self, z, tech):
        """Check E_t[g(z,t)] for every z, retaining the empirical depth weights."""
        self.eval()
        self.offset.running_mean.copy_(self.offset.raw_forward(tech).mean(0, keepdim=True))
        self.offset.initialized.fill_(True)
        self.interact.refresh_running_mean(tech)
        error = torch.zeros(len(z), self.offset.running_mean.shape[1], dtype=torch.float64)
        for level, weight in zip(torch.eye(tech.shape[1]), tech.double().mean(0), strict=True):
            error += weight * self.technical(z, level.expand(len(z), -1)).double()
        return float(error.abs().max())


def field_input(x):
    pcs = pc_views(x).astype(float)
    # Match total block energy, preserving the variance ordering within a view.
    pcs = np.hstack([v / max(np.sqrt(np.mean(v*v)), 1e-8) for v in np.hsplit(pcs, 2)])
    m = pcs.astype(np.float32)
    walk = coupled_transition(x.mm, m, sigma=PARAMETERS["sigma_mm"], k=PARAMETERS["k"])
    check(np.allclose(walk.sum(axis=1), 1), "non-stochastic transition")
    coords = (x.mm - x.mm.mean(0)) / max(float(np.ptp(x.mm, axis=0).max()) / 2., .1)
    bins = np.searchsorted(np.quantile(x.library, [.25, .5, .75]), x.library)
    support = estimate_unsupervised_c1_overlap(m, bins, block_size=128)
    tech = np.eye(4, dtype=np.float32)[bins]
    arrays = (coords, m, walk @ m, tech, support["weights"])
    return tuple(torch.as_tensor(v, dtype=torch.float32) for v in arrays) + (
        torch.as_tensor(support["anchor_idx"], dtype=torch.long),)


def train(inputs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1000)
    coords, m, neighbors, tech, weights, anchors = inputs
    net = Field(width=m.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=PARAMETERS["learning_rate"],
                            weight_decay=PARAMETERS["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=PARAMETERS["epochs"])
    net.train()
    for _ in range(PARAMETERS["epochs"]):
        out = net.bio(coords, m, neighbors, sample=True)
        z = out["z_bio"]
        reconstruction = out["bio_mean"] + net.technical(z, tech)
        loss = F.mse_loss(reconstruction, m) + PARAMETERS["kl"] * out["kl"]
        # Prevent a common latent drift under detached, asymmetric anchors.
        loss = loss + PARAMETERS["latent_l2"] * z.square().mean()
        if net.bio.c1_guardrail:
            loss = loss + c1_guardrailed_alignment_loss(z, tech, weights, anchors, rng)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), PARAMETERS["max_grad_norm"], error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    net.eval()
    with torch.inference_mode():
        z = net.bio(coords, m, neighbors, neutral_tech=True, sample=False)["z_bio"]
        error = net.anchor_error(z, tech)
    check(torch.isfinite(z).all().item() and float(z.std()) > 0, "invalid latent")
    check(error < 5e-6, "failed pointwise gauge check")
    diagnostics = dict(c2_max_abs=error, latent_rms=float(z.square().mean().sqrt()), c1_mean=float(weights.mean()),
                       c1_active=float((weights > 0).float().mean()), final_loss=float(loss.detach()))
    return z.numpy().copy(), net, diagnostics
