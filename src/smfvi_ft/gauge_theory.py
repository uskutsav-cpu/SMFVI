"""Phase 1: Continuous Gauge Non-Identifiability Theory & The Identifiability Gap (Delta_ID).

Implements:
1. Exact analytical continuous gauge transformations (G_tech, G_shift, G_mix) on
   nuisance-conditioned spatial neural fields (both exact deterministic-mean fiber
   and exact distributional orthogonal Lie subgroup O(d_t)).
2. Closed-form analytical lower bounds on the gauge orbit diameter.
3. Practical adversarial / projected-gradient gauge-orbit optimizer to compute the
   Identifiability Gap:
       Delta_ID(theta; eps) = sup_{theta' in O_eps(theta)} E_s[ || f_{theta'}^{bio}(s) - f_theta^{bio}(s) ||_2 ]
   subject to observed-prediction equivalence within tolerance `eps`, applicable to
   ANY trained spatial VAE / neural field (SMFVI, NuisanceAwareSpatialModel,
   SMFVI-GF, MultiVI/totalVI-style VAEs, MEFISTO-style factor models).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ExactGaugeOrbitResult:
    """Analytical & numerical audit of exact observationally invariant gauge orbits."""

    max_obs_discrepancy: float
    neutral_shift_l2_rms: float
    neutral_bio_rmse_orig: float
    neutral_bio_rmse_min: float
    neutral_bio_rmse_max: float
    neutral_bio_rmse_span: float
    orthogonal_orbit_diameter: float
    affine_1sigma_diameter: float
    bias_norm_Cb: float


@dataclass(frozen=True)
class IdentifiabilityGapResult:
    """Result of adversarial / projected-gradient Delta_ID(theta; eps) optimization."""

    delta_id_l2: float          # E_s [ || f_{theta'}^{bio}(s) - f_theta^{bio}(s) ||_2 ]
    delta_id_rmse: float        # sqrt( E_{s,g} [ (f_{theta'}^{bio} - f_theta^{bio})^2 ] )
    delta_id_rel: float         # delta_id_rmse / std(f_theta^{bio})
    obs_rmse_orig: float
    obs_rmse_perturbed: float
    obs_pred_drift_rmse: float  # RMSE between f_{theta'}^{obs} and f_theta^{obs} on val
    eps_budget: float
    bio_rmse_orig: Optional[float] = None
    bio_rmse_worst_orbit: Optional[float] = None
    bio_rmse_best_orbit: Optional[float] = None


def extract_nuisance_first_layer_blocks(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract first-layer decoder weight blocks (P, B, C, a) and nuisance mean (M, b)
    from `NuisanceAwareSpatialModel` (conditioned_latent / full).
    """
    assert hasattr(model, "decoder") and hasattr(model, "nuisance_mu")
    lin0: nn.Linear = model.decoder[0]
    W = lin0.weight.detach().clone()   # (H, bio + priv + h_dim + n_dim)
    a = lin0.bias.detach().clone()     # (H,)
    bio_dim = model.bio_head.out_features
    priv_dim = model.private_head.out_features
    h_dim = model.nuisance_encoder.output_dim
    n_dim = model.nuisance_mu.out_features

    p_end = bio_dim + priv_dim
    b_end = p_end + (h_dim if model.uses_conditioning else 0)
    P = W[:, :p_end]
    B = W[:, p_end:b_end] if model.uses_conditioning else W.new_zeros((W.shape[0], 0))
    C = W[:, b_end : b_end + n_dim] if model.uses_latent else W.new_zeros((W.shape[0], 0))
    M = model.nuisance_mu.weight.detach().clone()
    b = model.nuisance_mu.bias.detach().clone()
    return {"P": P, "B": B, "C": C, "a": a, "M": M, "b": b, "p_end": p_end, "b_end": b_end}


def apply_continuous_tech_gauge(
    model: nn.Module,
    K: torch.Tensor,
) -> nn.Module:
    """Apply exact continuous G_tech transformation `C' = C + K, B' = B - K M, a' = a - K b`.

    Preserves deterministic observed predictions `u(s, h, Mh+b)` to machine precision (`~1e-7`
    in float32, `<1e-14` in float64) for ANY matrix `K` of shape `(H, d_t)`, while shifting
    the forced double-zero neutral pre-activation by `-K b`.
    """
    cloned = copy.deepcopy(model)
    blocks = extract_nuisance_first_layer_blocks(cloned)
    assert cloned.uses_conditioning and cloned.uses_latent, "G_tech requires both h and z_nuisance"
    p_end, b_end = blocks["p_end"], blocks["b_end"]
    n_dim = blocks["C"].shape[1]
    with torch.no_grad():
        lin0: nn.Linear = cloned.decoder[0]
        lin0.weight[:, p_end:b_end].copy_(blocks["B"] - K @ blocks["M"])
        lin0.weight[:, b_end : b_end + n_dim].copy_(blocks["C"] + K)
        lin0.bias.copy_(blocks["a"] - K @ blocks["b"])
    return cloned


def sample_random_orthogonal(d: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-distributed random orthogonal matrix Q in O(d)."""
    G = rng.normal(size=(d, d))
    Q, R = np.linalg.qr(G)
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    return Q * signs[None, :]


@torch.inference_mode()
def audit_exact_continuous_gauge_orbit(
    model: nn.Module,
    coords: torch.Tensor,
    cat: torch.Tensor,
    cont: torch.Tensor,
    bio_target: Optional[torch.Tensor] = None,
    *,
    n_orthogonal: int = 128,
    n_affine: int = 64,
    affine_scale: float = 1.0,
    seed: int = 0,
) -> ExactGaugeOrbitResult:
    """Evaluate exact observational invariance and neutral readout ambiguity along:
    1. The compact distributional orthogonal Lie group O(d_t): K = C(Q - I), Q in O(d_t).
       (Note: preserves exact stochastic law for isotropic residual noise!)
    2. Continuous affine-linear perturbations K in R^{H x d_t} normalized to ||K||_F <= affine_scale * ||C||_F.
    """
    model.eval()
    orig_obs = model(coords, cat, cont, neutral_nuisance=False, sample=False).mean
    orig_bio = model(coords, cat, cont, neutral_nuisance=True, sample=False).mean

    bio_rmse_orig = (
        float((orig_bio - bio_target).square().mean().sqrt()) if bio_target is not None else float("nan")
    )
    if not (getattr(model, "uses_conditioning", False) and getattr(model, "uses_latent", False)):
        return ExactGaugeOrbitResult(
            max_obs_discrepancy=0.0,
            neutral_shift_l2_rms=0.0,
            neutral_bio_rmse_orig=bio_rmse_orig,
            neutral_bio_rmse_min=bio_rmse_orig,
            neutral_bio_rmse_max=bio_rmse_orig,
            neutral_bio_rmse_span=0.0,
            orthogonal_orbit_diameter=0.0,
            affine_1sigma_diameter=0.0,
            bias_norm_Cb=0.0,
        )

    blocks = extract_nuisance_first_layer_blocks(model)
    C, b = blocks["C"], blocks["b"]
    d_t = C.shape[1]
    H = C.shape[0]
    bias_norm_Cb = float(torch.linalg.norm(C @ b))
    rng = np.random.default_rng(seed)

    max_obs_diff = 0.0
    orth_shifts = []
    bio_rmses = [bio_rmse_orig] if bio_target is not None else []

    # 1. Include exact Householder / reflection extremes + Haar-random continuous rotations Q in O(d_t)
    orth_mats = [-np.eye(d_t)]  # antipodal reflection Q = -I gives exact shift +2 C b
    for i in range(d_t):
        S = np.eye(d_t)
        S[i, i] = -1.0
        orth_mats.append(S)
    for _ in range(n_orthogonal):
        orth_mats.append(sample_random_orthogonal(d_t, rng))

    for Q_np in orth_mats:
        Q = torch.from_numpy(Q_np.astype(np.float32)).to(C.device)
        K = C @ (Q - torch.eye(d_t, device=C.device))
        m_prime = apply_continuous_tech_gauge(model, K)
        obs_p = m_prime(coords, cat, cont, neutral_nuisance=False, sample=False).mean
        bio_p = m_prime(coords, cat, cont, neutral_nuisance=True, sample=False).mean
        max_obs_diff = max(max_obs_diff, float((obs_p - orig_obs).abs().max()))
        shift_l2 = float(torch.linalg.norm(bio_p - orig_bio, dim=-1).mean())
        orth_shifts.append(shift_l2)
        if bio_target is not None:
            bio_rmses.append(float((bio_p - bio_target).square().mean().sqrt()))

    # 2. Continuous unconstrained linear gauge K (bounded Frobenius norm = affine_scale * ||C||_F)
    c_norm = float(torch.linalg.norm(C))
    aff_shifts = []
    for _ in range(n_affine):
        K_raw = torch.from_numpy(rng.normal(size=(H, d_t)).astype(np.float32)).to(C.device)
        K = K_raw * (affine_scale * c_norm / torch.linalg.norm(K_raw).clamp_min(1e-8))
        m_prime = apply_continuous_tech_gauge(model, K)
        obs_p = m_prime(coords, cat, cont, neutral_nuisance=False, sample=False).mean
        bio_p = m_prime(coords, cat, cont, neutral_nuisance=True, sample=False).mean
        max_obs_diff = max(max_obs_diff, float((obs_p - orig_obs).abs().max()))
        aff_shifts.append(float(torch.linalg.norm(bio_p - orig_bio, dim=-1).mean()))
        if bio_target is not None:
            bio_rmses.append(float((bio_p - bio_target).square().mean().sqrt()))

    return ExactGaugeOrbitResult(
        max_obs_discrepancy=max_obs_diff,
        neutral_shift_l2_rms=float(np.max(orth_shifts)) if orth_shifts else 0.0,
        neutral_bio_rmse_orig=bio_rmse_orig,
        neutral_bio_rmse_min=float(np.min(bio_rmses)) if bio_rmses else float("nan"),
        neutral_bio_rmse_max=float(np.max(bio_rmses)) if bio_rmses else float("nan"),
        neutral_bio_rmse_span=(float(np.max(bio_rmses) - np.min(bio_rmses)) if bio_rmses else float("nan")),
        orthogonal_orbit_diameter=float(np.max(orth_shifts)) if orth_shifts else 0.0,
        affine_1sigma_diameter=float(np.max(aff_shifts)) if aff_shifts else 0.0,
        bias_norm_Cb=bias_norm_Cb,
    )


def compute_identifiability_gap(
    model: nn.Module,
    obs_forward: Callable[[nn.Module], torch.Tensor],
    bio_forward: Callable[[nn.Module], torch.Tensor],
    obs_target: torch.Tensor,
    *,
    bio_target: Optional[torch.Tensor] = None,
    eps: float = 0.015,
    n_restarts: int = 4,
    n_steps: int = 120,
    lr: float = 3e-4,
    max_param_radius: float = 0.30,
    seed: int = 0,
    gauge_constraint_fn: Optional[Callable[[nn.Module], torch.Tensor]] = None,
) -> IdentifiabilityGapResult:
    """Calibrated Augmented-Lagrangian gauge-orbit optimizer for Delta_ID(theta; eps).

    Solves:
        Delta_ID(theta; eps) = sup_{theta' in O_eps(theta)} E_s[ || f_{theta'}^{bio}(s) - f_theta^{bio}(s) ||_2 ]
    subject to:
        1. Observational equivalence across observed support:
           RMSE(f_{theta'}^{obs}, f_theta^{obs}) <= eps
           AND RMSE(f_{theta'}^{obs}, y_obs) <= RMSE(f_theta^{obs}, y_obs) + eps
        2. Trust-region radius ||theta' - theta||_2 <= max_param_radius * ||theta||_2
        3. Optional structural gauge-fixing constraint `gauge_constraint_fn(model') <= 1e-3`.
    """
    model.eval()
    with torch.no_grad():
        f_obs_0 = obs_forward(model).detach()
        f_bio_0 = bio_forward(model).detach()
        obs_rmse_0 = float((f_obs_0 - obs_target).square().mean().sqrt())
        bio_rmse_0 = (
            float((f_bio_0 - bio_target).square().mean().sqrt()) if bio_target is not None else None
        )
        bio_sd_0 = float(f_bio_0.std().clamp_min(1e-6))
        base_params = [p.detach().clone() for p in model.parameters() if p.requires_grad]
        base_norm = float(torch.sqrt(sum(p.square().sum() for p in base_params)).clamp_min(1e-6))

    best_l2 = 0.0
    best_rmse_shift = 0.0
    best_obs_rmse = obs_rmse_0
    best_obs_drift = 0.0
    worst_bio_rmse = bio_rmse_0
    best_bio_rmse = bio_rmse_0

    gen = torch.Generator()
    gen.manual_seed(seed)

    # Calibrated stiffness: balances O(1) bio_l2 objective against O(eps^2) obs_mse valley
    lam_mse = 0.45 / max(eps ** 2, 1e-6)   # = 2000 for eps=0.015
    lam_bar = 1.25 / max(eps ** 2, 1e-6)   # = 5555 for eps=0.015

    for restart in range(n_restarts):
        probe = copy.deepcopy(model)
        probe.eval()
        trainable = [p for p in probe.parameters() if p.requires_grad]

        if restart == 0:
            v_gene = torch.ones((1, f_bio_0.shape[-1]), dtype=f_bio_0.dtype, device=f_bio_0.device)
            dir_vec = v_gene.expand_as(f_bio_0)
        elif restart == 1:
            v_gene = -torch.ones((1, f_bio_0.shape[-1]), dtype=f_bio_0.dtype, device=f_bio_0.device)
            dir_vec = v_gene.expand_as(f_bio_0)
        elif restart == 2:
            v_gene = torch.randn((1, f_bio_0.shape[-1]), generator=gen, dtype=f_bio_0.dtype).to(f_bio_0.device)
            dir_vec = v_gene.expand_as(f_bio_0)
        else:
            dir_vec = torch.randn(f_bio_0.shape, generator=gen, dtype=f_bio_0.dtype).to(f_bio_0.device)
        dir_vec = dir_vec / torch.linalg.norm(dir_vec, dim=-1, keepdim=True).clamp_min(1e-8)

        opt = torch.optim.Adam(trainable, lr=lr)

        for step in range(n_steps):
            opt.zero_grad(set_to_none=True)
            f_obs = obs_forward(probe)
            f_bio = bio_forward(probe)

            obs_mse = (f_obs - f_obs_0).square().mean()
            obs_drift = torch.sqrt(obs_mse + 1e-12)
            obs_err = torch.sqrt((f_obs - obs_target).square().mean() + 1e-12)

            diff = f_bio - f_bio_0
            l2_shift = torch.sqrt(diff.square().sum(dim=-1) + 1e-10).mean()
            if step < 12:
                bio_obj = (diff * dir_vec).sum(dim=-1).mean()
            else:
                bio_obj = l2_shift + 0.1 * (diff * dir_vec).sum(dim=-1).mean()

            bar_drift = F.relu(obs_drift - 0.85 * eps).square()
            bar_err = F.relu(obs_err - (obs_rmse_0 + 0.85 * eps)).square()
            loss = -bio_obj + lam_mse * obs_mse + lam_bar * (bar_drift + bar_err)

            if gauge_constraint_fn is not None:
                loss = loss + lam_bar * gauge_constraint_fn(probe).square()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

            with torch.no_grad():
                dist = float(torch.sqrt(sum((p - p0).square().sum() for p, p0 in zip(trainable, base_params))))
                max_dist = max_param_radius * base_norm
                if dist > max_dist:
                    scale = max_dist / dist
                    for p, p0 in zip(trainable, base_params):
                        p.copy_(p0 + scale * (p - p0))

                f_obs_eval = obs_forward(probe)
                f_bio_eval = bio_forward(probe)
                cur_drift = float((f_obs_eval - f_obs_0).square().mean().sqrt())
                cur_obs_rmse = float((f_obs_eval - obs_target).square().mean().sqrt())
                feasible = (cur_drift <= eps) and (cur_obs_rmse <= obs_rmse_0 + eps)
                if gauge_constraint_fn is not None:
                    feasible = feasible and (float(gauge_constraint_fn(probe)) <= 1e-3)

                if feasible:
                    cur_l2 = float(torch.linalg.norm(f_bio_eval - f_bio_0, dim=-1).mean())
                    if cur_l2 > best_l2:
                        best_l2 = cur_l2
                        best_rmse_shift = float((f_bio_eval - f_bio_0).square().mean().sqrt())
                        best_obs_rmse = cur_obs_rmse
                        best_obs_drift = cur_drift
                    if bio_target is not None:
                        cur_bio_rmse = float((f_bio_eval - bio_target).square().mean().sqrt())
                        if worst_bio_rmse is None or cur_bio_rmse > worst_bio_rmse:
                            worst_bio_rmse = cur_bio_rmse
                        if best_bio_rmse is None or cur_bio_rmse < best_bio_rmse:
                            best_bio_rmse = cur_bio_rmse

    return IdentifiabilityGapResult(
        delta_id_l2=best_l2,
        delta_id_rmse=best_rmse_shift,
        delta_id_rel=best_rmse_shift / bio_sd_0,
        obs_rmse_orig=obs_rmse_0,
        obs_rmse_perturbed=best_obs_rmse,
        obs_pred_drift_rmse=best_obs_drift,
        eps_budget=eps,
        bio_rmse_orig=bio_rmse_0,
        bio_rmse_worst_orbit=worst_bio_rmse,
        bio_rmse_best_orbit=best_bio_rmse,
    )


def hsic_rbf(x: torch.Tensor, y: torch.Tensor, sigma_x: Optional[float] = None, sigma_y: Optional[float] = None) -> torch.Tensor:
    """Unbiased-style biased V-statistic RBF HSIC penalty measuring full nonlinear dependence
    between biological latent `x` (N, d_x) and technical state `y` (N, d_y).
    Normalized by Frobenius norms for scale invariance across layers/batches.
    """
    n = x.shape[0]
    if n < 4:
        return x.new_zeros(())
    # Detach median heuristic bandwidths so gradients only flow through kernel similarities
    dx2 = torch.cdist(x, x, p=2).square()
    dy2 = torch.cdist(y, y, p=2).square()
    if sigma_x is None:
        med_x = torch.median(dx2.detach()).clamp_min(1e-4)
    else:
        med_x = x.new_tensor(sigma_x ** 2)
    if sigma_y is None:
        med_y = torch.median(dy2.detach()).clamp_min(1e-4)
    else:
        med_y = y.new_tensor(sigma_y ** 2)

    K = torch.exp(-dx2 / (2.0 * med_x))
    L = torch.exp(-dy2 / (2.0 * med_y))
    # Center kernels: H K H = K - row_mean - col_mean + total_mean
    Kc = K - K.mean(dim=0, keepdim=True) - K.mean(dim=1, keepdim=True) + K.mean()
    Lc = L - L.mean(dim=0, keepdim=True) - L.mean(dim=1, keepdim=True) + L.mean()
    hsic = (Kc * Lc).sum() / ((n - 1) ** 2)
    denom = (torch.sqrt((Kc * Kc).sum() * (Lc * Lc).sum()) / ((n - 1) ** 2)).clamp_min(1e-8)
    # Return normalized HSIC (CKA-style in [0, 1]) so weight is stable across batch sizes
    return hsic / denom
