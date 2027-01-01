"""Model-agnostic three-tier identifiability, certification, and stability audit API.

Exposes four zero-boilerplate entry points that operate on arbitrary frozen spatial
model embeddings (`numpy.ndarray`, `torch.Tensor`, `AnnData`, or `SpatialData`):

- Tier 1 (Decoder Gauge Identifiability):
  * `project_c2nl_readout`: reference-bank centering (C2-NL) for any decoder.
  * `audit_gauge_perturbation`: black-box observational perturbation gap audit
    before and after C2-NL projection with cross-condition support diagnostics.
- Tier 2 (Measurement-Operator & Source-Feasibility Identifiability):
  * `certify_linear_resolution`: pre-training rank/mode deficit
    m_* = max(0, r - c), inverse gain, triangle-inequality error bound, and
    observed source-feasibility check.
- Tier 3 (Discrete-Graph Boundary & Downstream Stability):
  * `audit_graph_stability`: sensitivity of spatial-feature diffusion and
    domain partitions to near-zero degree cutoffs vs. self-loop regularization.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.linalg import eigsh, svds
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from smfvi_ft.c1 import estimate_unsupervised_c1_overlap
from smfvi_ft.gauge_theory import (
    canonical_nonlinear_gauge_project,
    compute_identifiability_gap,
)
from smfvi_ft.sparse_diffusion import (
    CoupledGraph,
    chebyshev_filter,
    coupled_affinity,
)
from smfvi_ft.transferability import TransferOperator, critical_overlap


# ---------------------------------------------------------------------------
# Report dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class C2NLProjectionReport:
    """Result of pointwise reference-bank centering (C2-NL) on an arbitrary decoder."""

    bio_readout: np.ndarray
    technical_residual: np.ndarray
    raw_grid: np.ndarray
    ref_weights: np.ndarray
    n_states: int
    n_conditions: int
    out_dim: int
    max_c2nl_residual: float
    idempotence_error: float
    technical_rms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_states": self.n_states,
            "n_conditions": self.n_conditions,
            "out_dim": self.out_dim,
            "ref_weights": self.ref_weights.tolist(),
            "max_c2nl_residual": self.max_c2nl_residual,
            "idempotence_error": self.idempotence_error,
            "technical_rms": self.technical_rms,
        }


@dataclass(frozen=True)
class GaugeAuditReport:
    """Tier 1 black-box perturbation gap audit on arbitrary frozen embeddings."""

    n_samples: int
    embedding_dim: int
    condition_dim: int
    target_dim: int
    eps_budget: float
    raw_gap_rmse: float
    raw_gap_l2: float
    raw_obs_drift_rmse: float
    projected_gap_rmse: float
    projected_gap_l2: float
    projected_obs_drift_rmse: float
    raw_within_budget: bool
    projected_within_budget: bool
    gap_reduction_pct: float
    projected_increased: bool
    obs_rmse_val: float
    obs_rmse_test: float
    max_c2nl_residual: float
    n_ref_conditions: int
    support_overlap_fraction: float
    support_mean_weight: float
    support_coverage_warning: Optional[str]
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResolutionCertificateReport:
    """Tier 2 measurement-operator and source-feasibility identifiability certificate."""

    dimension: int
    effective_rank: int
    retained_rank: int
    coarse_modes: int
    requested_modes: int
    missing_mode_deficit: int
    null_space_dim: int
    identifiable: bool
    relative_null_defect: float
    defect: float
    inverse_gain: float
    condition_number: float
    radius: float
    noise_budget: float
    drift_budget: float
    tolerance: float
    error_bound: float
    operator_pass: bool
    source_checked: bool
    source_feasible: Optional[bool]
    n_source_targets: int
    n_source_feasible: int
    min_source_noise_min: Optional[float]
    min_source_noise_median: Optional[float]
    min_source_noise_max: Optional[float]
    least_compatible_bound: Optional[float]
    certified: bool
    failure_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphStabilityReport:
    """Tier 3 discrete-graph boundary sensitivity and self-loop stabilization report."""

    n_spots: int
    n_states: int
    cutoff: float
    perturbation_eps: float
    reg_lambda: float
    n_zero_degree: int
    n_tiny_degree: int
    n_near_zero_degree: int
    min_positive_degree: float
    operator_norm_shift_thresholded: float
    spectral_gap_canonical: float
    spectral_gap_thresholded: float
    spectral_gap_regularized: float
    spectral_gap_change_thresholded: float
    spectral_gap_change_regularized: float
    max_canonical_band_norm: float
    max_regularized_band_norm: float
    partition_ari_canon_vs_thresholded: float
    partition_ari_canon_vs_perturbed: float
    partition_ari_reg_vs_reg_perturbed: float
    stable: bool
    warning: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Internal input coercion helpers (NumPy / PyTorch / AnnData / SpatialData)
# ---------------------------------------------------------------------------


def _unwrap_table(obj: Any, table_key: str = "table") -> Any:
    """Accept an AnnData-like object or duck-typed SpatialData container."""
    if hasattr(obj, "tables") and isinstance(obj.tables, dict):
        if table_key not in obj.tables:
            raise KeyError(f"table_key {table_key!r} not found in SpatialData tables")
        return obj.tables[table_key]
    return obj


def _is_anndata_like(obj: Any) -> bool:
    return hasattr(obj, "X") and hasattr(obj, "obs") and hasattr(obj, "obsm")


def _to_numpy_2d(x: Any, name: str, *, allow_1d: bool = False) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    elif sparse.issparse(x):
        arr = x.toarray()
    else:
        arr = np.asarray(x)
    if allow_1d and arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or not all(arr.shape) or arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a nonempty real 2D array (got shape {arr.shape}, dtype {arr.dtype})")
    arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _encode_conditions(conditions: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (dense_float_matrix [n, c], integer_group_labels [n])."""
    if isinstance(conditions, torch.Tensor):
        raw = conditions.detach().cpu().numpy()
    elif sparse.issparse(conditions):
        raw = conditions.toarray()
    else:
        raw = np.asarray(conditions)

    if len(raw) != n:
        raise ValueError(f"conditions length ({len(raw)}) must match embeddings ({n})")

    if raw.ndim == 1:
        if raw.dtype.kind in "OSUb" or (raw.dtype.kind in "iu" and np.unique(raw).size <= max(32, n // 4)):
            levels, inv = np.unique(raw, return_inverse=True)
            one_hot = np.eye(len(levels), dtype=np.float64)[inv]
            return one_hot, inv.astype(np.int64)
        vals = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError("conditions must be finite")
        # Bin continuous scalar into quartiles for support overlap diagnostic
        qs = np.unique(np.quantile(vals, [0.25, 0.5, 0.75]))
        groups = np.digitize(vals, qs, right=False).astype(np.int64)
        return vals[:, None], groups

    mat = _to_numpy_2d(raw, "conditions")
    # Infer discrete groups if rows are one-hot or few unique rows; otherwise cluster into 2-4 bins
    uniq_rows, inv = np.unique(np.round(mat, 8), axis=0, return_inverse=True)
    if 1 < len(uniq_rows) <= min(32, max(4, n // 8)):
        groups = inv.astype(np.int64)
    else:
        proj = mat[:, 0]
        qs = np.unique(np.quantile(proj, [0.25, 0.5, 0.75]))
        groups = np.digitize(proj, qs, right=False).astype(np.int64)
    return mat, groups


def _extract_embedding_array(
    source: Any,
    *,
    embedding_key: Optional[str] = None,
    table_key: str = "table",
) -> np.ndarray:
    obj = _unwrap_table(source, table_key=table_key)
    if _is_anndata_like(obj):
        if embedding_key is not None:
            return _to_numpy_2d(obj.obsm[embedding_key], f"obsm[{embedding_key!r}]")
        for default_key in ("X_smfvi_gf", "X_pca", "X_scvi", "X_umap"):
            if default_key in obj.obsm:
                return _to_numpy_2d(obj.obsm[default_key], f"obsm[{default_key!r}]")
        return _to_numpy_2d(obj.X, "adata.X")
    return _to_numpy_2d(obj, "z")


# ---------------------------------------------------------------------------
# Tier 1A: Exact C2-NL Reference-Bank Projection
# ---------------------------------------------------------------------------


def _eval_decoder_single_condition(
    decoder_fn: Callable[..., Any],
    z_np: np.ndarray,
    h_val: Any,
    prefer_torch: bool,
) -> np.ndarray:
    """Evaluate decoder_fn(z, h_batch) cleanly for NumPy or PyTorch callables."""
    n = z_np.shape[0]
    h_arr = np.asarray(h_val)
    if h_arr.ndim == 0:
        h_batch_np = np.full((n, 1), h_arr.item(), dtype=np.float64)
        h_1d_np = np.full((n,), h_arr.item())
    elif h_arr.ndim == 1:
        h_batch_np = np.broadcast_to(h_arr[None, :], (n, h_arr.shape[0])).copy()
        h_1d_np = None
    else:
        raise ValueError(f"Each reference condition must be scalar or 1D, got shape {h_arr.shape}")

    def _call(use_torch: bool, h_candidate: np.ndarray) -> np.ndarray:
        if use_torch:
            z_in = torch.from_numpy(z_np.astype(np.float32))
            if h_candidate.dtype.kind in "iu":
                h_in = torch.from_numpy(h_candidate.astype(np.int64))
            else:
                h_in = torch.from_numpy(h_candidate.astype(np.float32))
            with torch.inference_mode():
                out = decoder_fn(z_in, h_in)
        else:
            out = decoder_fn(z_np, h_candidate)
        if isinstance(out, dict):
            for key in ("mean", "obs", "prediction"):
                if key in out:
                    out = out[key]
                    break
        if isinstance(out, torch.Tensor):
            out = out.detach().cpu().numpy()
        arr = np.asarray(out, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2 or arr.shape[0] != n or not np.isfinite(arr).all():
            raise ValueError(f"decoder_fn must return a finite (N, G) array; got shape {arr.shape}")
        return arr

    attempts: list[tuple[bool, np.ndarray]] = [(prefer_torch, h_batch_np)]
    if h_1d_np is not None:
        attempts.append((prefer_torch, h_1d_np))
    attempts.append((not prefer_torch, h_batch_np))
    if h_1d_np is not None:
        attempts.append((not prefer_torch, h_1d_np))

    last_err: Exception | None = None
    for use_torch, h_cand in attempts:
        try:
            return _call(use_torch, h_cand)
        except Exception as err:  # pragma: no cover - fallback chain
            last_err = err
    raise RuntimeError(f"Failed to evaluate decoder_fn on reference condition: {last_err}") from last_err


def project_c2nl_readout(
    decoder_fn: Callable[..., Any],
    z: Any,
    ref_conditions: Sequence[Any] | np.ndarray | torch.Tensor,
    ref_weights: Optional[Sequence[float] | np.ndarray] = None,
    *,
    embedding_key: Optional[str] = None,
    table_key: str = "table",
) -> C2NLProjectionReport:
    """Compute the Tier 1 C2-NL reference-averaged biological readout for any decoder.

    Given an arbitrary observational decoder `F(z, h)` and a finite reference bank
    `H_ref = {h_1, ..., h_K}` with probability weights `w_h >= 0` (`sum_h w_h = 1`),
    computes:
        B(z)    = sum_h w_h F(z, h)
        T(z, h) = F(z, h) - B(z)
    together with the pointwise C2-NL residual `max_{z,g} |sum_h w_h T(z, h)_g|`
    and exact idempotence error `max_{z,g} |P(P(F))(z)_g - P(F)(z)_g|`.
    """
    prefer_torch = isinstance(z, torch.Tensor) or isinstance(decoder_fn, nn.Module)
    z_np = _extract_embedding_array(z, embedding_key=embedding_key, table_key=table_key)

    if isinstance(ref_conditions, torch.Tensor):
        ref_arr = ref_conditions.detach().cpu().numpy()
    else:
        ref_arr = np.asarray(ref_conditions)
    if ref_arr.ndim == 0 or len(ref_arr) == 0:
        raise ValueError("ref_conditions must be a nonempty sequence or array")
    if ref_arr.ndim > 2:
        raise ValueError(f"ref_conditions must be 1D or 2D, got shape {ref_arr.shape}")

    n_cond = len(ref_arr)
    if ref_weights is None:
        weights = np.ones(n_cond, dtype=np.float64) / float(n_cond)
    else:
        weights = np.asarray(ref_weights, dtype=np.float64)
        if weights.ndim != 1 or len(weights) != n_cond:
            raise ValueError("ref_weights must be a 1D array matching ref_conditions")
        if not np.isfinite(weights).all() or np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
            raise ValueError("ref_weights must be finite, nonnegative, and sum to > 0")
        weights = weights / float(weights.sum())

    slices = [
        _eval_decoder_single_condition(decoder_fn, z_np, ref_arr[j], prefer_torch)
        for j in range(n_cond)
    ]
    raw_grid = np.stack(slices, axis=1)  # (N, H, G)
    bio_readout, technical_residual = canonical_nonlinear_gauge_project(raw_grid, weights=weights)
    max_c2nl_residual = float(
        np.max(np.abs(np.einsum("h,zhg->zg", weights, technical_residual)))
    )
    # Re-project reconstructed F_proj(z, h) = B(z) + T(z, h) to verify idempotence.
    reprojected_bio, _ = canonical_nonlinear_gauge_project(
        bio_readout[:, None, :] + technical_residual, weights=weights
    )
    idempotence_error = float(np.max(np.abs(reprojected_bio - bio_readout)))
    technical_rms = float(np.sqrt(np.mean(technical_residual ** 2)))

    return C2NLProjectionReport(
        bio_readout=bio_readout,
        technical_residual=technical_residual,
        raw_grid=raw_grid,
        ref_weights=weights,
        n_states=int(raw_grid.shape[0]),
        n_conditions=int(raw_grid.shape[1]),
        out_dim=int(raw_grid.shape[2]),
        max_c2nl_residual=max_c2nl_residual,
        idempotence_error=idempotence_error,
        technical_rms=technical_rms,
    )


# ---------------------------------------------------------------------------
# Tier 1B: Model-Agnostic Perturbation Gap Audit
# ---------------------------------------------------------------------------


class _CounterfactualAuditHead(nn.Module):
    """Unanchored nonlinear readout head mirroring standard downstream spatial decoders."""

    def __init__(self, latent_dim: int, tech_dim: int, out_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.bio_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.tech_encoder = nn.Sequential(
            nn.Linear(max(tech_dim, 1), 32),
            nn.GELU(),
            nn.Linear(32, 16),
        )
        self.tech_latent = nn.Linear(16, 12, bias=True)
        self.tech_decoder = nn.Sequential(
            nn.Linear(latent_dim + 16 + 12, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def _tech_term(self, z: torch.Tensor, tech: torch.Tensor) -> torch.Tensor:
        h = self.tech_encoder(tech)
        zt = self.tech_latent(h)
        return self.tech_decoder(torch.cat([z, h, zt], dim=-1))

    def forward(self, z: torch.Tensor, tech: torch.Tensor, *, neutral: bool = False) -> torch.Tensor:
        bio = self.bio_net(z)
        if neutral:
            return bio + self._tech_term(z, torch.zeros_like(tech))
        return bio + self._tech_term(z, tech)


def audit_gauge_perturbation(
    embeddings: Any,
    conditions: Any,
    targets: Any = None,
    eps_budget: float = 0.015,
    *,
    val_fraction: float = 0.25,
    test_fraction: float = 0.25,
    hidden_dim: int = 64,
    epochs: int = 100,
    lr: float = 3e-3,
    n_restarts: int = 2,
    n_steps: int = 60,
    seed: int = 17,
    embedding_key: Optional[str] = None,
    target_layer: Optional[str] = None,
    table_key: str = "table",
) -> GaugeAuditReport:
    """Run the standardized Tier 1 perturbation gap audit on arbitrary frozen embeddings.

    Supports raw `numpy.ndarray` / `torch.Tensor` inputs OR an `AnnData` / `SpatialData`
    object passed as `embeddings` (in which case `conditions` may be a column name in
    `.obs` and `targets` defaults to `.X` or `.layers[target_layer]`).

    All standardization, readout training, and reference-bank selection use training
    rows only; test targets never enter perturbation optimization.
    """
    if not np.isfinite(eps_budget) or eps_budget <= 0.0:
        raise ValueError("eps_budget must be finite and positive")
    if not (0.05 <= val_fraction <= 0.45 and 0.05 <= test_fraction <= 0.45 and val_fraction + test_fraction < 0.85):
        raise ValueError("val_fraction and test_fraction must lie in [0.05, 0.45] with sum < 0.85")

    obj = _unwrap_table(embeddings, table_key=table_key)
    if _is_anndata_like(obj):
        z_np = _extract_embedding_array(obj, embedding_key=embedding_key)
        if isinstance(conditions, str):
            cond_raw = obj.obs[conditions].to_numpy()
        else:
            cond_raw = conditions
        if targets is None:
            tgt_raw = obj.X if target_layer is None else obj.layers[target_layer]
        elif isinstance(targets, str):
            tgt_raw = obj.layers[targets] if targets in obj.layers else obj.obsm[targets]
        else:
            tgt_raw = targets
        y_np = _to_numpy_2d(tgt_raw, "targets", allow_1d=True)
    else:
        if targets is None:
            raise ValueError("targets is required when embeddings is a raw array or tensor")
        z_np = _to_numpy_2d(obj, "embeddings")
        cond_raw = conditions
        y_np = _to_numpy_2d(targets, "targets", allow_1d=True)

    n, dz = z_np.shape
    if n < 24:
        raise ValueError(f"Expected at least 24 samples for train/val/test audit, got {n}")
    if y_np.shape[0] != n:
        raise ValueError(f"targets row count ({y_np.shape[0]}) must match embeddings ({n})")

    cond_np, group_labels = _encode_conditions(cond_raw, n)
    dc = cond_np.shape[1]
    dy = y_np.shape[1]

    # Support coverage diagnostic (unsupervised C1 cross-condition cosine overlap)
    uniq_groups, group_counts = np.unique(group_labels, return_counts=True)
    if len(uniq_groups) < 2:
        support_active_frac = 0.0
        support_mean_weight = 0.0
        support_warning: Optional[str] = (
            "Single condition detected: C2-NL centering is trivial and cross-condition confounding cannot be audited."
        )
    else:
        sub_n = min(n, 1024)
        rng_sup = np.random.default_rng(seed + 5)
        sup_idx = rng_sup.choice(n, sub_n, replace=False) if n > sub_n else np.arange(n)
        sup = estimate_unsupervised_c1_overlap(z_np[sup_idx], group_labels[sup_idx])
        support_active_frac = float(sup["active_fraction"])
        support_mean_weight = float(sup["mean_weight"])
        warnings_list = []
        if support_mean_weight < 0.35:
            warnings_list.append(
                f"Low cross-condition embedding overlap (mean C1 weight {support_mean_weight:.3f} < 0.35); "
                "reference-bank projection requires off-support extrapolation."
            )
        if int(group_counts.min()) < 10:
            warnings_list.append(
                f"Small condition stratum (min group size {int(group_counts.min())} < 10)."
            )
        support_warning = " ".join(warnings_list) if warnings_list else None

    # Deterministic zero-leakage train / val / test split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(4, int(round(val_fraction * n)))
    n_test = max(4, int(round(test_fraction * n)))
    n_train = n - n_val - n_test
    tr_idx = perm[:n_train]
    va_idx = perm[n_train : n_train + n_val]
    te_idx = perm[n_train + n_val :]

    z_mu = z_np[tr_idx].mean(axis=0, keepdims=True)
    z_sd = np.maximum(z_np[tr_idx].std(axis=0, keepdims=True), 1e-4)
    z_tr = ((z_np[tr_idx] - z_mu) / z_sd).astype(np.float32)
    z_va = ((z_np[va_idx] - z_mu) / z_sd).astype(np.float32)
    z_te = ((z_np[te_idx] - z_mu) / z_sd).astype(np.float32)

    t_mu = cond_np[tr_idx].mean(axis=0, keepdims=True)
    t_sd = np.maximum(cond_np[tr_idx].std(axis=0, keepdims=True), 1e-4)
    const_t = cond_np[tr_idx].std(axis=0) < 1e-8
    t_tr = ((cond_np[tr_idx] - t_mu) / t_sd).astype(np.float32)
    t_va = ((cond_np[va_idx] - t_mu) / t_sd).astype(np.float32)
    t_te = ((cond_np[te_idx] - t_mu) / t_sd).astype(np.float32)
    t_tr[:, const_t] = 0.0
    t_va[:, const_t] = 0.0
    t_te[:, const_t] = 0.0

    y_tr = y_np[tr_idx].astype(np.float32)
    y_va = y_np[va_idx].astype(np.float32)
    y_te = y_np[te_idx].astype(np.float32)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        z_tr_t, t_tr_t, y_tr_t = map(torch.from_numpy, (z_tr, t_tr, y_tr))
        z_va_t, t_va_t, y_va_t = map(torch.from_numpy, (z_va, t_va, y_va))
        z_te_t, t_te_t, y_te_t = map(torch.from_numpy, (z_te, t_te, y_te))

        n_ref = min(16, len(t_tr_t))
        ref_idx = np.sort(np.random.default_rng(seed + 101).choice(len(t_tr_t), n_ref, replace=False))
        ref_bank = t_tr_t[ref_idx].clone()

        head = _CounterfactualAuditHead(dz, dc, dy, hidden_dim=hidden_dim)
        opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
        best_val = float("inf")
        best_state = copy.deepcopy(head.state_dict())

        for ep in range(epochs):
            head.train()
            loss = F.mse_loss(head(z_tr_t, t_tr_t, neutral=False), y_tr_t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 3.0)
            opt.step()
            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                head.eval()
                with torch.no_grad():
                    v_rmse = float((head(z_va_t, t_va_t, neutral=False) - y_va_t).square().mean().sqrt())
                    if v_rmse < best_val:
                        best_val = v_rmse
                        best_state = copy.deepcopy(head.state_dict())

        head.load_state_dict(best_state)
        head.eval()

        te_sub_n = min(128, len(z_te_t))
        te_sel = np.sort(np.random.default_rng(seed + 700).choice(len(z_te_t), te_sub_n, replace=False))
        z_te_sub = z_te_t[te_sel]
        t_te_sub = t_te_t[te_sel]

        with torch.no_grad():
            obs_va_0 = head(z_va_t, t_va_t, neutral=False).detach()
            obs_te_0 = head(z_te_t, t_te_t, neutral=False).detach()
            obs_te_sub_0 = head(z_te_sub, t_te_sub, neutral=False).detach()
            obs_rmse_val = float((obs_va_0 - y_va_t).square().mean().sqrt())
            obs_rmse_test = float((obs_te_0 - y_te_t).square().mean().sqrt())
            obs_joint_0 = torch.cat([obs_va_0, obs_te_sub_0], dim=0)

        def obs_fwd_raw(m: nn.Module) -> torch.Tensor:
            return torch.cat([m(z_va_t, t_va_t, neutral=False), m(z_te_sub, t_te_sub, neutral=False)], dim=0)

        def bio_fwd_raw(m: nn.Module) -> torch.Tensor:
            return m(z_te_sub, t_te_sub, neutral=True)

        gap_raw = compute_identifiability_gap(
            head,
            obs_fwd_raw,
            bio_fwd_raw,
            obs_joint_0,
            eps=eps_budget,
            n_restarts=n_restarts,
            n_steps=n_steps,
            lr=4e-4,
            seed=seed,
        )

        # C2-NL projected perturbation audit on reference bank grid
        n_te_r = min(64, len(z_te_sub))
        z_te_r = z_te_sub[:n_te_r]
        z_grid = z_te_r[:, None, :].expand(n_te_r, n_ref, -1).reshape(n_te_r * n_ref, -1)
        h_grid = ref_bank[None, :, :].expand(n_te_r, n_ref, -1).reshape(n_te_r * n_ref, -1)
        with torch.no_grad():
            obs_grid_0 = head(z_grid, h_grid, neutral=False).detach()
        proj_report = project_c2nl_readout(
            lambda zb, hb: head(zb, hb, neutral=False),
            z_te_r,
            ref_bank,
        )

        def obs_fwd_proj(m: nn.Module) -> torch.Tensor:
            return m(z_grid, h_grid, neutral=False)

        def bio_fwd_proj(m: nn.Module) -> torch.Tensor:
            return m(z_grid, h_grid, neutral=False).reshape(n_te_r, n_ref, -1).mean(dim=1)

        gap_proj = compute_identifiability_gap(
            head,
            obs_fwd_proj,
            bio_fwd_proj,
            obs_grid_0,
            eps=eps_budget,
            n_restarts=max(1, n_restarts),
            n_steps=max(40, n_steps),
            lr=4e-4,
            seed=seed + 31,
        )

    red_pct = (
        100.0 * (gap_raw.delta_id_rmse - gap_proj.delta_id_rmse) / max(gap_raw.delta_id_rmse, 1e-12)
        if gap_raw.delta_id_rmse > 1e-12
        else 0.0
    )

    return GaugeAuditReport(
        n_samples=int(n),
        embedding_dim=int(dz),
        condition_dim=int(dc),
        target_dim=int(dy),
        eps_budget=float(eps_budget),
        raw_gap_rmse=float(gap_raw.delta_id_rmse),
        raw_gap_l2=float(gap_raw.delta_id_l2),
        raw_obs_drift_rmse=float(gap_raw.obs_pred_drift_rmse),
        projected_gap_rmse=float(gap_proj.delta_id_rmse),
        projected_gap_l2=float(gap_proj.delta_id_l2),
        projected_obs_drift_rmse=float(gap_proj.obs_pred_drift_rmse),
        raw_within_budget=bool(gap_raw.delta_id_rmse <= eps_budget + 1e-9),
        projected_within_budget=bool(gap_proj.delta_id_rmse <= eps_budget + 1e-9),
        gap_reduction_pct=float(red_pct),
        projected_increased=bool(gap_proj.delta_id_rmse > gap_raw.delta_id_rmse + 1e-12),
        obs_rmse_val=obs_rmse_val,
        obs_rmse_test=obs_rmse_test,
        max_c2nl_residual=float(proj_report.max_c2nl_residual),
        n_ref_conditions=int(n_ref),
        support_overlap_fraction=support_active_frac,
        support_mean_weight=support_mean_weight,
        support_coverage_warning=support_warning,
        interpretation=(
            "Tier 1 finite adversarial lower bound on readout perturbation sensitivity. "
            "Passing C2-NL guarantees reference-dependent decoder stability, not causal biological recovery."
        ),
    )


# ---------------------------------------------------------------------------
# Tier 2: Linear Measurement-Operator & Source-Feasibility Certificate
# ---------------------------------------------------------------------------


def certify_linear_resolution(
    A_operator: Any,
    T_target: Any,
    y_source: Any = None,
    *,
    radius: float = 1.0,
    noise_budget: float = 0.05,
    drift_budget: float = 0.0,
    tol: float = 0.25,
    rcond: float = 0.0,
    coarse_modes: Optional[int] = None,
    requested_modes: Optional[int] = None,
) -> ResolutionCertificateReport:
    """Run the Tier 2 identifiability and source-feasibility check.

    Checks:
      1. Measurement-operator rank, missing-mode deficit m_* = max(0, r - c),
         conditioning / inverse gain ||L||_2, and triangle-inequality error bound
         ||L A - T||_2 * radius + ||L||_2 * noise_budget + drift_budget <= tol.
      2. When `y_source` is supplied, solves the radius-constrained minimum
         source-residual problem min_{||x|| <= radius} ||A x - y_source||_2
         for every target column and checks feasibility against `noise_budget`.
    """
    A_np = _to_numpy_2d(A_operator, "A_operator")
    T_np = _to_numpy_2d(T_target, "T_target")
    op = TransferOperator.from_design(A_np, rcond=rcond)
    cert = op.certificate(
        T_np,
        noise=noise_budget,
        radius=radius,
        drift=drift_budget,
        tolerance=tol,
    )

    s_t = np.linalg.svd(T_np, compute_uv=False)
    t_rtol = float(max(T_np.shape) * np.finfo(np.float64).eps)
    inferred_req = int(np.sum(s_t > s_t[0] * t_rtol)) if s_t.size and s_t[0] > 0 else 0
    c_modes = int(op.rank) if coarse_modes is None else int(coarse_modes)
    r_modes = inferred_req if requested_modes is None else int(requested_modes)
    deficit = critical_overlap(c_modes, r_modes)

    if op.retained > 0 and op.singular[op.retained - 1] > 0:
        cond_num = float(op.singular[0] / op.singular[op.retained - 1])
    else:
        cond_num = float("inf")

    operator_pass = bool(cert.certified)
    source_checked = y_source is not None
    source_feasible: Optional[bool] = None
    n_targets = 0
    n_feasible = 0
    min_n: Optional[float] = None
    med_n: Optional[float] = None
    max_n: Optional[float] = None
    least_bound: Optional[float] = None

    if y_source is not None:
        y_arr = y_source.detach().cpu().numpy() if isinstance(y_source, torch.Tensor) else np.asarray(y_source, dtype=np.float64)
        residuals = op.minimum_source_noise(y_arr, radius=radius)
        res_vec = np.atleast_1d(np.asarray(residuals, dtype=np.float64))
        n_targets = int(len(res_vec))
        n_feasible = int(np.sum(res_vec <= noise_budget + 1e-10))
        source_feasible = bool(n_feasible == n_targets)
        min_n = float(np.min(res_vec))
        med_n = float(np.median(res_vec))
        max_n = float(np.max(res_vec))
        least_bound = float(cert.defect * radius + cert.noise_gain * max_n + drift_budget)

    if not operator_pass:
        certified = False
        failure_reason = "operator_fail"
    elif source_checked and not source_feasible:
        certified = False
        failure_reason = "source_infeasible"
    else:
        certified = True
        failure_reason = "certified"

    return ResolutionCertificateReport(
        dimension=int(cert.dimension),
        effective_rank=int(cert.rank),
        retained_rank=int(cert.retained_rank),
        coarse_modes=c_modes,
        requested_modes=r_modes,
        missing_mode_deficit=int(deficit),
        null_space_dim=int(cert.dimension - cert.rank),
        identifiable=bool(cert.identifiable),
        relative_null_defect=float(cert.relative_null_defect),
        defect=float(cert.defect),
        inverse_gain=float(cert.noise_gain),
        condition_number=cond_num,
        radius=float(radius),
        noise_budget=float(noise_budget),
        drift_budget=float(drift_budget),
        tolerance=float(tol),
        error_bound=float(cert.error_bound),
        operator_pass=operator_pass,
        source_checked=source_checked,
        source_feasible=source_feasible,
        n_source_targets=n_targets,
        n_source_feasible=n_feasible,
        min_source_noise_min=min_n,
        min_source_noise_median=med_n,
        min_source_noise_max=max_n,
        least_compatible_bound=least_bound,
        certified=certified,
        failure_reason=failure_reason,
    )


# ---------------------------------------------------------------------------
# Tier 3: Discrete-Graph Boundary Sensitivity & Self-Loop Regularization Audit
# ---------------------------------------------------------------------------


def _normalize_affinity_sym(
    W: sparse.csr_matrix,
    *,
    cutoff: float = 0.0,
    reg_lambda: float = 0.0,
) -> CoupledGraph:
    """Build normalized symmetric operator S and degree vector under cutoff or self-loop lambda."""
    n = W.shape[0]
    w = W.tocsr(copy=True).astype(np.float64)
    if reg_lambda > 0.0:
        w = (w + sparse.diags(np.full(n, float(reg_lambda)), format="csr")).tocsr()
    degree = np.asarray(w.sum(axis=1)).ravel()
    isolated = degree <= cutoff if reg_lambda == 0.0 else (degree == 0.0)
    degree[isolated] = 0.0
    inv_sqrt = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=~isolated)
    w.data *= np.repeat(inv_sqrt, np.diff(w.indptr))
    w.data *= inv_sqrt[w.indices]
    w.eliminate_zeros()
    if isolated.any():
        w = (w + sparse.diags(isolated.astype(np.float64), format="csr")).tocsr()
    w.sort_indices()
    return CoupledGraph(w, degree)


def _chebyshev_bandpass_core(
    graph: CoupledGraph,
    signal: np.ndarray,
    *,
    low: float = 0.18,
    high: float = 0.70,
    degree: int = 32,
) -> np.ndarray:
    """Jackson-damped Chebyshev bandpass filter matching M6 spatial state extraction."""
    k = np.arange(degree + 1, dtype=np.float64)
    upper, lower = np.arccos(1.0 - high), np.arccos(1.0 - low)
    c = np.empty_like(k)
    c[0] = (upper - lower) / np.pi
    j = k[1:]
    c[1:] = 2.0 * (np.sin(upper * j) - np.sin(lower * j)) / (np.pi * j)
    angle = np.pi / (degree + 2)
    damp = ((degree + 2 - k) * np.cos(k * angle) + np.sin(k * angle) / np.tan(angle)) / (degree + 2)
    c *= damp
    c[0] -= c.sum()
    root = np.sqrt(np.where(graph.degree > 0, graph.degree, 1.0))[:, None]
    return chebyshev_filter(graph.normalized, root * signal, c) / root


def _energy_norm(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    return xc / max(float(np.sqrt(np.mean(np.sum(xc * xc, axis=1)))), 1e-12)


def _spectral_gap(S: sparse.csr_matrix) -> float:
    """Compute smallest nonzero eigenvalue of L = I - S (algebraic connectivity / spectral gap)."""
    n = S.shape[0]
    L = (sparse.eye(n, format="csr") - S).tocsr()
    if n <= 128:
        evals = np.linalg.eigvalsh(L.toarray())
    else:
        k_eig = min(8, n - 2)
        evals = eigsh(L, k=k_eig, which="SM", return_eigenvectors=False, tol=1e-6)
        evals = np.sort(evals)
    pos = evals[evals > 1e-7]
    return float(pos[0]) if len(pos) else 0.0


def _operator_norm(M: sparse.csr_matrix) -> float:
    if M.nnz == 0:
        return 0.0
    n = M.shape[0]
    if n <= 128:
        return float(np.linalg.svd(M.toarray(), compute_uv=False)[0])
    return float(svds(M, k=1, return_singular_vectors=False)[0])


def _partition_from_graph(graph: CoupledGraph, features: np.ndarray, n_states: int, seed: int) -> tuple[np.ndarray, float]:
    smooth = graph.heat(features, 2.0, order=20)
    band = _chebyshev_bandpass_core(graph, features)
    max_band_norm = float(np.max(np.linalg.norm(band, axis=1)))
    joint = np.hstack([_energy_norm(smooth), 0.4 * _energy_norm(band)])
    labels = KMeans(n_clusters=n_states, n_init=10, random_state=seed).fit_predict(joint)
    return labels, max_band_norm


def audit_graph_stability(
    coords: Any,
    features: Any,
    edge_builder: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
    *,
    perturbation_eps: float = 1e-6,
    n_states: int = 6,
    sigma: float = 0.15,
    k: int = 12,
    cutoff: float = 1e-12,
    reg_lambda: float = 1e-2,
    seed: int = 6004,
) -> GraphStabilityReport:
    """Run the Tier 3 discrete-graph boundary sensitivity check.

    Compares:
      1. Canonical unthresholded normalized Laplacian (keeps all positive degrees > 0),
      2. Degree-thresholded normalized Laplacian (drops positive degrees <= cutoff),
      3. Self-loop regularized normalized Laplacian L_reg(lambda) = I - (D + lambda I)^(-1/2) (W + lambda I) (D + lambda I)^(-1/2),
    and evaluates spectral gap shifts, isolated/tiny-degree counts, similarity-transform
    bandpass norm blowup, and n_states partition ARI under both the cutoff rule and
    edge-weight perturbation `perturbation_eps`.
    """
    xy = _to_numpy_2d(coords, "coords")
    feat = _to_numpy_2d(features, "features")
    if xy.shape[0] != feat.shape[0]:
        raise ValueError("coords and features must have the same number of spots")
    n = xy.shape[0]
    if n < max(n_states + 2, 10):
        raise ValueError(f"Expected at least {max(n_states + 2, 10)} spots, got {n}")
    if reg_lambda <= 0.0 or perturbation_eps < 0.0 or cutoff < 0.0:
        raise ValueError("Expected reg_lambda > 0, perturbation_eps >= 0, cutoff >= 0")

    if edge_builder is None:
        W_dir = coupled_affinity(xy, feat, sigma=sigma, k=min(k, n - 1))
        W_sym = (0.5 * (W_dir + W_dir.T)).tocsr()
    else:
        W_raw = edge_builder(xy, feat)
        W_csr = W_raw.tocsr() if sparse.issparse(W_raw) else sparse.csr_matrix(np.asarray(W_raw, dtype=np.float64))
        if W_csr.shape != (n, n):
            raise ValueError(f"edge_builder must return an ({n}, {n}) matrix")
        W_sym = (0.5 * (W_csr + W_csr.T)).tocsr()

    raw_deg = np.asarray(W_sym.sum(axis=1)).ravel()
    n_zero = int(np.sum(raw_deg == 0.0))
    n_tiny = int(np.sum((raw_deg > 0.0) & (raw_deg <= cutoff)))
    n_near_zero = int(np.sum((raw_deg > 0.0) & (raw_deg <= max(cutoff, perturbation_eps))))
    pos_deg = raw_deg[raw_deg > 0.0]
    min_pos_deg = float(np.min(pos_deg)) if len(pos_deg) else 0.0

    g_canon = _normalize_affinity_sym(W_sym, cutoff=0.0, reg_lambda=0.0)
    g_thresh = _normalize_affinity_sym(W_sym, cutoff=cutoff, reg_lambda=0.0)
    g_reg = _normalize_affinity_sym(W_sym, cutoff=0.0, reg_lambda=reg_lambda)

    # Perturb W_sym by removing edges below perturbation_eps (boundary weight truncation)
    W_pert = W_sym.copy()
    if perturbation_eps > 0.0:
        W_pert.data[W_pert.data <= perturbation_eps] = 0.0
        W_pert.eliminate_zeros()
    g_canon_pert = _normalize_affinity_sym(W_pert, cutoff=0.0, reg_lambda=0.0)
    g_reg_pert = _normalize_affinity_sym(W_pert, cutoff=0.0, reg_lambda=reg_lambda)

    op_shift_thresh = _operator_norm((g_canon.normalized - g_thresh.normalized).tocsr())
    gap_canon = _spectral_gap(g_canon.normalized)
    gap_thresh = _spectral_gap(g_thresh.normalized)
    gap_reg = _spectral_gap(g_reg.normalized)

    lab_canon, max_band_canon = _partition_from_graph(g_canon, feat, n_states, seed)
    lab_thresh, _ = _partition_from_graph(g_thresh, feat, n_states, seed)
    lab_canon_pert, _ = _partition_from_graph(g_canon_pert, feat, n_states, seed)
    lab_reg, max_band_reg = _partition_from_graph(g_reg, feat, n_states, seed)
    lab_reg_pert, _ = _partition_from_graph(g_reg_pert, feat, n_states, seed)

    ari_thresh = float(adjusted_rand_score(lab_canon, lab_thresh))
    ari_pert = float(adjusted_rand_score(lab_canon, lab_canon_pert))
    ari_reg_pert = float(adjusted_rand_score(lab_reg, lab_reg_pert))

    stable = bool(n_tiny == 0 and ari_thresh >= 0.90 and ari_pert >= 0.90)
    warning: Optional[str] = None
    if not stable:
        warning = (
            f"Discrete-graph boundary instability detected: {n_tiny} tiny-degree spots "
            f"(<= {cutoff:.1e}), ARI(canon vs thresholded)={ari_thresh:.3f}, "
            f"ARI(canon vs eps-perturbed)={ari_pert:.3f}; self-loop regularization "
            f"(lambda={reg_lambda:g}) yields perturbed ARI={ari_reg_pert:.3f}."
        )

    return GraphStabilityReport(
        n_spots=int(n),
        n_states=int(n_states),
        cutoff=float(cutoff),
        perturbation_eps=float(perturbation_eps),
        reg_lambda=float(reg_lambda),
        n_zero_degree=n_zero,
        n_tiny_degree=n_tiny,
        n_near_zero_degree=n_near_zero,
        min_positive_degree=min_pos_deg,
        operator_norm_shift_thresholded=op_shift_thresh,
        spectral_gap_canonical=gap_canon,
        spectral_gap_thresholded=gap_thresh,
        spectral_gap_regularized=gap_reg,
        spectral_gap_change_thresholded=float(gap_thresh - gap_canon),
        spectral_gap_change_regularized=float(gap_reg - gap_canon),
        max_canonical_band_norm=max_band_canon,
        max_regularized_band_norm=max_band_reg,
        partition_ari_canon_vs_thresholded=ari_thresh,
        partition_ari_canon_vs_perturbed=ari_pert,
        partition_ari_reg_vs_reg_perturbed=ari_reg_pert,
        stable=stable,
        warning=warning,
    )
