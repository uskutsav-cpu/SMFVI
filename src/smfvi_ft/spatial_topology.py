"""Phase 2: Scale-Resolved Spatial-Feature Topology Diagnostic T(sigma, delta).

Replaces tautological unordered point-cloud H0 persistence (which ignores spatial
coordinates by construction) with a spatially coupled multiscale topological &
spectral diagnostic parameterized by:
  - Spatial diffusion / resolution scale `sigma` (e.g., fine cellular niche ~20-50 um
    to coarse tissue architecture ~150-500 um)
  - Feature coarse-graining scale `delta`

Provides:
1. Spatial diffusion operator `P_sigma` and normalized graph Laplacian spectral bands
   (Macro / Meso / Micro spatial frequencies).
2. Scale-resolved coarse vs. fine biological fidelity:
   - Coarse-scale fidelity (P_sigma X) and Fine-scale niche fidelity ((I - P_sigma) X)
   - Dirichlet / high-frequency spectral energy retention rho_fine(sigma)
3. Coupled Spatial-Feature Persistent Homology (H0 and H1 via Ripser + Wasserstein /
   Bottleneck distances via Persim) on the graph-coupled & joint metric:
     d_{sigma, delta}((s_i, x_i), (s_j, x_j)) = sqrt(||s_i - s_j||^2 / sigma^2 + ||x_i - x_j||^2 / delta^2)
   and spatial-geodesic feature-weighted shortest-path metric (directly sensitive to
   within-region spot permutation and micro-niche boundary collapse).
4. Effective Betti curves beta_0(eps; sigma, delta), beta_1(eps; sigma, delta) and
   coupled diffusion spectral dimension D_s(tau; sigma, delta) = -2 d log P(tau) / d log tau.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from ripser import ripser
from persim import wasserstein, bottleneck

from .sparse_diffusion import build_coupled_graph, chebyshev_trace, lazy_power_coefficients


def build_spatial_diffusion_operator(
    coords: np.ndarray,
    sigma: float,
    *,
    k_neighbors: int = 24,
    include_self: bool = True,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Construct sparse Gaussian spatial affinity W_sigma and row-stochastic diffusion P_sigma.

    Args:
        coords: (N, 2) spatial coordinates (in physical um or standardized grid units).
        sigma: Spatial bandwidth scale > 0.
        k_neighbors: Local neighborhood cap for O(N k) sparsity.
    Returns:
        (W_sym, P_row_stochastic)
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = len(coords)
    k = min(max(k_neighbors, 2), n)
    tree = cKDTree(coords)
    dists, idx = tree.query(coords, k=k)
    if dists.ndim == 1:
        dists = dists[:, None]
        idx = idx[:, None]
    rows = np.repeat(np.arange(n), k)
    cols = idx.ravel()
    w = np.exp(-0.5 * (dists.ravel() / max(float(sigma), 1e-8)) ** 2)
    if not include_self:
        keep = rows != cols
        rows, cols, w = rows[keep], cols[keep], w[keep]
    W = sparse.csr_matrix((w, (rows, cols)), shape=(n, n))
    # Symmetrize affinity
    W = 0.5 * (W + W.T)
    deg = np.asarray(W.sum(axis=1)).ravel()
    inv_deg = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 1e-12)
    P = sparse.diags(inv_deg) @ W
    return W.tocsr(), P.tocsr()


def _safe_matrix_corr(A: np.ndarray, B: np.ndarray) -> float:
    """Mean feature-wise Pearson correlation across columns with non-degenerate variance."""
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    Ac = A - A.mean(axis=0, keepdims=True)
    Bc = B - B.mean(axis=0, keepdims=True)
    num = (Ac * Bc).sum(axis=0)
    den = np.sqrt((Ac ** 2).sum(axis=0) * (Bc ** 2).sum(axis=0))
    valid = den > 1e-10
    if not valid.any():
        return float("nan")
    return float(np.mean(num[valid] / den[valid]))


def _pooled_corr(A: np.ndarray, B: np.ndarray) -> float:
    a = np.asarray(A, dtype=np.float64).ravel()
    b = np.asarray(B, dtype=np.float64).ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else float("nan")


def scale_resolved_spectral_fidelity(
    coords: np.ndarray,
    X_true: np.ndarray,
    X_pred: np.ndarray,
    sigmas: Sequence[float],
    *,
    k_neighbors: int = 24,
) -> list[dict[str, float]]:
    """Evaluate coarse-scale (P_sigma X) and fine-scale ((I - P_sigma) X) energy retention,
    correlation, and RMSE across spatial diffusion scales `sigmas`.
    """
    X_true = np.asarray(X_true, dtype=np.float64)
    X_pred = np.asarray(X_pred, dtype=np.float64)
    out = []
    for sigma in sigmas:
        _, P = build_spatial_diffusion_operator(coords, sigma, k_neighbors=k_neighbors)
        t_coarse = P @ X_true
        p_coarse = P @ X_pred
        t_fine = X_true - t_coarse
        p_fine = X_pred - p_coarse

        e_true_coarse = float(np.mean(np.square(t_coarse - t_coarse.mean(axis=0, keepdims=True))))
        e_pred_coarse = float(np.mean(np.square(p_coarse - p_coarse.mean(axis=0, keepdims=True))))
        e_true_fine = float(np.mean(np.square(t_fine)))
        e_pred_fine = float(np.mean(np.square(p_fine)))

        out.append({
            "sigma": float(sigma),
            "coarse_rmse": float(np.sqrt(np.mean(np.square(p_coarse - t_coarse)))),
            "fine_rmse": float(np.sqrt(np.mean(np.square(p_fine - t_fine)))),
            "coarse_gene_r": _safe_matrix_corr(t_coarse, p_coarse),
            "fine_gene_r": _safe_matrix_corr(t_fine, p_fine),
            "coarse_pooled_r": _pooled_corr(t_coarse, p_coarse),
            "fine_pooled_r": _pooled_corr(t_fine, p_fine),
            "coarse_energy_ratio": e_pred_coarse / max(e_true_coarse, 1e-12),
            "fine_energy_ratio": e_pred_fine / max(e_true_fine, 1e-12),
            "true_fine_energy": e_true_fine,
            "pred_fine_energy": e_pred_fine,
        })
    return out


def compute_coupled_distance_matrix(
    coords: np.ndarray,
    features: np.ndarray,
    *,
    sigma: float,
    delta: float,
    mode: str = "joint_euclidean",
    k_spatial: int = 8,
    diffuse_features_at_sigma: bool = True,
) -> np.ndarray:
    """Compute a spatially coupled distance matrix D(sigma, delta) on N spots.

    Modes:
      - `joint_euclidean`:
          d_{sigma,delta}(i,j) = sqrt( ||s_i - s_j||^2 / sigma^2 + ||x_i^{(sigma)} - x_j^{(sigma)}||^2 / delta^2 )
        where x^{(sigma)} = P_sigma x if `diffuse_features_at_sigma` else raw x.
      - `highpass_coupled`:
          Uses fine-scale residual (I - P_sigma) x coupled with spatial coordinates s / sigma,
          directly probing cellular micro-niche topology at scale < sigma!
      - `spatial_geodesic`:
          Shortest-path distance on the k-NN spatial graph where each spatial edge (i, j)
          is weighted by sqrt(||s_i - s_j||^2 / sigma^2 + ||x_i - x_j||^2 / delta^2).
          Maximally sensitive to spatial boundary disruption and spot permutations!
      - `naive_pointcloud` (CONTROL ONLY — explicitly marked as tautological sanity control):
          d(i,j) = ||x_i - x_j|| / delta (ignores spatial coordinates!).
    """
    coords = np.asarray(coords, dtype=np.float64)
    X = np.asarray(features, dtype=np.float64)
    n = len(coords)

    if mode == "naive_pointcloud":
        D_feat = squareform(pdist(X, metric="euclidean"))
        return D_feat / max(float(delta), 1e-8)

    if mode == "joint_euclidean":
        if diffuse_features_at_sigma and sigma > 0:
            _, P = build_spatial_diffusion_operator(coords, sigma, k_neighbors=min(24, n))
            X_use = P @ X
        else:
            X_use = X
        D_s2 = squareform(pdist(coords, metric="sqeuclidean")) / (max(float(sigma), 1e-8) ** 2)
        D_x2 = squareform(pdist(X_use, metric="sqeuclidean")) / (max(float(delta), 1e-8) ** 2)
        return np.sqrt(np.maximum(D_s2 + D_x2, 0.0))

    if mode == "highpass_coupled":
        _, P = build_spatial_diffusion_operator(coords, sigma, k_neighbors=min(24, n))
        X_hp = X - (P @ X)
        D_s2 = squareform(pdist(coords, metric="sqeuclidean")) / (max(float(sigma), 1e-8) ** 2)
        D_x2 = squareform(pdist(X_hp, metric="sqeuclidean")) / (max(float(delta), 1e-8) ** 2)
        return np.sqrt(np.maximum(D_s2 + D_x2, 0.0))

    if mode == "spatial_geodesic":
        k = min(max(k_spatial + 1, 3), n)
        tree = cKDTree(coords)
        dists, idx = tree.query(coords, k=k)
        rows = np.repeat(np.arange(n), k)
        cols = idx.ravel()
        keep = rows != cols
        rows, cols = rows[keep], cols[keep]
        ds2 = np.sum((coords[rows] - coords[cols]) ** 2, axis=1) / (max(float(sigma), 1e-8) ** 2)
        dx2 = np.sum((X[rows] - X[cols]) ** 2, axis=1) / (max(float(delta), 1e-8) ** 2)
        edge_w = np.sqrt(np.maximum(ds2 + dx2, 1e-12))
        G = sparse.csr_matrix((edge_w, (rows, cols)), shape=(n, n))
        G = G.minimum(G.T) + (G - G.minimum(G.T)) + (G.T - G.minimum(G.T))
        # Symmetrize by taking min positive weight or average
        G = 0.5 * (G + G.T)
        D_geo = shortest_path(G, directed=False)
        # Replace any inf (disconnected islands) with finite cap = 2 * max finite
        finite_mask = np.isfinite(D_geo)
        cap = 2.0 * float(D_geo[finite_mask].max()) if finite_mask.any() else 10.0
        D_geo[~finite_mask] = cap
        return D_geo

    raise ValueError(f"Unknown coupled distance mode: {mode}")


def _clean_diagram(dgm: np.ndarray) -> np.ndarray:
    """Remove infinite death bar (the single connected component at infinity in H0)."""
    if dgm is None or len(dgm) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    finite = np.isfinite(dgm[:, 0]) & np.isfinite(dgm[:, 1])
    return np.asarray(dgm[finite], dtype=np.float64)


def effective_betti_curve(dgm: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Compute Betti number beta_k(eps) = #{(b, d) in dgm : b <= eps < d} on filtration grid."""
    if len(dgm) == 0:
        return np.zeros_like(grid, dtype=np.float64)
    births = dgm[:, 0][:, None]
    deaths = dgm[:, 1][:, None]
    return np.sum((births <= grid[None, :]) & (grid[None, :] < deaths), axis=0).astype(np.float64)


def coupled_spectral_dimension(
    coords: np.ndarray,
    features: np.ndarray,
    *,
    sigma: float,
    delta: float,
    tau_values: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16, 24),
    k_neighbors: int = 16,
    lazy_rho: float = 0.8,
    backend: str = "auto",
    order: int = 64,
    probes: int | None = 32,
    seed: int = 0,
    block_size: int = 8,
) -> dict[str, np.ndarray]:
    """Coupled spectral dimension from the positive part of the lazy walk.

    P(t) = tr(clip((1-rho) I + rho S, 0, 1)^t) / N, with spectral clipping.
    D_s = -2 d log P / d log t. Keep the historical small-graph scores exact.
    Above 512 spots the only path is a sparse Chebyshev trace estimate. Its
    probe SE describes sampling noise in P, excluding truncation and the
    nonlinear log derivative. No persistent homology is computed here.
    """
    taus = np.asarray(tau_values, dtype=np.float64)
    if (taus.ndim != 1 or len(taus) < 2 or not np.isfinite(taus).all() or taus[0] <= 0
            or np.any(np.diff(taus) <= 0) or not 0 <= lazy_rho <= 1):
        raise ValueError("Use increasing positive times and lazy_rho in [0,1]")
    n = len(coords)
    if backend == "auto":
        backend = "dense" if n <= 512 else "chebyshev"
    if backend not in {"dense", "chebyshev"}:
        raise ValueError("Unknown spectral backend")
    if n > 512 and (backend == "dense" or probes is None):
        raise ValueError("Dense and complete-basis checks are limited to 512 spots")
    graph = build_coupled_graph(coords, np.asarray(features, dtype=np.float64),
                                sigma=sigma, delta=delta, k=k_neighbors, absorb_isolates=False)
    if backend == "dense":
        mat = lazy_rho * graph.normalized.toarray()
        mat[np.diag_indices(n)] += 1 - lazy_rho
        eigvals = np.clip(np.linalg.eigvalsh(mat), 0., 1.)
        returns = np.array([np.mean(eigvals ** t) for t in taus])
        stderr = np.zeros_like(returns)
    else:
        coeff = lazy_power_coefficients(taus, lazy_rho, order)
        returns, stderr = chebyshev_trace(graph.normalized, coeff, probes=probes,
                                          seed=seed, block_size=block_size)
        if np.any(returns <= 0) or not np.isfinite(returns).all():
            raise ArithmeticError("Invalid estimated return. Increase order or probe count.")
    ds = -2.0 * np.gradient(np.log(np.maximum(returns, 1e-15)), np.log(taus))
    return {"tau": taus, "return_prob": returns, "spectral_dim": ds, "return_se": stderr}


@dataclass(frozen=True)
class TopologyComparisonResult:
    sigma: float
    delta: float
    mode: str
    h0_wasserstein: float
    h1_wasserstein: float
    h0_bottleneck: float
    h1_bottleneck: float
    h0_total_pers_true: float
    h0_total_pers_pred: float
    h1_total_pers_true: float
    h1_total_pers_pred: float
    h1_pers_ratio: float
    betti0_l1_gap: float
    betti1_l1_gap: float
    ds_mae: float


def compare_coupled_topology(
    coords: np.ndarray,
    X_true: np.ndarray,
    X_pred: np.ndarray,
    *,
    sigma: float,
    delta: float | None = None,
    mode: str = "spatial_geodesic",
    max_points: int = 240,
    seed: int = 0,
    subsample_idx: np.ndarray | None = None,
) -> TopologyComparisonResult:
    """Compute H0 and H1 coupled persistent homology distortion, Betti curve L1 gaps,
    and coupled spectral-dimension error between `X_true` and `X_pred` at scale `(sigma, delta)`.

    Automatically standardizes feature scale using ONLY `X_true` median pairwise distance
    when `delta is None` (so `X_pred` cannot hide collapse by rescaling its own metric!).
    """
    coords = np.asarray(coords, dtype=np.float64)
    X_true = np.asarray(X_true, dtype=np.float64)
    X_pred = np.asarray(X_pred, dtype=np.float64)
    n = len(coords)

    if subsample_idx is not None:
        sel = np.asarray(subsample_idx, dtype=int)
    elif n > max_points:
        rng = np.random.default_rng(seed)
        sel = np.sort(rng.choice(n, max_points, replace=False))
    else:
        sel = np.arange(n)

    c_sub = coords[sel]
    t_sub = X_true[sel]
    p_sub = X_pred[sel]

    # Anchor feature coarse-graining scale delta strictly on X_true so variance collapse is penalized!
    if delta is None:
        pd_t = pdist(t_sub, metric="euclidean")
        delta = float(np.median(pd_t[pd_t > 0])) if np.any(pd_t > 0) else 1.0

    D_true = compute_coupled_distance_matrix(c_sub, t_sub, sigma=sigma, delta=delta, mode=mode)
    D_pred = compute_coupled_distance_matrix(c_sub, p_sub, sigma=sigma, delta=delta, mode=mode)

    r_true = ripser(D_true, distance_matrix=True, maxdim=1)["dgms"]
    r_pred = ripser(D_pred, distance_matrix=True, maxdim=1)["dgms"]

    h0_t, h0_p = _clean_diagram(r_true[0]), _clean_diagram(r_pred[0])
    h1_t, h1_p = _clean_diagram(r_true[1]), _clean_diagram(r_pred[1])

    w0 = float(wasserstein(h0_t, h0_p)) if (len(h0_t) or len(h0_p)) else 0.0
    w1 = float(wasserstein(h1_t, h1_p)) if (len(h1_t) or len(h1_p)) else 0.0
    b0 = float(bottleneck(h0_t, h0_p)) if (len(h0_t) or len(h0_p)) else 0.0
    b1 = float(bottleneck(h1_t, h1_p)) if (len(h1_t) or len(h1_p)) else 0.0

    tp0_t = float(np.sum(h0_t[:, 1] - h0_t[:, 0])) if len(h0_t) else 0.0
    tp0_p = float(np.sum(h0_p[:, 1] - h0_p[:, 0])) if len(h0_p) else 0.0
    tp1_t = float(np.sum(h1_t[:, 1] - h1_t[:, 0])) if len(h1_t) else 0.0
    tp1_p = float(np.sum(h1_p[:, 1] - h1_p[:, 0])) if len(h1_p) else 0.0

    # Effective Betti curves on a common filtration grid anchored to D_true
    d_max = float(np.quantile(D_true[D_true > 0], 0.90)) if np.any(D_true > 0) else 1.0
    grid = np.linspace(0.0, d_max, 64)
    betti0_t = effective_betti_curve(h0_t, grid) / max(len(sel), 1)
    betti0_p = effective_betti_curve(h0_p, grid) / max(len(sel), 1)
    betti1_t = effective_betti_curve(h1_t, grid) / max(len(sel), 1)
    betti1_p = effective_betti_curve(h1_p, grid) / max(len(sel), 1)
    b0_gap = float(np.mean(np.abs(betti0_t - betti0_p)))
    b1_gap = float(np.mean(np.abs(betti1_t - betti1_p)))

    # Coupled spectral dimension comparison (skip for naive_pointcloud)
    if mode == "naive_pointcloud":
        ds_mae = 0.0
    else:
        ds_t = coupled_spectral_dimension(c_sub, t_sub, sigma=sigma, delta=delta)["spectral_dim"]
        ds_p = coupled_spectral_dimension(c_sub, p_sub, sigma=sigma, delta=delta)["spectral_dim"]
        ds_mae = float(np.mean(np.abs(ds_t - ds_p)))

    return TopologyComparisonResult(
        sigma=float(sigma),
        delta=float(delta),
        mode=mode,
        h0_wasserstein=w0,
        h1_wasserstein=w1,
        h0_bottleneck=b0,
        h1_bottleneck=b1,
        h0_total_pers_true=tp0_t,
        h0_total_pers_pred=tp0_p,
        h1_total_pers_true=tp1_t,
        h1_total_pers_pred=tp1_p,
        h1_pers_ratio=tp1_p / max(tp1_t, 1e-8),
        betti0_l1_gap=b0_gap,
        betti1_l1_gap=b1_gap,
        ds_mae=ds_mae,
    )


def multiscale_topology_loss_torch(
    pred: "torch.Tensor",
    target: "torch.Tensor",
    P_fine: "torch.Tensor",
    P_coarse: "torch.Tensor",
    *,
    energy_weight: float = 0.05,
) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Differentiable multiscale spectral/topological consistency loss for Phase 3 SMFVI-GF.

    Preserves BOTH:
      1. High-frequency spatial gradient / local niche contrast: (I - P_fine) pred vs (I - P_fine) target
         (Bayes-consistent high-pass MSE + gentle variance-matching on fine Laplacian residuals
         so predictable fine structure is sharpened without amplifying single-spot shot noise!).
      2. Coarse-scale macro consistency: P_coarse pred vs P_coarse target.
    """

    # Coarse & fine decomposed fields (supports both dense and sparse P operators)
    def _mm(P, X):
        return torch.sparse.mm(P, X) if P.is_sparse else P @ X

    pred_hp = pred - _mm(P_fine, pred)
    targ_hp = target - _mm(P_fine, target)
    # 1. Bayes-consistent fine-scale residual fidelity
    hp_mse = (pred_hp - targ_hp).square().mean()

    # 2. Gentle fine-scale spectral energy preservation (prevents flat collapse without noise inflation)
    pred_hp_std = torch.sqrt(pred_hp.square().mean(dim=0) + 1e-6)
    targ_hp_std = torch.sqrt(targ_hp.square().mean(dim=0) + 1e-6)
    energy_match = (pred_hp_std - targ_hp_std).square().mean()

    # 3. Coarse-scale macro consistency
    pred_lp = _mm(P_coarse, pred)
    targ_lp = _mm(P_coarse, target)
    lp_mse = (pred_lp - targ_lp).square().mean()

    return hp_mse + energy_weight * energy_match, lp_mse
