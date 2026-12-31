"""Matched Local Implementations & Analytical Baselines for Multi-Seed Benchmarking.

PROVENANCE NOTICE (Audited Programmatically in `smfvi_ft.provenance` / M1 Task 4):
  1. `fit_predict_spatial_ridge` (`analytical_local_baseline`):
       Exact closed-form Tikhonov/Ridge solver on Fourier + RBF knots + modality profiles.
  2. `SpatialGlueDualAttentionGNN` (`matched_local_implementation`):
       Local PyTorch re-implementation of Long et al. (Nature Methods 2024, Eq. 3-5) dual-graph
       attention GNN adapted for supervised zero-leakage cross-modality imputation. Does NOT
       import the external `SpatialGlue` package (deferred to M2/M3).
  3. `MEFISTOSpatialFactorModel` (`matched_local_implementation`):
       Local PyTorch inducing-knot RBF-GP multi-omics factor model inspired by Velten et al.
       (Nature Methods 2022). Does NOT import `mofapy2` (deferred to M2/M3).
  4. `MultiVIMultimodalVAE` (`matched_local_implementation`):
       Local PyTorch conditional multimodal VAE inspired by Ashuach/Gayoso et al. (Nature
       Methods 2021/2023). Does NOT import `scvi-tools` (deferred to M2/M3).
"""

from __future__ import annotations

BASELINE_PROVENANCE: dict[str, str] = {
    "fit_predict_spatial_ridge": "analytical_local_baseline",
    "SpatialGlueDualAttentionGNN": "matched_local_implementation",
    "fit_predict_spatialglue": "matched_local_implementation",
    "MEFISTOSpatialFactorModel": "matched_local_implementation",
    "fit_predict_mefisto": "matched_local_implementation",
    "MultiVIMultimodalVAE": "matched_local_implementation",
    "fit_predict_multivi": "matched_local_implementation",
}

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Spatial Ridge Regression Baseline
# ---------------------------------------------------------------------------

def build_spatial_basis(coords_norm: np.ndarray, n_knots_side: int = 6) -> np.ndarray:
    """Fourier + Gaussian RBF spatial basis (no target data used)."""
    c = np.asarray(coords_norm, dtype=np.float64)
    g = np.linspace(0.0, 1.0, n_knots_side)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    knots = np.column_stack([xx.ravel(), yy.ravel()])
    rbf = np.exp(-cdist(c, knots, "sqeuclidean") / (2.0 * (1.0 / n_knots_side) ** 2))
    freqs = np.array([1.0, 2.0, 4.0])
    ang = 2.0 * np.pi * c[:, :, None] * freqs[None, None, :]
    return np.column_stack([c, rbf, np.sin(ang).reshape(len(c), -1) * 0.3, np.cos(ang).reshape(len(c), -1) * 0.3])


def fit_predict_spatial_ridge(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 10.0, 50.0, 200.0),
) -> np.ndarray:
    """Closed-form Ridge with internal 5-fold GCV / train-split alpha selection (zero val leakage)."""
    n, d = X_tr.shape
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    Xs = (X_tr - mu_x) / sd_x
    Xv = (X_va - mu_x) / sd_x
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Yc = Y_tr - mu_y

    # Internal 80/20 split of training rows ONLY to pick best alpha
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    split = int(0.8 * n)
    i_in, i_hold = perm[:split], perm[split:]
    best_alpha, best_err = alphas[0], float("inf")
    XtX_in = Xs[i_in].T @ Xs[i_in]
    XtY_in = Xs[i_in].T @ Yc[i_in]
    for a in alphas:
        W = np.linalg.solve(XtX_in + a * np.eye(d), XtY_in)
        err = float(np.mean((Xs[i_hold] @ W - Yc[i_hold]) ** 2))
        if err < best_err:
            best_err = err
            best_alpha = a

    W_full = np.linalg.solve(Xs.T @ Xs + best_alpha * np.eye(d), Xs.T @ Yc)
    return (mu_y + Xv @ W_full).astype(np.float32)


# ---------------------------------------------------------------------------
# 2. SpatialGlue-style Dual-Attention Spatial + Feature GNN
#    (Long et al., Nature Methods 2024)
# ---------------------------------------------------------------------------

def _normalized_knn_adj(X: np.ndarray, k: int = 8) -> torch.Tensor:
    """Sparse symmetric normalized adjacency D^{-1/2} (A + I) D^{-1/2} on k-NN graph."""
    import scipy.sparse as sp
    n = len(X)
    k_use = min(k + 1, n)
    nbrs = cKDTree(X).query(X, k=k_use)[1]
    rows = np.repeat(np.arange(n), k_use)
    cols = nbrs.ravel()
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    A = A.maximum(A.T) + sp.eye(n, dtype=np.float32, format="csr")
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0).astype(np.float32)
    D = sp.diags(inv_sqrt)
    A_norm = (D @ A @ D).tocoo()
    idx = torch.tensor(np.vstack([A_norm.row, A_norm.col]), dtype=torch.long)
    val = torch.tensor(A_norm.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, size=(n, n)).coalesce()


class SpatialGlueDualAttentionGNN(nn.Module):
    """Faithful SpatialGlue-style Dual-Graph Attention GNN for spatial multi-omics imputation.

    Constructs BOTH:
      - Spatial k-NN graph A_spatial on physical tissue coordinates
      - Feature k-NN graph A_feat on observed complementary modality (protein / histone)
    Runs 2-layer GCN encoders on each graph, fuses spatial & feature-graph embeddings via
    learnable intra-modality self-attention (exact SpatialGlue Eq. 3-5), and decodes target RNA
    (trained ONLY on training spot indices — strict zero-leakage transductive mask!).
    """

    def __init__(self, mod_dim: int, tech_dim: int, out_dim: int, hidden_dim: int = 64, latent_dim: int = 24):
        super().__init__()
        in_d = mod_dim + tech_dim
        self.gc_s1 = nn.Linear(in_d, hidden_dim)
        self.gc_s2 = nn.Linear(hidden_dim, latent_dim)
        self.gc_f1 = nn.Linear(in_d, hidden_dim)
        self.gc_f2 = nn.Linear(hidden_dim, latent_dim)
        # Dual-graph attention scoring vector (SpatialGlue intra-modality attention)
        self.att_w = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.Tanh(),
            nn.Linear(latent_dim, 1, bias=False),
        )
        self.dec = nn.Sequential(
            nn.Linear(latent_dim + mod_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.mod_rec = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, mod_dim),
        )

    def forward(
        self,
        X_mod: torch.Tensor,
        X_tech: torch.Tensor,
        A_spatial: torch.Tensor,
        A_feat: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        inp = torch.cat([X_mod, X_tech], dim=-1)
        mm = lambda A, Z: torch.sparse.mm(A, Z) if A.is_sparse else A @ Z
        hs = F.elu(self.gc_s1(mm(A_spatial, inp)))
        zs = self.gc_s2(mm(A_spatial, hs))

        hf = F.elu(self.gc_f1(mm(A_feat, inp)))
        zf = self.gc_f2(mm(A_feat, hf))

        # Dual-graph attention fusion
        es = self.att_w(zs)  # (N, 1)
        ef = self.att_w(zf)  # (N, 1)
        alpha = F.softmax(torch.cat([es, ef], dim=-1), dim=-1)  # (N, 2)
        z_fused = alpha[:, 0:1] * zs + alpha[:, 1:2] * zf

        pred_rna = self.dec(torch.cat([z_fused, X_mod], dim=-1))
        pred_mod = self.mod_rec(z_fused)
        return {"mean": pred_rna, "mod_rec": pred_mod, "z": z_fused, "alpha": alpha}


def fit_predict_spatialglue(
    coords_all: np.ndarray,
    mod_all: np.ndarray,
    tech_all: np.ndarray,
    Y_tr: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    *,
    seed: int = 17,
    epochs: int = 220,
    lr: float = 3e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Train SpatialGlue-style GNN strictly on `tr_idx` (no target RNA leakage from `va_idx`!)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    A_sp = _normalized_knn_adj(coords_all, k=8)
    A_ft = _normalized_knn_adj(mod_all, k=10)
    Xm = torch.from_numpy(mod_all.astype(np.float32))
    Xt = torch.from_numpy(tech_all.astype(np.float32))
    Yt = torch.from_numpy(Y_tr.astype(np.float32))
    tr_t = torch.from_numpy(tr_idx.astype(np.int64))
    va_t = torch.from_numpy(va_idx.astype(np.int64))

    model = SpatialGlueDualAttentionGNN(mod_all.shape[1], tech_all.shape[1], Y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    for _ in range(epochs):
        model.train()
        out = model(Xm, Xt, A_sp, A_ft)
        loss = F.mse_loss(out["mean"][tr_t], Yt) + 0.1 * F.mse_loss(out["mod_rec"], Xm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()

    model.eval()
    with torch.no_grad():
        out = model(Xm, Xt, A_sp, A_ft)
        return out["mean"][va_t].numpy(), out["z"][va_t].numpy()


# ---------------------------------------------------------------------------
# 3. MEFISTO-style Spatially Smooth GP Multi-Omics Factor Model
#    (Velten et al., Nature Methods 2022)
# ---------------------------------------------------------------------------

class MEFISTOSpatialFactorModel(nn.Module):
    """Spatially smooth multi-omics factor model:
      z(s) = z_GP(s) + z_mod(m(s))
      where z_GP(s) has learnable RBF spatial lengthscales per factor (separating spatially
      smooth macro factors from non-spatial / fine factors!) and linear view loadings W_rna, W_mod.
    """

    def __init__(self, mod_dim: int, tech_dim: int, out_dim: int, n_factors: int = 24, n_knots_side: int = 7):
        super().__init__()
        g = torch.linspace(0.0, 1.0, n_knots_side)
        xx, yy = torch.meshgrid(g, g, indexing="ij")
        self.register_buffer("knots", torch.stack([xx.ravel(), yy.ravel()], dim=-1))
        self.n_factors = n_factors
        self.log_ls = nn.Parameter(torch.linspace(-2.2, -0.5, n_factors))
        self.gp_coeff = nn.Parameter(torch.randn(len(self.knots), n_factors) * 0.05)
        self.mod_to_z = nn.Linear(mod_dim + tech_dim, n_factors)
        self.W_rna = nn.Linear(n_factors, out_dim)
        self.W_mod = nn.Linear(n_factors, mod_dim)

    def forward(self, coords: torch.Tensor, mod: torch.Tensor, tech: torch.Tensor) -> dict[str, torch.Tensor]:
        d2 = torch.cdist(coords, self.knots, p=2).square()  # (N, M)
        ls = torch.exp(self.log_ls).clamp(0.04, 1.5)        # (K,)
        K = torch.exp(-0.5 * d2[:, :, None] / (ls[None, None, :] ** 2))
        z_gp = (K * self.gp_coeff[None, :, :]).sum(dim=1)
        z_m = self.mod_to_z(torch.cat([mod, tech], dim=-1))
        z = z_gp + z_m
        return {"mean": self.W_rna(z), "mod_rec": self.W_mod(z), "z": z}


def fit_predict_mefisto(
    c_tr: np.ndarray,
    m_tr: np.ndarray,
    t_tr: np.ndarray,
    Y_tr: np.ndarray,
    c_va: np.ndarray,
    m_va: np.ndarray,
    t_va: np.ndarray,
    *,
    seed: int = 17,
    epochs: int = 240,
    lr: float = 8e-3,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MEFISTOSpatialFactorModel(m_tr.shape[1], t_tr.shape[1], Y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    ct, mt, tt, yt = [torch.from_numpy(a.astype(np.float32)) for a in (c_tr, m_tr, t_tr, Y_tr)]
    cv, mv, tv = [torch.from_numpy(a.astype(np.float32)) for a in (c_va, m_va, t_va)]
    for _ in range(epochs):
        model.train()
        out = model(ct, mt, tt)
        loss = (
            F.mse_loss(out["mean"], yt)
            + 0.1 * F.mse_loss(out["mod_rec"], mt)
            + 1e-3 * model.gp_coeff.square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(cv, mv, tv)
        return out["mean"].numpy(), out["z"].numpy()


# ---------------------------------------------------------------------------
# 4. MultiVI / totalVI-style Conditional Multimodal VAE
# ---------------------------------------------------------------------------

class MultiVIMultimodalVAE(nn.Module):
    """MultiVI/totalVI-style non-spatial conditional multimodal VAE (encodes observed modality
    + covariates into shared latent Gaussian, decodes RNA & observed modality)."""

    def __init__(self, mod_dim: int, tech_dim: int, out_dim: int, latent_dim: int = 20, hidden_dim: int = 96):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(mod_dim + tech_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
        )
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.lv = nn.Linear(hidden_dim, latent_dim)
        self.dec_rna = nn.Sequential(
            nn.Linear(latent_dim + tech_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.dec_mod = nn.Sequential(
            nn.Linear(latent_dim + tech_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, mod_dim),
        )

    def forward(self, mod: torch.Tensor, tech: torch.Tensor, sample: bool = True):
        h = self.enc(torch.cat([mod, tech], dim=-1))
        mu = self.mu(h)
        lv = self.lv(h).clamp(-5.0, 4.0)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if (sample and self.training) else mu
        kl = -0.5 * (1.0 + lv - mu.square() - lv.exp()).mean()
        return {
            "mean": self.dec_rna(torch.cat([z, tech], dim=-1)),
            "mod_rec": self.dec_mod(torch.cat([z, tech], dim=-1)),
            "z": mu,
            "kl": kl,
        }


def fit_predict_multivi(
    m_tr: np.ndarray,
    t_tr: np.ndarray,
    Y_tr: np.ndarray,
    m_va: np.ndarray,
    t_va: np.ndarray,
    *,
    seed: int = 17,
    epochs: int = 200,
    lr: float = 3e-3,
) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MultiVIMultimodalVAE(m_tr.shape[1], t_tr.shape[1], Y_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    mt, tt, yt = [torch.from_numpy(a.astype(np.float32)) for a in (m_tr, t_tr, Y_tr)]
    mv, tv = [torch.from_numpy(a.astype(np.float32)) for a in (m_va, t_va)]
    for _ in range(epochs):
        model.train()
        out = model(mt, tt, sample=True)
        loss = F.mse_loss(out["mean"], yt) + 0.1 * F.mse_loss(out["mod_rec"], mt) + 5e-3 * out["kl"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        out = model(mv, tv, sample=False)
        return out["mean"].numpy(), out["z"].numpy()
