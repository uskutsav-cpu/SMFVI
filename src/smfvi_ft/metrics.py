"""Standardized evaluation metrics including scIB-style Bio Conservation vs. Batch Correction
(Luecken et al., Nature Methods 2022), patient-macro aggregation, Moran's I, and paired tests.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as t_dist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, silhouette_samples


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt(np.square(a).sum() * np.square(b).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else float("nan")


def within_gene_spatial_r(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    T = truth[:, mask] if mask is not None else truth
    P = pred[:, mask] if mask is not None else pred
    rs = np.asarray([safe_pearson(T[:, g], P[:, g]) for g in range(T.shape[1])])
    return float(np.nanmean(rs)) if np.isfinite(rs).any() else float("nan")


def spatial_moran_i(values: np.ndarray, coords: np.ndarray, k: int = 6) -> float:
    n = len(values)
    if n < 4:
        return float("nan")
    nbrs = cKDTree(coords).query(coords, k=min(k + 1, n))[1][:, 1:]
    c = np.asarray(values, dtype=np.float64) - float(np.mean(values))
    den = float(np.square(c).sum())
    if den <= 1e-12:
        return float("nan")
    return float(n / nbrs.size * (c[:, None] * c[nbrs]).sum() / den)


def batch_moran_i(matrix: np.ndarray, coords: np.ndarray, k: int = 6) -> np.ndarray:
    """Vectorized exact k-NN Moran's I across all columns of `matrix` (N, G) with one cKDTree build."""
    M = np.asarray(matrix, dtype=np.float64)
    n, g = M.shape
    if n < 4:
        return np.full(g, np.nan, dtype=np.float64)
    nbrs = cKDTree(coords).query(coords, k=min(k + 1, n))[1][:, 1:]  # (N, k)
    C = M - M.mean(axis=0, keepdims=True)
    den = np.square(C).sum(axis=0)  # (G,)
    # Average neighbor centered value per spot: (N, G)
    nbr_sum = C[nbrs].sum(axis=1)  # (N, G)
    num = (C * nbr_sum).sum(axis=0)
    out = np.full(g, np.nan, dtype=np.float64)
    ok = den > 1e-12
    out[ok] = (n / nbrs.size) * num[ok] / den[ok]
    return out


def feature_mean_mse(truth: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean((pred.mean(axis=0) - truth.mean(axis=0)) ** 2))


def centered_mse(truth: np.ndarray, pred: np.ndarray) -> float:
    tc = truth - truth.mean(axis=0, keepdims=True)
    pc = pred - pred.mean(axis=0, keepdims=True)
    return float(np.mean((pc - tc) ** 2))


def paired_t_ci(diffs: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(max(n, 1))
    crit = float(t_dist.ppf(1.0 - alpha / 2.0, df=max(n - 1, 1)))
    t_stat = mean / max(se, 1e-12)
    p_val = float(2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=max(n - 1, 1)))) if n > 1 else float("nan")
    return {
        "n": int(n),
        "mean": mean,
        "sd": sd,
        "ci95_low": mean - crit * se,
        "ci95_high": mean + crit * se,
        "t_stat": t_stat,
        "p_value": p_val,
    }


def scib_bio_batch_metrics(
    embeddings: np.ndarray,
    bio_labels: np.ndarray,
    batch_labels: np.ndarray,
    *,
    k_lisi: int = 30,
    seed: int = 0,
) -> dict[str, float]:
    """Exact Luecken et al. (Nature Methods 2022) scIB-style Bio Conservation & Batch Correction metrics.

    All metrics are scaled to [0, 1] (higher = better):
      Bio Conservation:
        - `asw_bio`: (silhouette_score(Z, bio_labels) + 1) / 2
        - `ari`: Adjusted Rand Index between K-means clusters on Z and bio_labels
        - `nmi`: Normalized Mutual Information between K-means clusters on Z and bio_labels
        - `clisi`: Normalized inverse Simpson diversity of bio labels in k-NN (1 = pure niches)
      Batch Correction:
        - `asw_batch`: 1 - mean_c mean_{i in c} |s_batch(i)| (per-bio-label batch mixing silhouette)
        - `ilisi`: Normalized inverse Simpson diversity of batch labels in k-NN (1 = well-mixed)
        - `pcr_batch`: 1 - R^2 of linear regression predicting Z from batch one-hot (variance-weighted)
      Composites:
        - `bio_score`: mean(asw_bio, ari, nmi, clisi)
        - `batch_score`: mean(asw_batch, ilisi, pcr_batch)
        - `scib_total`: 0.6 * bio_score + 0.4 * batch_score
    """
    Z = np.asarray(embeddings, dtype=np.float64)
    bio = np.asarray(bio_labels)
    batch = np.asarray(batch_labels)
    n = len(Z)

    uniq_bio = np.unique(bio)
    uniq_batch = np.unique(batch)

    # 1. Bio ASW
    if len(uniq_bio) >= 2 and len(uniq_bio) < n:
        asw_bio = float((silhouette_score(Z, bio) + 1.0) / 2.0)
    else:
        asw_bio = 0.5

    # 2. ARI & NMI via K-means matching true cluster count
    if len(uniq_bio) >= 2:
        km = KMeans(n_clusters=len(uniq_bio), n_init=10, random_state=seed).fit_predict(Z)
        ari = float(max(0.0, adjusted_rand_score(bio, km)))
        nmi = float(normalized_mutual_info_score(bio, km))
    else:
        ari = nmi = 0.0

    # 3. k-NN cLISI & iLISI (inverse Simpson index normalized to [0, 1])
    k = min(k_lisi, n - 1)
    nbrs = cKDTree(Z).query(Z, k=k + 1)[1][:, 1:]

    def inv_simpson(labels, n_classes):
        if n_classes <= 1:
            return np.ones(n)
        out = np.zeros(n)
        for i in range(n):
            _, cnts = np.unique(labels[nbrs[i]], return_counts=True)
            probs = cnts / float(k)
            out[i] = 1.0 / np.sum(probs ** 2)
        return out

    clisi_raw = inv_simpson(bio, len(uniq_bio))
    clisi = float(np.clip((len(uniq_bio) - np.median(clisi_raw)) / max(len(uniq_bio) - 1, 1), 0.0, 1.0))

    ilisi_raw = inv_simpson(batch, len(uniq_batch))
    ilisi = float(np.clip((np.median(ilisi_raw) - 1.0) / max(len(uniq_batch) - 1, 1), 0.0, 1.0))

    # 4. Batch ASW (computed within each bio label, Luecken et al. exact formula)
    if len(uniq_batch) >= 2:
        batch_scores = []
        for b_lbl in uniq_bio:
            idx = np.flatnonzero(bio == b_lbl)
            if len(idx) >= 4 and len(np.unique(batch[idx])) >= 2:
                s_vals = silhouette_samples(Z[idx], batch[idx])
                batch_scores.append(float(np.mean(1.0 - np.abs(s_vals))))
        asw_batch = float(np.mean(batch_scores)) if batch_scores else 0.5
    else:
        asw_batch = 1.0

    # 5. PCR batch (1 - variance fraction explained by batch)
    if len(uniq_batch) >= 2:
        Zc = Z - Z.mean(axis=0, keepdims=True)
        tot_var = float(np.sum(Zc ** 2))
        if tot_var > 1e-12:
            B_oh = np.zeros((n, len(uniq_batch)), dtype=np.float64)
            for j, bl in enumerate(uniq_batch):
                B_oh[batch == bl, j] = 1.0
            coef, _, _, _ = np.linalg.lstsq(B_oh, Zc, rcond=None)
            pred_b = B_oh @ coef
            r2_b = float(np.sum(pred_b ** 2) / tot_var)
            pcr_batch = float(np.clip(1.0 - r2_b, 0.0, 1.0))
        else:
            pcr_batch = 1.0
    else:
        pcr_batch = 1.0

    bio_score = float(np.mean([asw_bio, ari, nmi, clisi]))
    batch_score = float(np.mean([asw_batch, ilisi, pcr_batch]))
    scib_total = float(0.6 * bio_score + 0.4 * batch_score)

    return {
        "asw_bio": asw_bio,
        "ari": ari,
        "nmi": nmi,
        "clisi": clisi,
        "asw_batch": asw_batch,
        "ilisi": ilisi,
        "pcr_batch": pcr_batch,
        "bio_score": bio_score,
        "batch_score": batch_score,
        "scib_total": scib_total,
    }
