#!/usr/bin/env python3
"""Post-audit Diagnostic B: Spectral root-cause of the 34-spot osteosarcoma graph fragility.

Runs STRICTLY on the GSE293065 discovery sections (25 sections, 18 patients, 14 in
primary-vs-lung analysis). NEVER accesses TARGET-OS or GSE21257 clinical cohorts.
All outputs live strictly under results/post_audit/graph_stability/.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[_v] = "1"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh, svds
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m6.common import RESULT as M6_RESULT
from smfvi_ft.m6.common import records
from smfvi_ft.m6.discovery import load_patches
from smfvi_ft.m6.sensitivity import prior_partition
from smfvi_ft.m6.smfvi_fast_ops import chebyshev_bandpass_filter, physical_adjacency
from smfvi_ft.m6.spatial_data import panel_names
from smfvi_ft.m6.spatial_eval import (
    load_section,
    normalize_energy,
    patch_data,
    patches,
    pca,
    read_fits,
)
from smfvi_ft.m6.states import Discovery
from smfvi_ft.sparse_diffusion import CoupledGraph, build_coupled_graph, coupled_affinity

OUT = ROOT / "results/post_audit/graph_stability"


def build_regularized_graph(
    mm: np.ndarray,
    z: np.ndarray,
    *,
    sigma: float = 0.15,
    k: int = 12,
    reg_lambda: float = 1e-2,
    drop_tiny_edges_cutoff: float | None = None,
) -> CoupledGraph:
    """Canonical self-loop regularized normalized graph:
       S_reg = (D + lam I)^(-1/2) (W + lam I) (D + lam I)^(-1/2),
       L_reg = I - S_reg.
    """
    w = coupled_affinity(mm, z, sigma=sigma, k=k)
    w = (0.5 * (w + w.T)).tocsr()
    if drop_tiny_edges_cutoff is not None:
        raw_deg = np.asarray(w.sum(axis=1)).ravel()
        tiny = raw_deg <= drop_tiny_edges_cutoff
        if tiny.any():
            keep = (~tiny).astype(np.float64)
            diag_mask = sparse.diags(keep, format="csr")
            w = (diag_mask @ w @ diag_mask).tocsr()
            w.eliminate_zeros()
    n = w.shape[0]
    w_reg = (w + sparse.diags(np.full(n, float(reg_lambda)), format="csr")).tocsr()
    deg_reg = np.asarray(w_reg.sum(axis=1)).ravel()
    inv_sqrt = 1.0 / np.sqrt(deg_reg)
    w_reg.data *= np.repeat(inv_sqrt, np.diff(w_reg.indptr))
    w_reg.data *= inv_sqrt[w_reg.indices]
    w_reg.sort_indices()
    return CoupledGraph(w_reg, deg_reg)


def partition_from_graph(graph: CoupledGraph, z: np.ndarray, mm: np.ndarray):
    smooth = graph.heat(z, 2.0, order=20)
    band = chebyshev_bandpass_filter(graph, z)
    joint = np.c_[normalize_energy(smooth), 0.4 * normalize_energy(band)]
    classes = KMeans(n_clusters=6, n_init=20, random_state=6004).fit_predict(joint)
    patch_ids, _ = patches(classes, physical_adjacency(mm))
    return patch_ids, smooth, band


def spectral_gap(S: sparse.csr_matrix) -> float:
    n = S.shape[0]
    L = (sparse.eye(n, format="csr") - S).tocsr()
    k_eig = min(8, n - 2)
    vals = np.sort(eigsh(L, k=k_eig, which="SM", return_eigenvectors=False, tol=1e-6))
    pos = vals[vals > 1e-7]
    return float(pos[0]) if len(pos) else 0.0


def operator_norm_diff(S1: sparse.csr_matrix, S2: sparse.csr_matrix) -> float:
    diff = (S1 - S2).tocsr()
    if diff.nnz == 0:
        return 0.0
    return float(svds(diff, k=1, return_singular_vectors=False)[0])


def run_diagnostic() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    sections = [r for r in records(M6_RESULT / "sections.csv") if int(r["included"])]
    manifest = list(records(M6_RESULT / "input_manifest.csv"))
    genes = np.concatenate(panel_names()[:2])
    _, active_canonical = load_patches(sections, "SMFVI_GF")

    spot_rows = []
    section_rows = []
    reg_lambdas = (1e-2, 1e-1)
    reg_patches = {lam: {} for lam in reg_lambdas}
    reg_perturbed_patches = {lam: {} for lam in reg_lambdas}
    prior_patches = {}

    for row in manifest:
        gsm = row["gsm"]
        x, _ = load_section(row)
        runs = read_fits(x, row, "SMFVI_GF")[0]
        z = pca(np.hstack([normalize_energy(v) for v in runs]), 16)

        # Raw symmetric affinity W before normalization
        w_dir = coupled_affinity(x.mm, z, sigma=0.15, k=12)
        w_sym = (0.5 * (w_dir + w_dir.T)).tocsr()
        raw_deg = np.asarray(w_sym.sum(axis=1)).ravel()
        phys_adj = physical_adjacency(x.mm)
        _, phys_comp = connected_components(phys_adj, directed=False)
        comp_sizes = np.bincount(phys_comp)

        # Nearest-neighbor physical distances (mm) & feature distances
        tree = cKDTree(x.mm)
        nn_dists, nn_idx = tree.query(x.mm, k=2, workers=1)
        nn1_mm = nn_dists[:, 1]
        nn1_feat = np.linalg.norm(z - z[nn_idx[:, 1]], axis=1)

        g_canon = build_coupled_graph(x.mm, z, sigma=0.15, k=12, absorb_isolates=True)
        g_prior_raw = build_coupled_graph(x.mm, z, sigma=0.15, k=12, absorb_isolates=False)
        isolated_prior = g_prior_raw.degree == 0
        s_prior = g_prior_raw.normalized
        if isolated_prior.any():
            s_prior = (s_prior + sparse.diags(isolated_prior.astype(float), format="csr")).tocsr()
            s_prior.sort_indices()
        g_prior = CoupledGraph(s_prior, g_prior_raw.degree)

        tiny_mask = (g_canon.degree > 0.0) & (g_canon.degree <= 1e-12)
        tiny_idx = np.flatnonzero(tiny_mask)
        n_tiny = int(len(tiny_idx))

        # Compute exact smooth & bandpass norms on canonical vs prior
        smooth_canon = g_canon.heat(z, 2.0, order=20)
        band_canon = chebyshev_bandpass_filter(g_canon, z)
        smooth_prior = g_prior.heat(z, 2.0, order=20)
        band_prior = chebyshev_bandpass_filter(g_prior, z)

        band_norms_canon = np.linalg.norm(band_canon, axis=1)
        smooth_norms_canon = np.linalg.norm(smooth_canon, axis=1)
        band_norms_prior = np.linalg.norm(band_prior, axis=1)
        smooth_norms_prior = np.linalg.norm(smooth_prior, axis=1)

        band_energy_canon = float(np.sqrt(np.mean(band_norms_canon**2)))
        band_energy_prior = float(np.sqrt(np.mean(band_norms_prior**2)))
        smooth_energy_canon = float(np.sqrt(np.mean(smooth_norms_canon**2)))
        smooth_energy_prior = float(np.sqrt(np.mean(smooth_norms_prior**2)))

        # Replicate canonical & prior partitions
        p_canon = active_canonical[gsm]["patch_ids"]
        p_prior = prior_partition(z, x.mm, g_canon)
        prior_patches[gsm] = patch_data(p_prior, x)
        patch_ari_canon_prior = float(adjusted_rand_score(p_canon, p_prior))

        op_shift = operator_norm_diff(g_canon.normalized, g_prior.normalized)
        gap_canon = spectral_gap(g_canon.normalized)
        gap_prior = spectral_gap(g_prior.normalized)

        # Record spot-level diagnostics for all 34 tiny-degree spots
        for idx in tiny_idx:
            row_start, row_end = w_sym.indptr[idx], w_sym.indptr[idx + 1]
            row_w = w_sym.data[row_start:row_end]
            max_edge_w = float(row_w.max()) if len(row_w) else 0.0
            deg_i = float(g_canon.degree[idx])
            spot_rows.append(
                {
                    "gsm": gsm,
                    "spot_index": int(idx),
                    "nn1_dist_mm": float(nn1_mm[idx]),
                    "nn1_dist_um": float(nn1_mm[idx] * 1000.0),
                    "nn1_feature_l2": float(nn1_feat[idx]),
                    "raw_degree": deg_i,
                    "inv_sqrt_degree": float(1.0 / np.sqrt(deg_i)),
                    "max_edge_weight": max_edge_w,
                    "n_nonzero_edges": int(len(row_w)),
                    "phys_component_size": int(comp_sizes[phys_comp[idx]]),
                    "canon_smooth_norm": float(smooth_norms_canon[idx]),
                    "prior_smooth_norm": float(smooth_norms_prior[idx]),
                    "canon_band_norm": float(band_norms_canon[idx]),
                    "prior_band_norm": float(band_norms_prior[idx]),
                    "section_median_canon_band_norm": float(np.median(band_norms_canon)),
                    "band_blowup_ratio": float(
                        band_norms_canon[idx] / max(float(np.median(band_norms_canon)), 1e-12)
                    ),
                }
            )

        sec_entry = {
            "gsm": gsm,
            "n_spots": int(x.n),
            "tiny_degree_spots": n_tiny,
            "zero_degree_spots": int((g_canon.degree == 0.0).sum()),
            "min_pos_degree": float(g_canon.degree[g_canon.degree > 0].min()),
            "operator_norm_shift_canon_vs_prior": op_shift,
            "spectral_gap_canon": gap_canon,
            "spectral_gap_prior": gap_prior,
            "smooth_rms_canon": smooth_energy_canon,
            "smooth_rms_prior": smooth_energy_prior,
            "band_rms_canon": band_energy_canon,
            "band_rms_prior": band_energy_prior,
            "band_rms_ratio_canon_over_prior": float(band_energy_canon / max(band_energy_prior, 1e-12)),
            "max_band_norm_canon": float(band_norms_canon.max()),
            "max_band_norm_prior": float(band_norms_prior.max()),
            "patch_ari_canon_vs_prior": patch_ari_canon_prior,
        }

        # Self-loop regularized normalized Laplacian L_reg(lambda)
        for lam in reg_lambdas:
            g_reg = build_regularized_graph(x.mm, z, sigma=0.15, k=12, reg_lambda=lam)
            g_reg_pert = build_regularized_graph(
                x.mm, z, sigma=0.15, k=12, reg_lambda=lam, drop_tiny_edges_cutoff=1e-12
            )
            p_reg, _, band_reg = partition_from_graph(g_reg, z, x.mm)
            p_reg_pert, _, _ = partition_from_graph(g_reg_pert, z, x.mm)
            reg_patches[lam][gsm] = patch_data(p_reg, x)
            reg_perturbed_patches[lam][gsm] = patch_data(p_reg_pert, x)
            tag = f"lam_{lam:g}"
            sec_entry[f"op_shift_{tag}_pert"] = operator_norm_diff(g_reg.normalized, g_reg_pert.normalized)
            sec_entry[f"max_band_norm_{tag}"] = float(np.linalg.norm(band_reg, axis=1).max())
            sec_entry[f"patch_ari_{tag}_vs_pert"] = float(adjusted_rand_score(p_reg, p_reg_pert))
            sec_entry[f"patch_ari_{tag}_vs_canon"] = float(adjusted_rand_score(p_reg, p_canon))
            sec_entry[f"patch_ari_{tag}_vs_prior"] = float(adjusted_rand_score(p_reg, p_prior))

        section_rows.append(sec_entry)

    # Global 25-section state-level audit via Discovery (GSE293065 ONLY!)
    disc_canon = Discovery(sections, active_canonical, genes).audit()
    disc_prior = Discovery(sections, prior_patches, genes).audit()
    assign_canon = np.concatenate([disc_canon["fit"].assignments[r["gsm"]] for r in sections])
    assign_prior = np.concatenate([disc_prior["fit"].assignments[r["gsm"]] for r in sections])

    ari_canon_vs_prior = float(adjusted_rand_score(assign_canon, assign_prior))
    w_canon = disc_canon["weights"]
    w_prior = disc_prior["weights"]

    reg_summaries = {}
    for lam in reg_lambdas:
        disc_reg = Discovery(sections, reg_patches[lam], genes).audit()
        disc_reg_pert = Discovery(sections, reg_perturbed_patches[lam], genes).audit()
        assign_reg = np.concatenate([disc_reg["fit"].assignments[r["gsm"]] for r in sections])
        assign_reg_pert = np.concatenate([disc_reg_pert["fit"].assignments[r["gsm"]] for r in sections])

        w_reg = disc_reg["weights"]
        w_reg_pert = disc_reg_pert["weights"]
        shared_pert = set(w_reg).intersection(w_reg_pert)
        signed_pert = sum(w_reg[g] * w_reg_pert[g] > 0 for g in shared_pert)
        shared_prior = set(w_reg).intersection(w_prior)
        signed_prior = sum(w_reg[g] * w_prior[g] > 0 for g in shared_prior)
        shared_canon = set(w_reg).intersection(w_canon)
        signed_canon = sum(w_reg[g] * w_canon[g] > 0 for g in shared_canon)

        reg_summaries[f"lambda_{lam:g}"] = {
            "reg_lambda": lam,
            "state_ari_under_cutoff_perturbation": float(adjusted_rand_score(assign_reg, assign_reg_pert)),
            "state_ari_vs_prior": float(adjusted_rand_score(assign_reg, assign_prior)),
            "state_ari_vs_canonical": float(adjusted_rand_score(assign_reg, assign_canon)),
            "lopo_auc": float(disc_reg["summary"]["lopo_auc"]),
            "lopo_exact_p": float(disc_reg["summary"]["lopo_p"]),
            "max_shift": float(disc_reg["summary"]["max_shift"]),
            "maxT_p": float(disc_reg["summary"]["maxT_p"]),
            "lopo_auc_perturbed": float(disc_reg_pert["summary"]["lopo_auc"]),
            "lopo_exact_p_perturbed": float(disc_reg_pert["summary"]["lopo_p"]),
            "markers_shared_under_perturbation": int(len(shared_pert)),
            "markers_same_sign_under_perturbation": int(signed_pert),
            "markers_shared_with_prior": int(len(shared_prior)),
            "markers_same_sign_with_prior": int(signed_prior),
            "markers_shared_with_canonical": int(len(shared_canon)),
            "markers_same_sign_with_canonical": int(signed_canon),
            "changed_sections_under_perturbation": int(
                sum(
                    not np.array_equal(
                        reg_patches[lam][r["gsm"]]["patch_ids"],
                        reg_perturbed_patches[lam][r["gsm"]]["patch_ids"],
                    )
                    for r in sections
                )
            ),
        }

    # Aggregate spot-level mechanism statistics
    blowup_ratios = [r["band_blowup_ratio"] for r in spot_rows]
    canon_band_norms = [r["canon_band_norm"] for r in spot_rows]
    prior_band_norms = [r["prior_band_norm"] for r in spot_rows]
    degrees = [r["raw_degree"] for r in spot_rows]
    nn1_um = [r["nn1_dist_um"] for r in spot_rows]

    summary = {
        "status": "post_audit_diagnostic",
        "cohort": "GSE293065_discovery_only",
        "external_clinical_cohorts_accessed": False,
        "n_sections": len(section_rows),
        "total_spots": sum(r["n_spots"] for r in section_rows),
        "tiny_degree_spots_total": len(spot_rows),
        "affected_sections_count": sum(r["tiny_degree_spots"] > 0 for r in section_rows),
        "changed_sections_canon_vs_prior": sum(
            r["patch_ari_canon_vs_prior"] < 1.0 - 1e-12 for r in section_rows
        ),
        "baseline_verification": {
            "canonical_lopo_auc": float(disc_canon["summary"]["lopo_auc"]),
            "canonical_lopo_exact_p": float(disc_canon["summary"]["lopo_p"]),
            "canonical_maxT_p": float(disc_canon["summary"]["maxT_p"]),
            "prior_lopo_auc": float(disc_prior["summary"]["lopo_auc"]),
            "prior_lopo_exact_p": float(disc_prior["summary"]["lopo_p"]),
            "prior_maxT_p": float(disc_prior["summary"]["maxT_p"]),
            "state_ari_canon_vs_prior": ari_canon_vs_prior,
        },
        "root_cause_metrics": {
            "min_tiny_degree": float(min(degrees)),
            "median_tiny_degree": float(np.median(degrees)),
            "max_tiny_degree": float(max(degrees)),
            "min_nn1_dist_um": float(min(nn1_um)),
            "median_nn1_dist_um": float(np.median(nn1_um)),
            "max_nn1_dist_um": float(max(nn1_um)),
            "isolated_phys_component_spots": int(sum(r["phys_component_size"] == 1 for r in spot_rows)),
            "max_canon_band_norm_on_tiny": float(max(canon_band_norms)),
            "median_canon_band_norm_on_tiny": float(np.median(canon_band_norms)),
            "max_prior_band_norm_on_tiny": float(max(prior_band_norms)),
            "max_band_blowup_ratio": float(max(blowup_ratios)),
            "median_band_blowup_ratio": float(np.median(blowup_ratios)),
            "max_section_band_rms_ratio": float(
                max(r["band_rms_ratio_canon_over_prior"] for r in section_rows)
            ),
            "max_operator_norm_shift": float(
                max(r["operator_norm_shift_canon_vs_prior"] for r in section_rows)
            ),
        },
        "regularized_laplacian": reg_summaries,
    }

    # Write outputs
    with (OUT / "tiny_degree_spots.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(spot_rows[0].keys()))
        writer.writeheader()
        writer.writerows(spot_rows)

    with (OUT / "section_spectral_diagnostics.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(section_rows[0].keys()))
        writer.writeheader()
        writer.writerows(section_rows)

    (OUT / "graph_stability_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    result = run_diagnostic()
    print(json.dumps(result, indent=2))
