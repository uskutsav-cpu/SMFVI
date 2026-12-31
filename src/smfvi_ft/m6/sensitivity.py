"""Spatial sensitivity to the pre-release treatment of very small graph degrees.

Both versions use identical full-section fits. The current canonical engine
keeps all positive degrees. No sensitivity score is evaluated clinically.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from ..sparse_diffusion import CoupledGraph, build_coupled_graph
from .common import (CACHE, LOCK, METHODS, RESULT, check, dump, fingerprint, records, sha, table)
from .discovery import load_patches
from .smfvi_fast_ops import chebyshev_bandpass_filter, physical_adjacency
from .spatial_data import panel_names
from .spatial_eval import load_section, normalize_energy, patch_data, patches, pca, read_fits
from .states import Discovery, holm


def prior_partition(z, mm, graph):
    """Reproduce the former 1e-12 clipping and self-loops using the legacy graph mode."""
    previous = build_coupled_graph(mm, z, sigma=.15, k=12, absorb_isolates=False)
    isolated = previous.degree == 0
    check(np.array_equal(isolated, graph.degree <= 1e-12), "clipping threshold changed")
    matrix = previous.normalized
    if isolated.any():
        matrix = (matrix+sparse.diags(isolated.astype(float), format="csr")).tocsr()
        matrix.sort_indices()
    previous = CoupledGraph(matrix, previous.degree)
    smooth = previous.heat(z, 2., order=20)
    band = chebyshev_bandpass_filter(previous, z)
    joint = np.c_[normalize_energy(smooth), .4*normalize_energy(band)]
    classes = KMeans(n_clusters=6, n_init=20, random_state=6004).fit_predict(joint)
    return patches(classes, physical_adjacency(mm))[0]


def sensitivity(method):
    sections = [r for r in records(RESULT/"sections.csv") if int(r["included"])]
    genes = np.concatenate(panel_names()[:2])
    _, active = load_patches(sections, method)
    older, details = {}, []
    for row in records(RESULT/"input_manifest.csv"):
        g = row["gsm"]
        x, _ = load_section(row)
        runs = read_fits(x, row, method)[0]
        z = pca(np.hstack([normalize_energy(v) for v in runs]), 16)
        graph = build_coupled_graph(x.mm, z, sigma=.15, k=12)
        tiny = int(((graph.degree > 0) & (graph.degree <= 1e-12)).sum())
        current = active[g]["patch_ids"]
        previous = prior_partition(z, x.mm, graph)
        older[g] = patch_data(previous, x)
        same = np.array_equal(previous, current)
        check(tiny or same, "partition changed without a positive degree below the old cutoff")
        details.append(dict(method=method, gsm=g, n=x.n, tiny_degree=tiny,
                            zero_degree=int((graph.degree == 0).sum()),
                            previous_patches=len(older[g]["counts"]), canonical_patches=len(active[g]["counts"]),
                            identical=int(same), patch_ari=adjusted_rand_score(current, previous),
                            previous_id_sha256=fingerprint(previous.tolist())))
    old = Discovery(sections, older, genes).audit()
    now = Discovery(sections, active, genes).audit()
    b, w = old["weights"], now["weights"]
    overlap = set(w).intersection(b)
    signed = sum(w[g]*b[g] > 0 for g in overlap)
    previous = np.concatenate([old["fit"].assignments[r["gsm"]] for r in sections])
    current = np.concatenate([now["fit"].assignments[r["gsm"]] for r in sections])
    summary = dict(method=method, tiny_degree=sum(d["tiny_degree"] for d in details),
                   different_sections=sum(1-d["identical"] for d in details),
                   state_ari=adjusted_rand_score(previous, current), shared_genes=len(overlap),
                   shared_same_sign=signed, prior_max_shift=old["summary"]["max_shift"],
                   prior_maxT_p=old["summary"]["maxT_p"], prior_lopo_auc=old["summary"]["lopo_auc"],
                   prior_lopo_p=old["summary"]["lopo_p"], canonical_max_shift=now["summary"]["max_shift"],
                   canonical_maxT_p=now["summary"]["maxT_p"], canonical_lopo_auc=now["summary"]["lopo_auc"],
                   canonical_lopo_p=now["summary"]["lopo_p"])
    return summary, details, dict(weights=b, sha256=fingerprint(b))


def compare_graphs():
    frozen = LOCK.exists()
    dest = CACHE/"replay" if frozen else RESULT
    rows, detail, retired = [], [], {}
    for method in METHODS:
        summary, changes, retired[method] = sensitivity(method)
        rows.append(summary)
        detail.extend(changes)
        print("Checked graph sensitivity", method, "changed sections", summary["different_sections"],
              flush=True)
    for endpoint in ("prior_maxT_p", "prior_lopo_p"):
        for r, p in zip(rows, holm([s[endpoint] for s in rows]), strict=True):
            r[endpoint.replace("_p", "_holm")] = p
    table(dest/"graph_sensitivity.csv", rows)
    table(dest/"graph_sections.csv", detail)
    dump(dest/"retired_graph_weights.json",
         dict(status="GSE293065 sensitivity only. Retired before external access. Never apply to other cohorts.",
              cutoff=1e-12, methods=retired))
    if frozen:
        for name in ("graph_sensitivity.csv", "graph_sections.csv", "retired_graph_weights.json"):
            check(sha(Path(dest)/name) == sha(RESULT/name), f"graph replay disagrees for {name}")
