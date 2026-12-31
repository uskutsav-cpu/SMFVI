#!/usr/bin/env python3
"""Dense checks on small graphs and an optional independent 100,000-spot walk."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import expm
from scipy.sparse.linalg import expm_multiply
from scipy.spatial import KDTree, cKDTree
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smfvi_ft.m2.data import mux_input
from smfvi_ft.m2.protocol import require
from smfvi_ft.model_smfvi_gf import SMFVI_GF
from smfvi_ft.sparse_diffusion import (
    build_coupled_graph, chebyshev_heat, chebyshev_trace, coupled_transition,
    heat_coefficients, lazy_power_coefficients, torch_sparse,
)
from smfvi_ft.spatial_topology import coupled_spectral_dimension

TAUS = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24])
TIMES = (0.125, 0.5, 1., 2., 4., 8.)
ORDERS = (2, 4, 8, 12, 16, 20, 24, 32)
K = 16


def examples():
    """Jittered grid, irregular, disconnected and real measured histone inputs."""
    for seed, count in ((7, 64), (17, 128), (29, 256), (43, 512)):
        rng = np.random.default_rng(seed)
        ids = np.arange(count)
        xy = np.column_stack(np.divmod(ids, int(np.sqrt(count)))) + rng.normal(0, .08, (count, 2))
        label = "grid"
        if seed == 17:
            label = "irregular"
            xy = rng.uniform(0, 12, size=(count, 2))
        if seed == 29:
            label = "two islands"
            xy[ids >= count // 2, 0] += 100.
        signal = rng.normal(size=(count, 8)) + np.sin(.4 * xy[:, :1])
        yield label, seed, xy, signal, 2.2, 4.
    a = mux_input()
    cells = np.flatnonzero(a["ok"])
    pick = cells[np.argsort(np.linalg.norm(a["xy"][cells] - [25, 25], axis=1), kind="stable")[:180]]
    # Only observed companions enter the graph. No target selection or scoring.
    observed = []
    for mark in ("H3K4me3", "H3K27me3"):
        bins = a[mark + "_bins"][pick].astype(float)
        depth = a[mark + "_depth"][pick, None].astype(float)
        z = np.log1p(bins * (1e4 / np.maximum(depth, 1.)))
        _, _, v = np.linalg.svd(z - z.mean(0), full_matrices=False)
        m = (z - z.mean(0)) @ v[:4].T
        observed.append(m / np.maximum(m.std(0), 1e-6))
    yield "E13 histone", 59, a["xy"][pick].astype(float), np.hstack(observed), 2., 4.


def dense_oracle(xy, x, sigma, delta):
    """Independent full distance kernels. Share only k-NN tie breaking with the engine."""
    n = len(xy)
    require(1 < n <= 512, "Dense check is size-limited")
    space = cdist(xy, xy, "sqeuclidean")
    feature = cdist(x, x, "sqeuclidean")
    row = np.arange(n)[:, None]
    index = cKDTree(xy).query(xy, k=K + 1, workers=1)[1][:, 1:]
    np.testing.assert_allclose(np.sort(space[row, index], 1), np.sort(space, 1)[:, 1:K + 1], atol=1e-12)
    weights = np.exp(-space / (2 * sigma**2) - feature / (2 * delta**2))
    directed = np.zeros_like(weights)
    directed[row, index] = weights[row, index]
    transition = directed / directed.sum(1, keepdims=True)
    symmetric = (directed + directed.T) / 2
    degree = symmetric.sum(1)
    normalized = symmetric / np.sqrt(degree[:, None] * degree[None, :])
    return transition, normalized, degree


def maximum(a, b):
    return float(np.max(np.abs(a - b)))


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-14))


def walk_generator(xy, x, k, sigma):
    """Build P-I by direct row normalization, independently of the symmetric solver.

    The continuous jittered fixture has no ties or isolated rows. Evaluate
    distances from the raw rows and bound the temporary feature differences.
    """
    n = len(x)
    _, index = KDTree(xy).query(xy, k=k + 1, workers=1)
    require(np.array_equal(index[:, 0], np.arange(n)), "Unexpected self-neighbor order")
    index = index[:, 1:]
    spatial = np.empty((n, k))
    feature = np.empty_like(spatial)
    for start in range(0, n, 1024):
        r = slice(start, start + 1024)
        for values, distances in ((xy, spatial), (x, feature)):
            diff = values[index[r]] - values[r, None]
            distances[r] = np.einsum("ijk,ijk->ij", diff, diff)
    weights = np.exp(-.5 * (spatial / sigma**2 + feature / max(np.median(feature), 1e-4)))
    directed = sparse.coo_matrix((weights.ravel(), (np.repeat(np.arange(n), k), index.ravel())),
                                 shape=(n, n)).tocsr()
    w = .5 * (directed + directed.T)
    degree = w @ np.ones(n)
    require(np.all(degree > 0), "Isolated spot in the full-size reference")
    p = sparse.diags(1. / degree) @ w
    require(maximum(p @ np.ones(n), 1.) < 1e-12, "Walk row sum drift")
    return p - sparse.eye(n, format="csr"), degree / degree.sum()


def full_heat():
    """Compare the public API and random-walk heat to a sparse Taylor action."""
    from m4a_scaling import K as neighbors, check_threads, fixture, no_dense
    check_threads()
    n, seed, sigma, order = 100_000, 7, 2.2, 32
    xy, signal = fixture(n, seed)
    x = signal.astype(np.float64)
    torch.manual_seed(seed)
    model = SMFVI_GF(x.shape[1], 2, 128, diffusion="chebyshev").eval()
    rows = []
    with (patch.object(sparse.csr_matrix, "toarray", no_dense),
          patch.object(sparse.csr_matrix, "todense", no_dense)):
        generator, mass = walk_generator(xy, x, neighbors, sigma)
        graph = build_coupled_graph(xy, x, sigma=sigma, k=neighbors)
        for t in TIMES:
            # P has no self-loops, so the generator has trace -n.
            ref = expm_multiply(t * generator, x, traceA=-t * n)
            y = graph.heat(x, t, order=order)
            api = model.coupled_features(xy, x, k=neighbors, sigma=sigma, time=t, order=order)
            require(api.dtype == np.float32 and api.shape == ref.shape == x.shape, "API shape drift")
            np.testing.assert_array_equal(api, y.astype(np.float32))
            errors = dict(walk_max_abs=maximum(y, ref), walk_relative_fro=relative(y, ref),
                          stationary_mean_max_abs=maximum(mass @ y, mass @ x),
                          constant_max_abs=maximum(graph.heat(np.ones(n), t, order=order), 1.))
            require(all(value < 1e-10 for value in errors.values()), f"Full heat drift {errors}")
            api_error = maximum(api, ref)
            require(api_error < 1e-6, f"Float32 expert drift {api_error}")
            rows.append(dict(seed=seed, spots=n, k=neighbors, width=x.shape[1], sigma=sigma,
                             order=order, time=t, **errors, api_max_abs=api_error))
            print(f"{n:,} spots, t = {t:g} verified", flush=True)
    check_threads()
    return rows


def check_heat(label, seed, xy, x, sigma, delta):
    p, s, degree = dense_oracle(xy, x, sigma, delta)
    graph = build_coupled_graph(xy, x, sigma=sigma, delta=delta, k=K)
    transition = coupled_transition(xy, x, sigma=sigma, delta=delta, k=K)
    adjacency_error = maximum(graph.normalized.toarray(), s)
    step_error = maximum(transition @ x, p @ x)
    lap = np.eye(len(s)) - s
    eigenvalues = np.linalg.eigvalsh(lap)
    require(eigenvalues.min() >= -1e-12 and eigenvalues.max() <= 2 + 1e-12, "Invalid spectrum")
    operator = torch_sparse(graph.normalized, dtype=torch.float64)
    rng = np.random.default_rng(seed)
    dual = rng.normal(size=x.shape)
    torch.manual_seed(seed)
    network = SMFVI_GF(x.shape[1], 0, 8, diffusion="chebyshev").eval()
    coord = torch.tensor((xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1.), dtype=torch.float32)
    focal = torch.tensor(x, dtype=torch.float32)
    rows, convergence = [], []
    for t in TIMES:
        kernel = expm(-t * lap)
        reference = kernel @ x
        output = graph.heat(x, t, order=32, random_walk=False)
        rw = (kernel @ (np.sqrt(degree[:, None]) * x)) / np.sqrt(degree[:, None])
        rw_result = graph.heat(x, t, order=32)
        tensor = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        y = chebyshev_heat(operator, tensor, t, order=32)
        grad, = torch.autograd.grad((y * torch.from_numpy(dual)).sum(), tensor)
        # Independently evaluate the actual coupled-expert and paired decoder route.
        actual = network.coupled_features(xy, x, sigma=sigma, delta=delta, k=K, time=t, order=32)
        with torch.no_grad():
            full = network(coord, focal, torch.tensor(rw, dtype=torch.float32), sample=False)
            fast = network(coord, focal, torch.from_numpy(actual), sample=False)
        meta = dict(graph=label, seed=seed, spots=len(x), k=K, sigma=sigma, delta=delta, time=t)
        row = dict(**meta, order=32, adjacency_max_abs=adjacency_error, one_step_max_abs=step_error,
                   heat_relative_fro=relative(output, reference), heat_max_abs=maximum(output, reference),
                   walk_max_abs=maximum(rw_result, rw),
                   constant_max_abs=maximum(graph.heat(np.ones(len(x)), t, order=32), 1.),
                   torch_max_abs=maximum(y.detach().numpy(), reference),
                   gradient_max_abs=maximum(grad.numpy(), kernel.T @ dual),
                   decoder_max_abs=maximum(full["mean"].numpy(), fast["mean"].numpy()))
        for name, value in row.items():
            if name.endswith(("_abs", "_fro")):
                require(value < (1e-6 if name == "decoder_max_abs" else 1e-10), f"{name} drift {value}")
        rows.append(row)
        for order in ORDERS:
            approx = graph.heat(x, t, order=order, random_walk=False)
            # Nonnegative Bessel coefficients sum to one. Clamping at zero
            # accounts for last-bit roundoff in the finite coefficient sum.
            tail = max(0., 1 - heat_coefficients(t, order).sum())
            error = relative(approx, reference)
            # The operator bound multiplies ||input||, not ||filtered input||.
            input_relative = np.linalg.norm(approx - reference) / np.linalg.norm(x)
            require(input_relative <= tail + 1e-12, "Chebyshev heat tail exceeded")
            convergence.append(dict(**meta, order=order, relative_fro=error,
                                    input_relative=input_relative, coefficient_tail=tail))
    return rows, convergence, graph, s


def check_spectrum(label, seed, xy, x, sigma, delta, graph, s):
    """Separate polynomial error from finite-probe error for the clipped walk."""
    eig = np.linalg.eigvalsh(s)
    results = []
    for rho in (0.5, 0.8):
        ref = np.mean(np.clip(1 - rho + rho * eig, 0., 1.) ** TAUS[:, None], axis=1)
        dimension = -2 * np.gradient(np.log(ref), np.log(TAUS))
        dense = coupled_spectral_dimension(xy, x, sigma=sigma, delta=delta, lazy_rho=rho,
                                           k_neighbors=K, tau_values=TAUS, backend="dense")
        np.testing.assert_allclose(dense["spectral_dim"], dimension, rtol=0, atol=1e-10)
        coeff = lazy_power_coefficients(TAUS, rho, 64)
        # A complete basis has zero sampling error, even on irregular graphs.
        poly, _ = chebyshev_trace(graph.normalized, coeff, probes=None, block_size=32)
        poly_ds = -2 * np.gradient(np.log(poly), np.log(TAUS))
        direct = np.polynomial.chebyshev.chebval(eig, coeff.T).mean(axis=1)
        require(maximum(poly, direct) < 1e-11, "Trace recurrence drift")
        if rho == 0.5:  # no clipping, exact polynomial through tau = 24
            require(maximum(poly_ds, dimension) < 1e-10, "Unclipped spectral dimension drift")
        estimate = coupled_spectral_dimension(xy, x, sigma=sigma, delta=delta,
                                              lazy_rho=rho, k_neighbors=K, tau_values=TAUS,
                                              backend="chebyshev", probes=32, seed=seed)
        for i, tau in enumerate(TAUS):
            results.append(dict(graph=label, spots=len(x), seed=seed, rho=rho, tau=tau,
                                order=64, probes=32, exact_return=ref[i], polynomial_return=poly[i],
                                recurrence_abs=abs(poly[i] - direct[i]),
                                estimated_return=estimate["return_prob"][i],
                                return_se=estimate["return_se"][i], exact_ds=dimension[i],
                                polynomial_ds=poly_ds[i], estimated_ds=estimate["spectral_dim"][i]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/m4a")
    parser.add_argument("--full-size", action="store_true",
                        help="Also check all 24 channels on an independent 100,000-spot walk.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    heat, errors, curves = [], [], []
    for example in examples():
        result, convergence, graph, normalized = check_heat(*example)
        heat.extend(result)
        errors.extend(convergence)
        curves.extend(check_spectrum(*example, graph, normalized))
        print(example[0], len(example[2]), "verified", flush=True)
    tables = {"equivalence": heat, "convergence": errors, "spectral_accuracy": curves}
    if args.full_size:
        tables["full_heat"] = full_heat()
    for name, rows in tables.items():
        df = pd.DataFrame(rows)
        require(np.isfinite(df.select_dtypes("number")).all().all(), "Non-finite equivalence score")
        df.to_csv(args.output / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
