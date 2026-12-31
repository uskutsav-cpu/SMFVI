#!/usr/bin/env python3
"""Measure the coupled operator from 1,000 to 100,000 spots, one fresh process per run."""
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
import gc
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import psutil
import scipy
from scipy import sparse
from scipy.sparse.linalg import expm_multiply
from threadpoolctl import threadpool_info

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smfvi_ft import SMFVI_GF
from smfvi_ft.sparse_diffusion import (
    build_coupled_graph, chebyshev_heat, chebyshev_trace, lazy_power_coefficients, torch_sparse,
)

SIZES = (1000, 2500, 5000, 10000, 25000, 50000, 75000, 100000)
SEEDS = (7, 17, 29, 43, 59)
K, WIDTH, ORDER, TIME = 20, 24, 24, 2.
TRACE_ORDER, PROBES = 64, 32
TIMES = np.array([1., 2., 3., 4., 6., 8., 12., 16., 24.])
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")
MIB = 1024 ** 2


def peak():
    units = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * units / MIB


def fixture(n, seed):
    """Fixed-density, jittered synthetic lattice. All positions enter every operation."""
    rng = np.random.default_rng(seed)
    xy = np.column_stack(np.divmod(np.arange(n), round(np.sqrt(n)))) + rng.uniform(-.1, .1, (n, 2))
    frequency = rng.normal(0, .3, (2, WIDTH))
    x = np.sin(xy @ frequency) + rng.normal(0, .25, (n, WIDTH))
    return xy, x.astype(np.float32)


def no_dense(*args, **kwargs):
    raise AssertionError("Dense graph conversion or eigensolver in the sparse benchmark")


def timed(row, label, fn):
    wall = time.perf_counter()
    cpu = time.process_time()
    result = fn()
    row[label + "_cpu_s"] = time.process_time() - cpu
    row[label + "_wall_s"] = time.perf_counter() - wall
    return result


def check_threads():
    if not all(os.environ.get(v) == "1" for v in THREADS):
        raise RuntimeError("Thread environment drift")
    if (torch.get_num_threads(), torch.get_num_interop_threads()) != (1, 1):
        raise RuntimeError("Torch thread drift")
    pools = threadpool_info()
    if any(q["num_threads"] not in (None, 1) for q in pools):
        raise RuntimeError("Multithreaded runtime detected")
    return {f"{i}_{q['internal_api']}": q["num_threads"] for i, q in enumerate(pools)}


def model_readout(xy, x, coupled):
    """One forward pass over all rows with bounded activations and fixed weights."""
    model = SMFVI_GF(WIDTH, 2, 128, diffusion="chebyshev").eval()
    coords = torch.tensor(xy / np.maximum(xy.max(0), 1.), dtype=torch.float32)
    companion = torch.from_numpy(x)
    neighbors = torch.as_tensor(coupled, dtype=torch.float32)
    total, rows = 0., 0
    with torch.inference_mode():
        for i in range(0, len(xy), 2048):
            q = slice(i, i + 2048)
            y = model(coords[q], companion[q], neighbors[q], neutral_tech=True, sample=False)["mean"]
            total += float(y.double().square().sum())
            rows += len(y)
    if rows != len(x) or not np.isfinite(total) or total <= 0:
        raise RuntimeError("Incomplete model inference")
    return total / (128 * rows)


def adjoint_test(graph, x):
    """Full-graph torch forward and backward on a four-channel slice."""
    s = torch_sparse(graph.normalized, dtype=torch.float64)
    values = torch.tensor(x[:, :4], dtype=torch.float64, requires_grad=True)
    projected = chebyshev_heat(s, values, TIME, order=ORDER)
    # A symmetric linear filter is its own adjoint. Use distinct dual vectors.
    dual = torch.tensor(x[:, 4:8], dtype=torch.float64)
    grad, = torch.autograd.grad((projected * dual).sum(), values)
    expected = graph.heat(dual.numpy(), TIME, order=ORDER, random_walk=False)
    return float(np.max(np.abs(grad.numpy() - expected)))


def exponential_test(graph, x, y):
    """Independent Taylor action on the full graph and all 24 channels.

    Run after the five timed stages, so the validation allocation cannot
    inflate the process high-water mark reported for inference and tracing.
    """
    root = np.sqrt(graph.degree)[:, None]
    a = (-TIME) * graph.laplacian
    reference = expm_multiply(a, root * x, traceA=a.diagonal().sum()) / root
    diff = reference - y
    maximum = float(np.max(np.abs(diff)))
    relative = float(np.linalg.norm(diff) / np.linalg.norm(reference))
    if not max(maximum, relative) < 1e-10:
        raise RuntimeError("Full graph exponential check failed")
    return maximum, relative


def estimate(graph, seed):
    coefficients = lazy_power_coefficients(TIMES, .8, TRACE_ORDER)
    p, se = chebyshev_trace(graph.normalized, coefficients, seed=seed, probes=PROBES)
    if not np.isfinite(p).all() or np.any(p <= 0):
        raise RuntimeError("Invalid return probability estimate")
    ds = -2 * np.gradient(np.log(p), np.log(TIMES))
    return [dict(tau=int(t), return_prob=r, return_se=e, spectral_dim=d)
            for t, r, e, d in zip(TIMES, p, se, ds, strict=True)]


def warmup():
    xy, x = fixture(256, 1)
    g = build_coupled_graph(xy, x, sigma=2.2, k=K)
    y = g.heat(x, TIME, order=ORDER)
    model_readout(xy, x, y)
    adjoint_test(g, x)
    estimate(g, 1)


def worker(n, k, seed):
    if n not in SIZES or k not in (5, 10, K, 40):
        raise ValueError("Outside the M4a benchmark grid")
    torch.manual_seed(0)
    warmup()
    gc.collect()
    counts = check_threads()
    row = dict(spots=n, k=k, seed=seed, width=WIDTH, order=ORDER, heat_time=TIME,
               probes=PROBES, trace_order=TRACE_ORDER, torch_threads=torch.get_num_threads(),
               interop_threads=torch.get_num_interop_threads(), max_pool_threads=max(
                   [1] + [v for v in counts.values() if v is not None]))
    xy, x = fixture(n, seed)
    row["baseline_rss_mib"] = psutil.Process().memory_info().rss / MIB
    row["baseline_hwm_mib"] = peak()
    with (patch.object(sparse.csr_matrix, "toarray", no_dense),
          patch.object(sparse.csr_matrix, "todense", no_dense),
          patch.object(np.linalg, "eigvalsh", no_dense),
          patch.object(np.linalg, "eigh", no_dense),
          patch.object(scipy.linalg, "expm", no_dense)):
        graph = timed(row, "build", lambda: build_coupled_graph(xy, x, sigma=2.2, k=k))
        if (not sparse.isspmatrix_csr(graph.normalized) or graph.normalized.nnz > 2 * n * k + n
                or graph.normalized.shape != (n, n) or np.any(graph.degree <= 0)):
            raise RuntimeError("Graph coverage or sparsity violation")
        row.update(nnz=graph.normalized.nnz, graph_bytes=graph.nbytes,
                   heat_edge_channels=ORDER * WIDTH * graph.normalized.nnz)
        y = timed(row, "heat", lambda: graph.heat(x, TIME, order=ORDER))
        if not np.isfinite(y).all() or y.shape != x.shape:
            raise RuntimeError("Incomplete diffusion")
        row["core_peak_mib"] = peak()
        row["heat_rms"] = float(np.sqrt(np.mean(y ** 2)))
        row["readout_mean_square"] = timed(row, "readout", lambda: model_readout(xy, x, y))
        curves = timed(row, "trace", lambda: estimate(graph, seed))
        row["gradient_max_abs"] = timed(row, "adjoint", lambda: adjoint_test(graph, x))
        if row["gradient_max_abs"] >= 1e-10:
            raise RuntimeError("Adjoint error exceeded tolerance")
        row["peak_rss_mib"] = peak()
        row["oracle_max_abs"], row["oracle_relative_fro"] = timed(
            row, "oracle", lambda: exponential_test(graph, x, y))
        row["validation_peak_mib"] = peak()
    for clock in ("cpu_s", "wall_s"):
        row[f"core_{clock}"] = row[f"build_{clock}"] + row[f"heat_{clock}"]
        row[f"total_{clock}"] = sum(row[f"{key}_{clock}"] for key in
                                    ("build", "heat", "readout", "trace", "adjoint"))
    row["additional_peak_mib"] = row["peak_rss_mib"] - row["baseline_hwm_mib"]
    check_threads()
    return dict(row=row, curves=curves, pools=counts)


def scaling_fit(x, y):
    """Use all measured sizes. Also report ordinary linear fits with intercept."""
    if np.any(np.asarray(y) <= 0):
        raise ValueError("Nonpositive scaling response")
    def fit(a, b):
        beta, intercept = np.polyfit(a, b, 1)
        residual = np.sum((b - intercept - beta * a) ** 2)
        variance = np.sum((b - np.mean(b)) ** 2)
        return float(beta), float(intercept), float(1 - residual / variance) if variance > 0 else 0.
    slope, constant, r2 = fit(x, y)
    beta, _, log_r2 = fit(np.log(x), np.log(y))
    return dict(exponent=beta, log_r2=log_r2, linear_r2=r2, slope=slope, intercept=constant)


def summaries(data):
    import pandas as pd
    labels = ["nnz", "graph_bytes", "heat_edge_channels", "baseline_hwm_mib", "core_peak_mib",
              "peak_rss_mib", "additional_peak_mib", "gradient_max_abs"]
    labels += [f"{phase}_{unit}" for phase in ("build", "heat", "core", "readout", "trace", "adjoint", "total")
               for unit in ("cpu_s", "wall_s")]
    frame = data.groupby(["spots", "k"])
    summary = frame[labels].median()
    for key in ("core_wall_s", "heat_wall_s", "total_wall_s", "core_cpu_s", "peak_rss_mib"):
        for q, suffix in ((.25, "p25"), (.75, "p75")):
            summary[f"{key}_{suffix}"] = frame[key].quantile(q)
    summary["runs"] = frame.size()
    summary = summary.reset_index()
    fits = []
    for axis, subset in (("spots", summary[summary.k == K]), ("k", summary[summary.spots == 25000])):
        for key in labels:
            if key in ("gradient_max_abs", "baseline_hwm_mib") or subset[key].min() <= 0:
                continue
            fits.append(dict(axis=axis, metric=key, points=len(subset),
                             **scaling_fit(subset[axis].to_numpy(), subset[key].to_numpy())))
    return summary, pd.DataFrame(fits)


def metadata(pools):
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return dict(cpu=cpu, system=platform.system(), machine=platform.machine(),
                system_version=platform.mac_ver()[0] or platform.release(),
                ram_bytes=psutil.virtual_memory().total, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
                pools=pools, threads={v: int(os.environ[v]) for v in THREADS},
                seeds=list(SEEDS), sizes=list(SIZES), k=K, width=WIDTH, heat_order=ORDER,
                heat_time=TIME, trace_order=TRACE_ORDER, probes=PROBES, k_sweep_at=25000,
                k_sweep=[5, 10, 20, 40], readout_width=128, batch_size=2048, gradient_width=4,
                validation="scipy.sparse.linalg.expm_multiply", validation_width=WIDTH,
                fixture="2D jittered grid", sigma=2.2, feature_bandwidth="median squared distance",
                input_dtype="float32", operator_dtype="float64", block_edges=32768,
                trace_block_size=8, lazy_rho=.8, trace_times=TIMES.tolist())


def benchmark(folder):
    import pandas as pd
    grid = [(n, K) for n in SIZES] + [(25000, k) for k in (5, 10, 40)]
    rows, curves = [], []
    pools = None
    for seed in SEEDS:
        # Random order for each repeat to avoid confounding size and thermal drift.
        for i in np.random.default_rng(seed).permutation(len(grid)):
            n, k = grid[i]
            command = [sys.executable, "-W", "error", str(Path(__file__).resolve()),
                       "--worker", str(n), str(k), str(seed)]
            child = subprocess.run(command, text=True, capture_output=True, timeout=1200)
            if child.returncode or child.stderr.strip():
                raise RuntimeError(f"Worker {n}, {k}, {seed} failed\n{child.stderr}")
            payload = json.loads(child.stdout)
            row = payload["row"]
            if (row["spots"], row["k"], row["seed"]) != (n, k, seed):
                raise RuntimeError("Worker key mismatch")
            if pools is not None and pools != payload["pools"]:
                raise RuntimeError("Numerical runtime drift")
            pools = payload["pools"]
            row["execution_order"] = len(rows) + 1
            rows.append(row)
            curves.extend(dict(spots=n, k=k, seed=seed, **entry) for entry in payload["curves"])
            print(f"{len(rows)}/{len(grid)*len(SEEDS)}  {n:6}  k={k:2}  seed={seed}  "
                  f"heat {row['heat_wall_s']:.4f}s  total {row['total_wall_s']:.3f}s  "
                  f"peak {row['peak_rss_mib']:.1f} MiB", flush=True)
    folder.mkdir(exist_ok=True, parents=True)
    data = pd.DataFrame(rows).sort_values(["spots", "k", "seed"])
    def save(name, frame):
        if not np.isfinite(frame.select_dtypes("number")).all().all():
            raise RuntimeError("Nonfinite scaling measurement")
        frame.to_csv(folder / f"{name}.csv", index=False)

    save("scaling_runs", data)
    save("scaling_returns", pd.DataFrame(curves).sort_values(["spots", "k", "seed", "tau"]))
    (folder / "environment.json").write_text(json.dumps(metadata(pools), indent=2, allow_nan=False) + "\n")
    summary, fits = summaries(data)
    save("scaling_summary", summary)
    save("scaling_fits", fits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, nargs=3, metavar=("N", "K", "SEED"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/m4a")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(*args.worker), allow_nan=False))
    else:
        benchmark(args.output)


if __name__ == "__main__":
    main()
