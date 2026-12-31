"""One M4b trial. Launch via m4b_atlas_scaling_benchmark.py for the external watchdog."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import os
import random
import resource
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

from m4b_atlas_scaling_benchmark import (
    CAP,
    ENVIRONMENTS,
    GF,
    HSIC,
    ORIGINAL,
    ROOT,
    SEED,
    THREADS,
    dense_requirement,
    single_thread_env,
)

single_thread_env()
if __name__ == "__main__":
    os.nice(10)
    # Darwin aliases RLIMIT_RSS to RLIMIT_AS and rejects attempts to set
    # it here. The parent enforces the live RSS cap on every platform.
    if sys.platform != "darwin" and hasattr(resource, "RLIMIT_RSS"):
        _, hard = resource.getrlimit(resource.RLIMIT_RSS)
        limit = CAP if hard == resource.RLIM_INFINITY else min(CAP, hard)
        resource.setrlimit(resource.RLIMIT_RSS, (limit, limit))

sys.path.insert(0, str(ROOT / "src"))
import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import anndata as ad
import numpy as np
import psutil
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_info, threadpool_limits

PITCH = 12.0  # microns


def atlas(n):
    """Four sections with smooth regions, compact islands and annular micro-niches.

    Sample Poisson counts in row blocks. No dense N by 500 allocation is needed
    for data generation. Each method receives byte-identical CSR observations.
    """
    rng = np.random.default_rng(np.random.SeedSequence([SEED, n]))
    batch = np.repeat(np.arange(4, dtype=np.int32), n // 4)
    side = int(np.ceil(np.sqrt(n // 4)))
    row, col = np.divmod(np.arange(n) % (n // 4), side)
    # A smooth warp changes local density without changing the nominal pitch.
    x = col + 0.11 * side * np.sin(np.pi * col / side)
    y = row + 0.09 * side * np.sin(2 * np.pi * row / side)
    local = np.column_stack([x, y]) + rng.normal(0, 0.095, size=(n, 2))
    xy = local + (side + 9) * np.column_stack([batch % 2, batch // 2])
    xy = (xy * PITCH).astype(np.float32)
    u, v = (local / side).T
    distances = np.linalg.norm((local + 10) % 20 - 10, axis=1)
    island = np.exp(-0.5 * (distances / 2.4) ** 2)
    ring = np.exp(-0.5 * ((distances - 6.1) / 1.0) ** 2)
    programs = np.column_stack(
        [
            np.tanh(6 * (u - 0.45)),
            np.cos(np.pi * (u + v)),
            np.sin(2 * np.pi * v),
            island,
            ring,
            island - ring,
        ]
    ).astype(np.float32)
    loadings = rng.normal(0, 0.24, (6, 532)).astype(np.float32)
    loadings[3, :32] += 1.9
    loadings[4, 32:64] += 1.9
    loadings[3, 500:508] += 1.5
    loadings[4, 508:516] += 1.5
    intercept = rng.normal(-2.65, 0.72, 532).astype(np.float32)
    intercept[500:] += 3.0
    shifts = rng.normal(0, 0.22, (4, 532)).astype(np.float32)
    depth = rng.normal(0, 0.42, (n, 1)).astype(np.float32)
    parts = []
    proteins = np.empty((n, 32), np.float32)
    for start in range(0, n, 2048):
        ix = slice(start, start + 2048)
        rate = programs[ix] @ loadings + intercept + shifts[batch[ix]] + depth[ix]
        counts = rng.poisson(np.exp(rate)).astype(np.float32)
        parts.append(sparse.csr_matrix(counts[:, :500]))
        proteins[ix] = counts[:, 500:]
    data = ad.AnnData(sparse.vstack(parts, format="csr"))
    data.obs["batch"] = batch
    data.obsm["spatial"] = xy
    data.obsm["protein"] = proteins
    return data


def fingerprint(data):
    h = hashlib.sha256()
    for item in (
        data.X.indptr,
        data.X.indices,
        data.X.data,
        data.obsm["protein"],
        data.obsm["spatial"],
        data.obs["batch"].to_numpy(),
    ):
        h.update(np.ascontiguousarray(item))
    return h.hexdigest()


def landmarks(coords, embedding):
    from ripser import ripser

    from smfvi_ft.spatial_topology import compute_coupled_distance_matrix

    # In 2D, estimated density is proportional to 1 / r_16**2. Sampling
    # equal counts from rank octiles handles skew, ties and isolated spots.
    radii = cKDTree(coords).query(coords, k=[17], workers=1)[0].ravel()
    strata = np.array_split(np.argsort(radii, kind="stable"), 8)
    rng = np.random.default_rng(SEED + 3)
    selected = np.concatenate([rng.choice(group, 64, replace=False) for group in strata])
    assert len(np.unique(selected)) == 512
    xy, z = coords[selected], embedding[selected]
    sigma = float(np.median(pdist(xy)))
    delta = float(np.median(pdist(z)))
    assert min(sigma, delta) > 0
    metric = compute_coupled_distance_matrix(
        xy, z, sigma=sigma, delta=delta, diffuse_features_at_sigma=False
    )
    diagrams = ripser(metric, distance_matrix=True, maxdim=1)["dgms"]
    assert len(diagrams) == 2 and len(diagrams[0]) == 512
    out = {
        "landmarks": 512,
        "strata": 8,
        "per_stratum": 64,
        "neighbors": 16,
        "sigma_um": sigma,
        "delta": delta,
        "index_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
    }
    for dim, bars in enumerate(diagrams):
        finite = bars[np.isfinite(bars[:, 1])]
        lengths = finite[:, 1] - finite[:, 0]
        assert np.isfinite(lengths).all() and (lengths > 0).all() and len(lengths)
        out[f"h{dim}_finite"] = len(finite)
        out[f"h{dim}_max_lifetime"] = float(lengths.max())
        out[f"h{dim}_total_persistence"] = float(lengths.sum(dtype=np.float64))
    return out


def run_gf(data, folder):
    from smfvi_gf import fit_anndata

    fit_anndata(
        data, batch_key="batch", aux_key="protein", epochs=20, seed=SEED, store_reconstructed=True
    )
    meta = data.uns["smfvi_gf"]
    z = data.obsm["X_smfvi_gf"]
    start = time.monotonic()
    ph = landmarks(data.obsm["spatial"], z)
    phases = {**meta["phase_seconds"], "landmark_ph": time.monotonic() - start}
    if len(data) == 5000:
        np.savez(
            folder / "hsic.npz",
            latent=data.obsm["X_smfvi_gf_bio"],
            labels=data.obs["batch"].to_numpy(),
        )
    t = meta["training"]
    assert t["spot_visits"] == 20 * len(data) and t["min_visits"] == t["max_visits"] == 20
    assert t["rff_hsic_steps"] > 0 and meta["c1_status"] == "active"
    assert meta["c2nl_rows"] == len(data) and meta["c2nl_max_abs_error"] < 1e-5
    assert meta["max_abs_technical_effect"] > 0
    assert np.isfinite(data.layers["smfvi_gf_reconstructed"]).all()
    return z, {
        "phase_seconds": phases,
        "training": t,
        "hyperparams": meta["hyperparams"],
        "c1": meta["c1"],
        "delta_id": meta["delta_id"],
        "ph": ph,
        "c2nl_rows": meta["c2nl_rows"],
        "c2nl_max_abs_error": meta["c2nl_max_abs_error"],
        "max_abs_technical_effect": meta["max_abs_technical_effect"],
    }


def compare_hsic(folder):
    """Separate worker so the dense oracle cannot inflate the 5k GF memory result."""
    from smfvi_ft.gauge_theory import hsic_rbf
    from smfvi_gf._engine import RFFHSIC, Settings

    ix = np.random.default_rng(SEED).permutation(5000)
    with np.load(folder / "hsic.npz", allow_pickle=False) as saved:
        x = torch.from_numpy(saved["latent"][ix])
        labels = torch.from_numpy(saved["labels"][ix]).long()
    y = torch.eye(4)[labels]
    sigma_x = float((x - x.roll(1, 0)).square().sum(1).median().clamp_min(1e-4).sqrt())
    sigma_y = 2**0.5
    exact = float(hsic_rbf(x, y, sigma_x=sigma_x, sigma_y=sigma_y))
    features = Settings().rff_features
    estimates = []
    for i in range(16):
        rff = RFFHSIC(x.shape[1], y.shape[1], features, SEED + 1 + i)
        estimates.append(float(rff(x, y, sigma_x=sigma_x, sigma_y=sigma_y)))
    error = abs(estimates[0] - exact)
    assert error < 0.02 and np.isfinite(estimates).all()
    return {
        "n": 5000,
        "sigma_x": sigma_x,
        "sigma_y": sigma_y,
        "features": features,
        "exact": exact,
        "training_seed": SEED + 1,
        "rff": estimates[0],
        "absolute_error": error,
        "tolerance": 0.02,
        "draws": len(estimates),
        "mean": float(np.mean(estimates)),
        "sd": float(np.std(estimates)),
    }


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def official(method):
    """Verify the imported class and M2 adapter before any fit or allocation guard."""
    from smfvi_ft.m2.audit import verify_package

    registry = json.loads((ROOT / "baselines_registry.json").read_text())["records"]
    rec = next(r for r in registry if r["baseline_id"] == method)
    smoke = json.loads((ROOT / "results/m2/smoke_receipts.json").read_text())[method]
    installed = json.loads((ROOT / "results/m2/installations.json").read_text())
    base = Path(sys.prefix).resolve()
    assert base.name == ENVIRONMENTS[method]
    assert sha(base.parent / "source_receipt.json") == rec["environment_sha256"]
    mod, symbol = rec["implementation"].rsplit(".", 1)
    cls = getattr(importlib.import_module(mod), symbol)
    source = Path(inspect.getfile(cls)).resolve()
    assert source.is_relative_to(base) and sha(source) == rec["implementation_sha256"]
    adapter = Path(rec["source_file"])
    fit = getattr(
        importlib.import_module(".".join(adapter.with_suffix("").parts[1:])), rec["symbol_name"]
    )
    assert sha(inspect.getfile(fit)) == rec["adapter_sha256"]
    versions = {k: version(k) for k in smoke["versions"]}
    assert versions == smoke["versions"]
    site = base / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    if method in ("MEFISTO", "scVI"):
        package = "mofapy2" if method == "MEFISTO" else "scvi-tools"
        wheel = verify_package(site, package, versions[package])
        assert wheel in installed["distributions"]
    for file, (_, digest) in installed["original_runtime_sha256"].items():
        env, name = file.split("/", 1)
        if env == base.name:
            assert sha(site / rec["official_package_name"] / name) == digest
        elif env == "scatter" and method == "SpaMosaic":
            assert sha(site / "m2_scatter" / name) == digest
    if method == "SpaMosaic":
        from smfvi_ft.m2.neighbors import check_neighbors

        assert check_neighbors() == rec["neighbor_search"]["probe_sha256"]
    keys = (
        "implementation",
        "version_or_commit",
        "environment_sha256",
        "adapter_sha256",
        "implementation_sha256",
        "parameters",
    )
    return fit, dict(
        **{k: rec[k] for k in keys},
        versions=versions,
        verified=True,
        runner="M2 configuration + sparse RNA" if method == "scVI" else "M2 joint adapter",
    )


def log_counts(x):
    a = x.toarray() if sparse.issparse(x) else x.copy()
    a *= 1e4 / np.maximum(1, a.sum(1, keepdims=True))
    np.log1p(a, out=a)
    return a


def run_official(data, method, fit, params):
    if method == "scVI":
        # These are proteins, not a second RNA panel. Fit SCVI to the 500
        # RNA genes in CSR with M2's public CPU training configuration.
        from scvi.model import SCVI

        from smfvi_ft.m2.variational import configure, training

        configure(SEED)
        data.obs["batch"] = data.obs["batch"].astype(str)
        SCVI.setup_anndata(data, batch_key="batch")
        model = SCVI(
            data, n_latent=params["latent"], n_hidden=params["hidden"], gene_likelihood="nb"
        )
        model.train(**training(params, len(data)), plan_kwargs={"n_epochs_kl_warmup": 20})
        return model.get_latent_representation()
    from smfvi_ft.m2.protocol import standardize

    aux = standardize(log_counts(data.obsm["protein"]), len(data))[0]
    x = SimpleNamespace(
        n=len(data),
        q=0,
        joint=True,
        target=log_counts(data.X),
        views=(aux,),
        mm=data.obsm["spatial"] / 1000,
        batch=data.obs["batch"].to_numpy(),
    )
    _, z, _ = fit(x, params, SEED)
    return z


def run_legacy(data, train_original):
    """Phase 4 PoE using a dense realization of the historical Chebyshev-radius ring."""
    from smfvi_ft.m2.protocol import standardize

    xy = data.obsm["spatial"]
    # A dense reference for the requested quadratic stress test. The neural
    # network alone does not require this layout. The usual ring can be sparse.
    distance = cdist(xy, xy, "chebyshev")
    ring = (distance <= 1.001 * PITCH).astype(np.float64)
    np.fill_diagonal(ring, 0)
    companion = data.obsm["protein"]
    adjacent = (ring @ companion).astype(np.float32)
    del ring, distance
    n = len(data)
    y, mu, sd = standardize(log_counts(data.X), n)
    rows = np.arange(n)
    inputs = {
        "tr_idx": rows,
        "va_idx": rows,
        "y_tr": y,
        "y_mu": mu,
        "y_sd": sd,
        "coord_all": (xy - xy.min(0)) / np.ptp(xy, axis=0),
        "mf_all": standardize(log_counts(companion), n)[0],
        "mn_all": standardize(log_counts(adjacent), n)[0],
        "tech_all": np.eye(4, dtype=np.float32)[data.obs["batch"].to_numpy()],
    }
    _, z = train_original(inputs, SEED, epochs=20)
    return z


def check_threads():
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    assert all(os.environ[k] == "1" for k in THREADS)
    assert all(p["num_threads"] in (None, 1) for p in threadpool_info())


def trial(method, n, folder, record):
    if method == HSIC:
        record.update(hsic=compare_hsic(folder), status="completed")
        return
    if method == GF:
        importlib.import_module("ripser")
        importlib.import_module("smfvi_ft.spatial_topology")

        import smfvi_gf
        from smfvi_ft import SMFVI_GF

        assert smfvi_gf.SMFVI_GF is SMFVI_GF
        provenance = {
            "implementation": "smfvi_ft.SMFVI_GF",
            "version": smfvi_gf.__version__,
            "ripser": version("ripser"),
            "engine_sha256": sha(inspect.getfile(SMFVI_GF)),
        }
    elif method == ORIGINAL:
        sys.path.insert(0, str(ROOT / "scripts"))
        from phase4_real_multiomics_benchmark import train_original_smfvi

        provenance = {
            "implementation": "Phase 4 OriginalSMFVIPaired + dense spatial ring",
            "source_sha256": sha(inspect.getfile(train_original_smfvi)),
            "epochs": 20,
        }
    else:
        fit, provenance = official(method)
    record["provenance"] = provenance
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    check_threads()
    record["stage"] = "fixture"
    save(folder, record)
    before = time.monotonic()
    data = atlas(n)
    record.update(
        fixture_sec=time.monotonic() - before,
        input_sha256=fingerprint(data),
        nnz=int(data.X.nnz),
        stage="fit",
        started=time.monotonic(),
    )
    save(folder, record)
    required, reason = dense_requirement(method, n)
    if required > CAP:
        record.update(
            status="oom_guard", guard="preflight", reason=reason, required_gib=required / 2**30
        )
        return
    if method == GF:
        z, details = run_gf(data, folder)
        record.update(details)
        # The four contiguous stages exclude validation and saving the 5k oracle input.
        record["wall_clock_sec"] = sum(details["phase_seconds"].values())
    else:
        if method == ORIGINAL:
            z = run_legacy(data, train_original_smfvi)
        else:
            z = run_official(data, method, fit, provenance["parameters"])
        record["wall_clock_sec"] = time.monotonic() - record["started"]
    z = np.asarray(z)
    assert z.ndim == 2 and z.shape[0] == n and z.shape[1] and np.isfinite(z).all()
    assert np.ptp(z, axis=0).max() > 0
    check_threads()
    record.update(
        status="completed",
        stage="finished",
        embedding_shape=list(z.shape),
        embedding_sha256=hashlib.sha256(z.tobytes()).hexdigest(),
    )


def save(folder, record):
    record["ru_maxrss_self"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    record["rss_self_bytes"] = psutil.Process().memory_info().rss
    tmp = folder / "state.tmp"
    tmp.write_text(json.dumps(record, allow_nan=False))
    tmp.replace(folder / "state.json")


def main(method, n, folder):
    record = {
        "nice": os.getpriority(os.PRIO_PROCESS, 0),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "stage": "startup",
    }
    try:
        assert record["nice"] >= 10
        with threadpool_limits(limits=1):
            trial(method, n, folder, record)
    except MemoryError as exc:
        record.update(status="oom_guard", guard="allocation", reason=str(exc)[:300])
    except Exception as exc:  # noqa: BLE001 - isolate and report third-party worker failures
        traceback.print_exc()
        record.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
    finally:
        if "started" in record:
            record.setdefault("wall_clock_sec", time.monotonic() - record["started"])
        save(folder, record)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
