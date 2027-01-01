#!/usr/bin/env python3
"""Bounded, aggregate-only release audits. See docs/RELEASE_PROTOCOL.md.

Use --mode xenium with --atlas /path/to/full_smfvi_81, then --mode protein
with --input /path/to/m2_input. Run from this checkout after installing the
[dev] dependencies. Each job uses one separate supervised worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from m4b_atlas_scaling_benchmark import GF, THREADS, single_thread_env, supervise

single_thread_env()
SEED = 17
XENIUM = ("xenium_breast", "xeniumMT_breast")
CITE = ("humanskin", "humanspleen", "humanthymus", "humantonsil")
PER_SECTION = 125_000
DRAWS = 199


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Unexpected digest for {path.name}")


def initialize():
    global torch, gf, ad, np, sparse, cKDTree, PCA, threadpool_info, threadpool_limits
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)

    import smfvi_gf as gf
    import anndata as ad
    import numpy as np
    from scipy import sparse
    from scipy.spatial import cKDTree
    from sklearn.decomposition import PCA
    from threadpoolctl import threadpool_info, threadpool_limits


def digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(a)
    return h.hexdigest()


def audit_fit(data, *, multiple):
    """No auxiliary matrix or protein layer can be supplied to the field."""
    if set(data.obsm) != {"spatial"} or data.layers or data.raw is not None:
        raise ValueError("Expected RNA and coordinates only")
    if list(data.obs) != (["section"] if multiple else []):
        raise ValueError("Unexpected side information")
    fit_digest = digest(
        data.X.data, data.X.indptr, data.X.indices, data.obsm["spatial"]
    )
    gf.fit_anndata(
        data, batch_key="section" if multiple else None, epochs=20, seed=SEED
    )
    info = data.uns["smfvi_gf"]
    audit = gf.audit_gauge_identifiability(data)
    train = info["training"]
    latent = data.obsm["X_smfvi_gf"]
    reconstruction = data.layers["smfvi_gf_reconstructed"]
    n = data.n_obs
    checks = dict(
        finite=all(
            bool(np.isfinite(x).all())
            for x in [latent, data.obsm["X_smfvi_gf_bio"], reconstruction]
        ),
        shape=latent.shape == (n, 16) and reconstruction.shape == data.shape,
        full_coverage=train["spot_visits"] == 20 * n
        and train["min_visits"] == train["max_visits"] == 20,
        c2nl=audit["c2nl_rows"] == n and audit["c2nl_max_abs_error"] < 1e-5,
        levels=info["reference_levels"] == (2 if multiple else 1),
        technical=info["max_abs_technical_effect"] > 0
        if multiple
        else info["max_abs_technical_effect"] == 0,
        rna_only=info["hyperparams"]["companion"] == "primary",
    )
    return dict(
        n=n,
        genes=data.n_vars,
        input_sha256=fit_digest,
        embedding_sha256=digest(latent),
        checks=checks,
        passed=all(checks.values()),
        **info,
    )


def xenium(path):
    manifest = json.loads((ROOT / "results/m5/input_manifest.json").read_text())[
        "cross_platform"
    ]
    rng = np.random.default_rng(SEED)
    sections = []
    for key in XENIUM:
        for file, expected in manifest[key]["sha256"].items():
            verify(path / key / file, expected)
    for key in XENIUM:
        folder = path / key
        with np.load(folder / "arrays.npz", allow_pickle=False) as z:
            genes = z["feature_names"].astype(str)
            observed = z["feature_observed"]
            xy = z["coordinates"]
            if len(set(genes)) != len(genes) or not observed.all():
                raise ValueError("Ambiguous or unmeasured genes in the native cache")
            index = np.sort(rng.choice(len(xy), PER_SECTION, replace=False))
            ids = z["observation_ids"][index]
        counts = sparse.load_npz(folder / "counts.npz").tocsr()
        if counts.shape != (len(xy), len(genes)):
            raise ValueError("Mismatched native matrix")
        part = counts[index].astype(np.float32)
        local = xy[index].astype(np.float64)
        local -= local.min(0)
        sections.append(
            (
                genes,
                part,
                local,
                dict(
                    section=key,
                    source_doi=manifest[key]["source_doi"],
                    sha256=manifest[key]["sha256"],
                    native_rows=len(xy),
                    selected=len(index),
                    selected_sha256=digest(index, ids),
                    native_genes=len(genes),
                ),
            )
        )
        del counts, xy
    shared = np.intersect1d(sections[0][0], sections[1][0])
    if not len(shared):
        raise ValueError("No common genes")
    blocks = []
    for genes, counts, _, _ in sections:
        column = {g: i for i, g in enumerate(genes)}
        blocks.append(counts[:, [column[g] for g in shared]])
    data = ad.AnnData(sparse.vstack(blocks, format="csr"))
    data.var_names = shared
    # A gap larger than both bounding-box diagonals separates the 20-NN graphs.
    margin = (
        max(float(np.linalg.norm(np.ptp(part[2], axis=0))) for part in sections) + 1.0
    )
    sections[1][2][:, 0] += sections[0][2][:, 0].max() + margin
    data.obsm["spatial"] = np.vstack([v[2] for v in sections])
    data.obs["section"] = np.repeat(XENIUM, PER_SECTION)
    del blocks
    fit = audit_fit(data, multiple=True)
    return dict(
        passed=fit["passed"],
        sections=[s[-1] for s in sections],
        gap_um=margin,
        shared_genes_sha256=digest(shared),
        fit=fit,
    )


def split_rows(xy, name):
    masks, seen = [], np.zeros(len(xy), dtype=int)
    tiles = ((xy[:, 0] - 1) // 10) * 5 + (xy[:, 1] - 1) // 10
    with np.load(
        ROOT / "results/m2/paired_assignments.npz", allow_pickle=False
    ) as archive:
        for f in range(5):
            prefix = f"{name}__{f}__"
            tr, va = archive[prefix + "train"], archive[prefix + "query"]
            distances = cKDTree(xy[va]).query(xy, p=np.inf, workers=1)[0]
            if not np.array_equal(np.flatnonzero(distances > 1.001), tr):
                raise ValueError("Guard buffer or training rows changed")
            if not np.array_equal(tiles[va], archive[prefix + "tiles"]):
                raise ValueError("Tile mismatch")
            if np.intersect1d(tiles[tr], tiles[va]).size:
                raise ValueError("Training and scoring tiles overlap")
            seen[va] += 1
            masks.append((tr, va))
    if not (seen == 1).all():
        raise ValueError("Query rows are not a partition")
    return tiles, masks


def predict(x, y, splits):
    """Only tr protein values enter each readout. Predictions are out of fold."""
    x = np.asarray(x, dtype=np.float64)
    pred = np.full(y.shape, np.nan)
    for tr, va in splits:
        a = x[tr]
        x0, scale = a.mean(0), np.maximum(a.std(0), 1e-8)
        a = (a - x0) / scale
        y0 = y[tr].mean(0)
        w = np.linalg.solve(
            a.T @ a + 0.05 * len(tr) * np.eye(a.shape[1]), a.T @ (y[tr] - y0)
        )
        pred[va] = (x[va] - x0) / scale @ w + y0
    if not np.isfinite(pred).all():
        raise ValueError("Non-finite protein readout")
    return pred


def normalize(x, tiles):
    residual = np.asarray(x, dtype=np.float64).copy()
    for tile in np.unique(tiles):
        mask = tiles == tile
        residual[mask] -= residual[mask].mean(0)
    norm = np.linalg.norm(residual, axis=0)
    return np.divide(residual, norm, out=np.zeros_like(residual), where=norm > 1e-10)


def log_counts(x):
    return np.log1p(x * (1e4 / np.maximum(x.sum(axis=1, keepdims=True), 1.0)))


def alignment(xy, name, predictors, raw_protein):
    tiles, masks = split_rows(xy, name)
    y = log_counts(raw_protein.astype(float))
    truth = normalize(y, tiles)
    predictions = {
        k: normalize(predict(v, y, masks), tiles) for k, v in predictors.items()
    }

    def score(x, t):
        return float(np.einsum("ij,ij->", x, t) / t.shape[1])

    measured = {k: score(v, truth) for k, v in predictions.items()}
    local = ((xy[:, 0] - 1) // 5) * 10 + (xy[:, 1] - 1) // 5
    groups = [np.flatnonzero(local == g) for g in np.unique(local)]
    rng = np.random.default_rng(SEED)
    index = np.arange(len(xy))
    draws = []
    for _ in range(DRAWS):
        for group in groups:
            index[group] = rng.permutation(group)
        if not np.array_equal(tiles[index], tiles):
            raise ValueError("Permutation crossed a tile")
        # The shuffle preserves tile means and channel norms, so permute normalized rows.
        draws.append(score(predictions["gf"], truth[index]))
    limit = float(np.quantile(draws, 0.95))
    return dict(
        within_tile_r=measured,
        shuffle_mean=float(np.mean(draws)),
        shuffle_p95=limit,
        shuffles_at_least_observed=sum(r >= measured["gf"] for r in draws),
        shuffle_r=draws,
        folds=[
            dict(train=len(tr), query=len(va), guard=len(xy) - len(tr) - len(va))
            for tr, va in masks
        ],
        channels=y.shape[1],
        channels_constant=int((np.linalg.norm(truth, axis=0) == 0).sum()),
        passed=measured["gf"] > max(0.0, limit),
    )


def protein(path):
    known = json.loads((ROOT / "results/m2/measurement_hashes.json").read_text())
    results = []
    for name in CITE:
        folder = path / name
        hashes = {
            file: known[f"data/m2_input/{name}/{file}"]
            for file in ("metadata.npz", "rna.npz")
        }
        for fname, value in hashes.items():
            verify(folder / fname, value)
        with np.load(folder / "metadata.npz", allow_pickle=False) as z:
            xy = z["xy"]
            genes = z["genes"].astype(str)
        raw = sparse.load_npz(folder / "rna.npz").tocsr()
        valid = np.flatnonzero(~np.char.startswith(np.char.upper(genes), "ERCC"))
        totals = np.asarray(raw.sum(axis=0, dtype=float)).ravel()
        top = valid[np.argsort(-totals[valid], kind="stable")[:500]]
        x = raw[:, top].astype(np.float32)
        covariates = np.column_stack(
            (xy, np.log1p(np.asarray(raw.sum(axis=1)).ravel()))
        )
        data = ad.AnnData(x)
        data.obsm["spatial"] = xy * 25.0
        fit = audit_fit(data, multiple=False)
        pca = PCA(n_components=16, svd_solver="randomized", random_state=SEED)
        predictors = dict(
            gf=data.obsm["X_smfvi_gf"],
            pca=pca.fit_transform(log_counts(x.toarray().astype(float))),
            coordinates_depth=covariates,
        )
        # First access to the held modality follows the RNA-only fit and controls.
        with np.load(folder / "metadata.npz", allow_pickle=False) as z:
            scores = alignment(xy, name, predictors, z["x"])
        results.append(
            dict(
                section=name,
                sha256=hashes,
                rna_panel_sha256=digest(genes[top]),
                fit=fit,
                alignment=scores,
                passed=fit["passed"] and scores["passed"],
            )
        )
    return dict(
        passed=all(r["passed"] for r in results),
        sections=results,
        assignments_sha256=sha(ROOT / "results/m2/paired_assignments.npz"),
        shuffles=DRAWS,
        fit_seconds=sum(r["fit"]["wall_clock_sec"] for r in results),
    )


def execute(mode, path, directory):
    initialize()
    with threadpool_limits(limits=1):
        start = time.perf_counter()
        payload = (xenium if mode == "xenium" else protein)(path)
        wall = time.perf_counter() - start
        threads = dict(
            intra=torch.get_num_threads(),
            inter=torch.get_num_interop_threads(),
            **{k: int(os.environ[k]) for k in THREADS},
        )
        if set(threads.values()) != {1} or any(
            p["num_threads"] not in (None, 1) for p in threadpool_info()
        ):
            raise RuntimeError("Required one thread per numerical pool")
        deps = {
            package: version(package)
            for package in ("anndata", "torch", "numpy", "scipy", "scikit-learn")
        }
        record = dict(
            status="completed",
            wall_clock_sec=wall,
            mode=mode,
            seed=SEED,
            rss_unit="bytes" if sys.platform == "darwin" else "KiB",
            os=platform.system(),
            arch=platform.machine(),
            python=platform.python_version(),
            versions=deps,
            threads=threads,
            **payload,
        )
        record["ru_maxrss_self"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (directory / "state.json").write_text(json.dumps(record, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["xenium", "protein"], required=True)
    ap.add_argument("--atlas", type=Path)
    ap.add_argument("--input", type=Path, default=ROOT / "data/m2_input")
    ap.add_argument("--out", type=Path, default=ROOT / "results/real_gate")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    source = args.atlas if args.mode == "xenium" else args.input
    if not source or not source.is_dir():
        ap.error("Supply a local measurement directory")
    if args.worker:
        execute(args.mode, source, args.worker)
        return
    args.out.mkdir(exist_ok=True, parents=True)
    receipt = args.out / (args.mode + ".json")
    if receipt.exists():
        ap.error("Keep prior receipts. Use a new --out directory.")
    started = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory(prefix="smfvi-real-") as td:
        temp = Path(td)
        path_flag = "--atlas" if args.mode == "xenium" else "--input"
        cmd = [
            sys.executable,
            "-Bu",
            "-Werror",
            Path(__file__).resolve(),
            "--worker",
            temp,
            "--mode",
            args.mode,
            path_flag,
            source.resolve(),
        ]
        report = supervise(cmd, GF, temp)
        report.update(
            launched_utc=started,
            script_sha256=sha(Path(__file__)),
            protocol_sha256=sha(ROOT / "docs/RELEASE_PROTOCOL.md"),
        )
        receipt.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(
            receipt,
            report["status"],
            "pass",
            report.get("passed"),
            report["wall_clock_sec"],
            "seconds",
            report["peak_rss_gib"],
            "GiB",
        )
        if report["status"] != "completed":
            raise SystemExit(2)


if __name__ == "__main__":
    main()
