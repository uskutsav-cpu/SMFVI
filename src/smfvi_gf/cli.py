"""Command-line diagnostics for SMFVI-GF and the three-tier smfvi_audit framework."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch

from smfvi_audit import (
    audit_gauge_perturbation,
    audit_graph_stability,
    certify_linear_resolution,
)

from . import __version__, audit_gauge_identifiability, fit_anndata
from ._runtime import THREAD_VARS


def _json_safe(value):
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "inf" if value > 0 else ("-inf" if value < 0 else "nan")
    return value


def _info():
    return {
        "version": __version__,
        "sparse_ops": ["CSR kNN", "Chebyshev heat", "RFF-HSIC"],
        "audit_tiers": [
            "Tier 1: project_c2nl_readout / audit_gauge_perturbation",
            "Tier 2: certify_linear_resolution",
            "Tier 3: audit_graph_stability",
        ],
        "thread_config": {k: os.environ[k] for k in THREAD_VARS},
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }


def _smoke(n, epochs):
    import anndata as ad
    import numpy as np
    from scipy import sparse

    rng = np.random.default_rng(7)
    data = ad.AnnData(sparse.csr_matrix(rng.poisson(0.2, (n, 64)), dtype=np.float32))
    data.obsm["spatial"] = rng.random((n, 2))
    data.obs["batch"] = np.arange(n) % 2
    fit_anndata(data, batch_key="batch", epochs=epochs, audit_steps=4, store_reconstructed=False)
    return dict(n_obs=n, **data.uns["smfvi_gf"])


def _run_audit_gauge(args):
    import numpy as np

    if args.demo:
        rng = np.random.default_rng(args.seed)
        n = 120
        z = rng.normal(size=(n, 8)).astype(np.float32)
        cond = (np.arange(n) % 3).astype(np.int64)
        w_bio = rng.normal(scale=0.6, size=(8, 6))
        w_tech = rng.normal(scale=0.5, size=(3, 6))
        y = (z @ w_bio + w_tech[cond] + 0.05 * rng.normal(size=(n, 6))).astype(np.float32)
        report = audit_gauge_perturbation(
            z,
            cond,
            y,
            eps_budget=args.eps_budget,
            epochs=args.epochs,
            n_restarts=1,
            n_steps=args.steps,
            seed=args.seed,
        )
        return report.to_dict()

    if not args.input:
        raise SystemExit("Supply an .npz or .h5ad input file, or pass --demo")
    path = Path(args.input)
    if path.suffix == ".h5ad":
        import anndata as ad

        adata = ad.read_h5ad(path)
        report = audit_gauge_perturbation(
            adata,
            args.condition_key,
            args.target_layer,
            eps_budget=args.eps_budget,
            epochs=args.epochs,
            n_steps=args.steps,
            seed=args.seed,
            embedding_key=args.embedding_key,
        )
        return report.to_dict()

    with np.load(path, allow_pickle=False) as archive:
        report = audit_gauge_perturbation(
            archive["embeddings"],
            archive["conditions"],
            archive["targets"],
            eps_budget=args.eps_budget,
            epochs=args.epochs,
            n_steps=args.steps,
            seed=args.seed,
        )
        return report.to_dict()


def _run_certify_resolution(args):
    import numpy as np

    if args.demo:
        basis = np.array(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            dtype=np.float64,
        ) / 4.0
        rng = np.random.default_rng(17)
        y_ok = basis @ np.array([0.4, -0.3, 0.2, 0.1]) + rng.normal(0, 0.005, size=4)
        y_bad = y_ok + np.array([0.35, -0.35, 0.35, -0.35])
        return {
            "deficient_operator": certify_linear_resolution(
                basis[:2], np.eye(4), radius=args.radius, noise_budget=args.noise_budget,
                drift_budget=args.drift_budget, tol=args.tol,
            ).to_dict(),
            "certified_source_feasible": certify_linear_resolution(
                basis, np.eye(4), y_ok, radius=args.radius, noise_budget=args.noise_budget,
                drift_budget=args.drift_budget, tol=args.tol,
            ).to_dict(),
            "source_infeasible": certify_linear_resolution(
                basis, np.eye(4), y_bad, radius=args.radius, noise_budget=args.noise_budget,
                drift_budget=args.drift_budget, tol=args.tol,
            ).to_dict(),
        }

    if not args.input:
        raise SystemExit("Supply an .npz archive with A_operator and T_target, or pass --demo")
    with np.load(Path(args.input), allow_pickle=False) as archive:
        y_source = archive["y_source"] if "y_source" in archive.files else None
        report = certify_linear_resolution(
            archive["A_operator"],
            archive["T_target"],
            y_source=y_source,
            radius=args.radius,
            noise_budget=args.noise_budget,
            drift_budget=args.drift_budget,
            tol=args.tol,
            rcond=args.rcond,
        )
        return report.to_dict()


def _run_audit_graph(args):
    import numpy as np

    if args.demo:
        rng = np.random.default_rng(17)
        grid = np.indices((8, 8)).reshape(2, -1).T.astype(np.float64) * 0.1
        feat = np.column_stack(
            [np.sin(grid[:, 0] * 4.0), np.cos(grid[:, 1] * 4.0), rng.normal(0, 0.2, size=(len(grid), 4))]
        )
        # Inject one boundary outlier spot to demonstrate tiny-degree sensitivity
        grid = np.vstack([grid, np.array([[2.6, 2.6]])])
        feat = np.vstack([feat, rng.normal(0, 1.0, size=(1, feat.shape[1]))])
        report = audit_graph_stability(
            grid,
            feat,
            sigma=args.sigma,
            k=args.k,
            perturbation_eps=args.perturbation_eps,
            reg_lambda=args.reg_lambda,
            n_states=args.n_states,
        )
        return report.to_dict()

    if not args.input:
        raise SystemExit("Supply an .npz or .h5ad input file, or pass --demo")
    path = Path(args.input)
    if path.suffix == ".h5ad":
        import anndata as ad

        adata = ad.read_h5ad(path)
        coords = adata.obsm[args.spatial_key]
        features = adata.obsm[args.embedding_key] if args.embedding_key else adata.X
    else:
        with np.load(path, allow_pickle=False) as archive:
            coords = archive["coords"]
            features = archive["features"]
    report = audit_graph_stability(
        coords,
        features,
        sigma=args.sigma,
        k=args.k,
        perturbation_eps=args.perturbation_eps,
        reg_lambda=args.reg_lambda,
        n_states=args.n_states,
    )
    return report.to_dict()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="smfvi-gf")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="Print version, operators and CPU thread configuration")

    audit = sub.add_parser("audit", help="Report stored or newly fitted C2-NL and Delta_ID")
    audit.add_argument("h5ad")
    audit.add_argument("--refit", action="store_true")
    for key in ("spatial-key", "batch-key", "aux-key", "layer"):
        audit.add_argument("--" + key)
    audit.add_argument("--epochs", type=int)

    smoke = sub.add_parser("benchmark", help="Run two small synthetic CSR fits")
    smoke.add_argument("--spots", type=int, nargs="+", default=[128, 512])
    smoke.add_argument("--epochs", type=int, default=2)

    gauge = sub.add_parser("audit-gauge", help="Run Tier 1 black-box gauge perturbation audit")
    gauge.add_argument("input", nargs="?", help="Input .npz (embeddings, conditions, targets) or .h5ad")
    gauge.add_argument("--demo", action="store_true", help="Run a self-contained synthetic Tier 1 demo")
    gauge.add_argument("--embedding-key", default=None)
    gauge.add_argument("--condition-key", default="batch")
    gauge.add_argument("--target-layer", default=None)
    gauge.add_argument("--eps-budget", type=float, default=0.015)
    gauge.add_argument("--epochs", type=int, default=40)
    gauge.add_argument("--steps", type=int, default=30)
    gauge.add_argument("--seed", type=int, default=17)

    cert = sub.add_parser(
        "certify-resolution", help="Run Tier 2 linear resolution and source-feasibility certificate"
    )
    cert.add_argument("input", nargs="?", help="Input .npz with A_operator, T_target, and optional y_source")
    cert.add_argument("--demo", action="store_true", help="Run a self-contained synthetic Tier 2 demo")
    cert.add_argument("--radius", type=float, default=1.0)
    cert.add_argument("--noise-budget", type=float, default=0.05)
    cert.add_argument("--drift-budget", type=float, default=0.0)
    cert.add_argument("--tol", type=float, default=0.25)
    cert.add_argument("--rcond", type=float, default=0.0)

    graph = sub.add_parser("audit-graph", help="Run Tier 3 discrete-graph boundary stability audit")
    graph.add_argument("input", nargs="?", help="Input .npz (coords, features) or .h5ad")
    graph.add_argument("--demo", action="store_true", help="Run a self-contained synthetic Tier 3 demo")
    graph.add_argument("--spatial-key", default="spatial")
    graph.add_argument("--embedding-key", default=None)
    graph.add_argument("--sigma", type=float, default=0.15)
    graph.add_argument("--k", type=int, default=12)
    graph.add_argument("--perturbation-eps", type=float, default=1e-6)
    graph.add_argument("--reg-lambda", type=float, default=1e-2)
    graph.add_argument("--n-states", type=int, default=6)

    args = parser.parse_args(argv)
    if args.command == "info":
        result = _info()
    elif args.command == "audit":
        import anndata as ad

        options = {
            k: v for k, v in vars(args).items() if k not in {"command", "h5ad"} and v is not None
        }
        result = audit_gauge_identifiability(ad.read_h5ad(args.h5ad), **options)
    elif args.command == "benchmark":
        result = [_smoke(n, args.epochs) for n in args.spots]
    elif args.command == "audit-gauge":
        result = _run_audit_gauge(args)
    elif args.command == "certify-resolution":
        result = _run_certify_resolution(args)
    elif args.command == "audit-graph":
        result = _run_audit_graph(args)
    else:  # pragma: no cover
        raise SystemExit(2)

    print(json.dumps(_json_safe(result), indent=2, allow_nan=False))
    return int(args.command == "audit" and result["c2nl_max_abs_error"] >= 1e-5)


if __name__ == "__main__":
    raise SystemExit(main())
