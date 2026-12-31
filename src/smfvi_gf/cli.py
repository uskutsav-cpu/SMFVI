"""Command-line diagnostics for the installed wheel."""

from __future__ import annotations

import argparse
import json
import os

import torch

from . import __version__, audit_gauge_identifiability, fit_anndata
from ._runtime import THREAD_VARS


def _info():
    return {
        "version": __version__,
        "sparse_ops": ["CSR kNN", "Chebyshev heat", "RFF-HSIC"],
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
    args = parser.parse_args(argv)
    if args.command == "info":
        result = _info()
    elif args.command == "audit":
        import anndata as ad

        options = {
            k: v for k, v in vars(args).items() if k not in {"command", "h5ad"} and v is not None
        }
        result = audit_gauge_identifiability(ad.read_h5ad(args.h5ad), **options)
    else:
        result = [_smoke(n, args.epochs) for n in args.spots]
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(args.command == "audit" and result["c2nl_max_abs_error"] >= 1e-5)


if __name__ == "__main__":
    raise SystemExit(main())
