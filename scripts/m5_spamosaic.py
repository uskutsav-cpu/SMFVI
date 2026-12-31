#!/usr/bin/env python3
"""Fit the official M2 SpaMosaic implementation on the masked M5 cross-panel inputs."""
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
import contextlib
import gc
import importlib.metadata
import inspect
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m2.cache import file_sha
from smfvi_ft.m2.protocol import PARAMS, Inputs, digest, require
from smfvi_ft.m5.mosaic import cache_path, checked_prediction, missing_view

ENV = ROOT / ".venv/m2/spamosaic"
OFFICIAL = "cc1336755de8d1ddd1337b3cd67c9d41a61c2cb4"


def provenance():
    from spamosaic.framework import SpaMosaic

    from smfvi_ft.m2.native import fit_mosaic
    from smfvi_ft.m2.neighbors import check_neighbors

    require(Path(sys.prefix).resolve() == ENV.resolve(), "Expected the M2 SpaMosaic environment")
    repo = ROOT / "repos/m2/SpaMosaic"
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    require(sha == OFFICIAL, "Unexpected SpaMosaic checkout")
    receipt = ENV.parent / "source_receipt.json"
    manifest = json.loads(receipt.read_text())
    site = Path(inspect.getfile(SpaMosaic)).resolve().parents[1]
    require(site.is_relative_to(ENV.resolve()), "Unexpected SpaMosaic import")
    verified = {}
    for k, pair in manifest.items():
        if k.startswith("spamosaic/"):
            require([file_sha(repo / k), file_sha(site / k)] == pair, f"Source mismatch {k}")
            verified[k] = pair
    require("spamosaic/framework.py" in verified, "No M2 source receipt")
    versions = {p: importlib.metadata.version(p) for p in (
        "torch", "torch-geometric", "annoy", "anndata", "numpy", "scipy", "scikit-learn", "pandas")}
    return dict(implementation=SpaMosaic.__module__ + "." + SpaMosaic.__name__,
                upstream="https://github.com/JinmiaoChenLab/SpaMosaic", git_sha=sha,
                environment=".venv/m2/spamosaic", adapter_sha256=file_sha(inspect.getfile(fit_mosaic)),
                runtime_sha256=file_sha(receipt), source_and_runtime=verified,
                versions=versions, annoy_probe_sha256=check_neighbors())


def worker():
    from smfvi_ft.m2.native import fit_mosaic

    # The pinned M2 PyG release calls torch.jit.script on import. Retain
    # the deprecation in the receipt without modifying any external source.
    with contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings(record=True) as notices:
        warnings.filterwarnings("always", message=r"`torch\.jit\.script` is deprecated.*",
                                category=FutureWarning, module=r"torch\.jit\._script")
        info = provenance()
    info["import_notices"] = sorted({str(item.message) for item in notices})
    params = PARAMS["SpaMosaic"]
    for line in sys.stdin:
        job = json.loads(line)
        with np.load(job["data"], allow_pickle=False) as arrays:
            x = Inputs.unpack(arrays)
        key = digest(x.pack())
        require(key == job["digest"] and not x.joint, "Unexpected worker payload")
        with (contextlib.redirect_stdout(sys.stderr), threadpool_limits(limits=1),
              warnings.catch_warnings(record=True) as runtime_notices):
            warnings.filterwarnings("default", category=DeprecationWarning, module=r"torch_geometric\..*")
            torch.manual_seed(job["seed"])
            np.random.seed(job["seed"])
            pred, latent, state = fit_mosaic(x, params, job["seed"])
            pools = {p["prefix"]: p["num_threads"] for p in threadpool_info()}
            require(all(v in (1, None) for v in pools.values()), "Parallel BLAS pool")
            require(torch.get_num_threads() == torch.get_num_interop_threads() == 1,
                    "Parallel torch pool")
        require(digest(x.pack()) == key, "Worker mutated its masked input")
        require(np.isfinite(latent).all(), "Invalid latent embedding")
        record = dict(official=info, parameters=params, seed=job["seed"], threads=pools,
                      runtime_notices=sorted({str(n.message) for n in runtime_notices}),
                      torch_threads=[1, 1], input_sha256=key,
                      prediction_sha256=digest({"prediction": pred}), state_sha256=digest(state))
        dest = Path(job["destination"])
        tmp = dest.with_suffix(".partial.npz")
        np.savez_compressed(tmp, prediction=pred, record=json.dumps(record, sort_keys=True))
        checked_prediction(tmp, x, job["seed"])
        tmp.replace(dest)
        print(key, flush=True)
        del x, pred, state, latent
        gc.collect()


def main():
    from smfvi_ft.m5.cohorts import HELD_OUT_FINE, PAIRS, cross_case
    from smfvi_ft.m5.fit import inspect_design
    from smfvi_ft.m5.panels import publish
    from smfvi_ft.m5.phase import SEEDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "archives/m5/spamosaic")
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--poison-replay", action="store_true",
                        help="Refit from poisoned B counts and check against cached clean predictions")
    parser.add_argument("--slides", nargs="+", choices=PAIRS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONHASHSEED="0",
               TQDM_DISABLE="1", MPLBACKEND="Agg", NUMBA_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    # No data-root environment variables or target paths are forwarded.
    for k in ("M5_ATLAS", "M2_INPUT", "M2_KIT"):
        env.pop(k, None)
    cmd = [str(ENV / "bin/python"), "-W", "error", str(Path(__file__).resolve()), "--worker"]
    slides = args.slides or list(dict.fromkeys((*HELD_OUT_FINE, *PAIRS)))
    with tempfile.TemporaryDirectory(dir=args.cache) as tmp, subprocess.Popen(
            cmd, text=True, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            for slide in slides:
                case = cross_case(args.atlas, slide)
                for seed in args.seeds:
                    start = time.monotonic()
                    panel = case.plan(seed)
                    b = case.b.poisoned(panel.hidden) if args.poison_replay else case.b
                    x = publish(case.a, b, panel, case.pitch_a, case.pitch_b)
                    payload = missing_view(x, inspect_design(x))
                    clean = cache_path(args.cache, slide, seed)
                    dest = clean
                    if args.poison_replay:
                        reference, prior = checked_prediction(clean, payload, seed)
                        dest = cache_path(args.cache / "poison", slide, seed)
                        dest.parent.mkdir(exist_ok=True)
                    if not dest.exists():
                        file = Path(tmp) / "input.npz"
                        np.savez(file, **payload.pack())
                        key = digest(payload.pack())
                        job = dict(data=str(file), digest=key, destination=str(dest), seed=seed)
                        print(json.dumps(job), file=child.stdin, flush=True)
                        require(child.stdout.readline().strip() == key, "SpaMosaic worker failed")
                    pred, record = checked_prediction(dest, payload, seed)
                    if args.poison_replay:
                        diff = float(np.max(np.abs(pred - reference)))
                        require(diff == 0. and all(record[k] == prior[k] for k in (
                            "input_sha256", "state_sha256", "prediction_sha256")),
                            f"Poisoned official replay disagrees for {slide}, seed {seed}")
                    print(slide, seed, round(time.monotonic() - start, 2), flush=True)
                del case
        finally:
            child.stdin.close()
        require(child.wait() == 0, "SpaMosaic process failed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        worker()
    else:
        main()
