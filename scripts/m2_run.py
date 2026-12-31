#!/usr/bin/env python3
"""Launch official adapters in independent environments, one worker at a time."""
from __future__ import annotations
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
           "BLIS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from smfvi_ft.m2.protocol import (CACHE, DEV, ENV, INTEGRATION, MODELS, MUX, PAIRED, PROTOCOLS,
                                   ROOT, digest, models_for, official_schedule, require, schedule, unit_path)
from smfvi_ft.m2.data import prepare
from smfvi_ft.m2.cache import load, read


def sample(x):
    # The first smoke run uses a small subset of the original train and query.
    # No targets from the query set are present even in a smoke test.
    if x.name in PROTOCOLS:
        tr = np.concatenate([np.flatnonzero(x.batch[:x.n] == i)[:100] for i in (0, 1)])
        query = np.concatenate([np.flatnonzero(x.batch[x.n:] == i)[:60] for i in (0, 1)])
    else:
        tr = np.arange(min(180, x.n))
        query = np.arange(min(64, x.q))
    rows = np.r_[tr, query + x.n]
    return replace(x, train=x.train[tr], query=x.query[query], mm=x.mm[rows],
                   batch=x.batch[rows], counts=x.counts[tr], library=x.library[tr],
                   target=x.target[tr], views=tuple(a[rows] for a in x.views),
                   raw=tuple(a[rows] for a in x.raw)).check()


def smoke_section(model):
    if model in ("MultiVI", "SpatialGlue_3M"):
        return MUX
    return "contiguous" if model == "scVI" else DEV[1]


def run_model(args, model):
    folder = CACHE / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / (model + (".smoke" if args.smoke else "") + ".log")
    keys = [smoke_section(model)] if args.smoke else args.datasets
    if not args.smoke:
        receipt, _ = read(CACHE / "smoke" / f"{model}.npz")
        require(receipt["smoke"] and receipt["model"] == model, "missing fit smoke test")
        if model == "SpaMosaic":
            require(len(receipt.get("annoy_probe_sha256", "")) == 64, "repeat the SpaMosaic smoke test")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PYTHONPATH=str(SRC) + os.pathsep + str(ROOT / "src"), M2_ROOT=str(ROOT),
               M2_CACHE=str(CACHE), TQDM_DISABLE="1", MPLBACKEND="Agg")
    for key in ("M2_INPUT", "M2_KIT", "M2_PAIR", "M2_RESULTS"):
        env.pop(key, None)
    python = ROOT / ".venv/m2" / ENV[model] / "bin/python"
    with TemporaryDirectory(dir=CACHE, prefix="transfer-") as folder, log.open("a") as out:
        env["TMPDIR"] = folder
        target = Path(folder) / "masked.npz"
        child = None
        try:
            for name in keys:
                if model not in models_for(name):
                    continue
                folds = [0] if args.smoke or name not in PAIRED else args.folds
                for fold in folds:
                    schedule_for = schedule if args.matched_only else official_schedule
                    seeds = [17] if args.smoke else [s for s in schedule_for(name, fold)
                                                     if not args.seeds or s in args.seeds]
                    if not seeds:
                        continue
                    x = prepare(name, fold)
                    if args.smoke:
                        x = sample(x)
                    arrays = x.pack()
                    fingerprint = digest(arrays)
                    if not args.smoke:
                        pending = []
                        for seed in seeds:
                            if unit_path(name, fold, model, seed).exists():
                                record, _ = load(name, fold, model, seed)
                                require(record["input_sha256"] == fingerprint, "stale input cache")
                                require(record["source_sha256"] == receipt["source_sha256"] and
                                        record["adapter_sha256"] == receipt["adapter_sha256"] and
                                        record["runtime_sha256"] == receipt["runtime_sha256"] and
                                        record.get("annoy_probe_sha256") == receipt.get("annoy_probe_sha256"),
                                        "changed adapter or installation")
                            else:
                                pending.append(seed)
                        seeds = pending
                    if not seeds:
                        del arrays, x
                        continue
                    if shutil.disk_usage(CACHE).free < args.min_free_mb * 2**20:
                        raise RuntimeError("Insufficient disk reserve, resumable")
                    print(time.strftime("%F %T"), model, name, fold, seeds, flush=True)
                    np.savez(target, **arrays)
                    del arrays, x
                    if child is None:
                        child = subprocess.Popen([str(python), "-B", "-u", "-m", "smfvi_ft.m2.worker"],
                                                 env=env, cwd=folder, text=True, stdin=subprocess.PIPE,
                                                 stdout=subprocess.PIPE, stderr=out)
                    command = dict(input=str(target), model=model, seeds=seeds,
                                   smoke=args.smoke, digest=fingerprint)
                    child.stdin.write(json.dumps(command) + "\n")
                    child.stdin.flush()
                    done = 0
                    while True:
                        line = child.stdout.readline()
                        if not line:
                            raise RuntimeError(f"Unexpected worker exit, see {log}")
                        event = json.loads(line)
                        if event.get("error"):
                            raise RuntimeError(f"Official {model} failed, see {log}")
                        if event.get("complete"):
                            require(done == len(seeds), "incomplete seed count")
                            break
                        done += 1
                        print("  saved", Path(event["result"]).name, event["seconds"], flush=True)
                    target.unlink()
        finally:
            if child is not None:
                child.stdin.close()
                child.wait()
                child.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--datasets", nargs="+", default=PAIRED + INTEGRATION + PROTOCOLS,
                        choices=PAIRED + INTEGRATION + PROTOCOLS)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--matched-only", action="store_true",
                        help="Restrict the paired runs to the 142 cached GF keys per family")
    parser.add_argument("--min-free-mb", type=int, default=320)
    args = parser.parse_args()
    failed = []
    for model in args.models:
        try:
            run_model(args, model)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            failed.append([model, str(exc)])
    if failed:
        raise SystemExit(json.dumps(failed))


if __name__ == "__main__":
    main()
