#!/usr/bin/env python3
"""Load the official neural checkpoints and recompute held-out latents without training."""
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
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from smfvi_ft.m2.data import prepare
from smfvi_ft.m2.protocol import (CACHE, ENV, INTEGRATION, MODELS, MUX, PAIRED, PROTOCOLS, RESULTS,
                                  ROOT, models_for, official_schedule, require)

NEURAL = tuple(m for m in MODELS if m != "MEFISTO")


def replay(model, exhaustive):
    env = dict(os.environ, PYTHONPATH=str(SRC), M2_ROOT=str(ROOT), M2_CACHE=str(CACHE),
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    for key in ("M2_INPUT", "M2_PAIR", "M2_KIT", "M2_RESULTS"):
        env.pop(key, None)
    datasets = (PAIRED if exhaustive else ("mousespleen", MUX)) + INTEGRATION + PROTOCOLS
    rows = []
    log = CACHE / "logs" / (model + ".replay.log")
    with TemporaryDirectory(dir=CACHE, prefix="restore-") as folder, log.open("a") as out:
        env["TMPDIR"] = folder
        python = ROOT / ".venv/m2" / ENV[model] / "bin/python"
        with subprocess.Popen([str(python), "-B", "-u", "-m", "smfvi_ft.m2.replay"],
                              env=env, cwd=folder, text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=out) as child:
            for name in datasets:
                if model not in models_for(name):
                    continue
                for fold in range(5 if exhaustive and name in PAIRED else 1):
                    x = prepare(name, fold)
                    raw = Path(folder) / "masked.npz"
                    np.savez(raw, **x.pack())
                    del x
                    seeds = official_schedule(name, fold) if exhaustive else ([101] if name in PROTOCOLS else [17])
                    child.stdin.write(json.dumps(dict(model=model, input=str(raw), seeds=seeds)) + "\n")
                    child.stdin.flush()
                    line = child.stdout.readline()
                    require(bool(line), f"checkpoint replay failed, see {log}")
                    got = json.loads(line)
                    require([r["seed"] for r in got] == list(seeds), "missing restored state")
                    rows.extend(got)
                    raw.unlink()
                    print(model, name, fold, len(got), flush=True)
            child.stdin.close()
            require(child.wait() == 0, "restore process failed")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=NEURAL, default=NEURAL, nargs="+")
    parser.add_argument("--all", action="store_true", help="restore every neural checkpoint")
    args = parser.parse_args()
    paths = []
    (CACHE / "logs").mkdir(exist_ok=True, parents=True)
    for model in args.models:
        rows = replay(model, args.all)
        path = CACHE / "logs" / (model + (".all.csv" if args.all else ".sample.csv"))
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.all:
        paths = [CACHE / "logs" / f"{m}.all.csv" for m in NEURAL]
        if all(p.exists() for p in paths):
            from smfvi_ft.m2.protocol import plan
            expected = {(n, f, m, s) for n, f, m, s in plan() if m in NEURAL}
            combined = []
            for path in paths:
                with path.open(newline="") as f:
                    combined.extend(csv.DictReader(f))
            keys = {(r["dataset"], int(r["fold"]), r["model"], int(r["seed"])) for r in combined}
            require(keys == expected and len(keys) == len(combined), "replay keys do not match the plan")
            with (RESULTS / "checkpoint_replay.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(combined[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(combined)
