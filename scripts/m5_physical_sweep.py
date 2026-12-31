#!/usr/bin/env python3
"""Run the factorial M5 spatial count simulation with the same masked real-data pipeline."""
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
import gzip
import sys
from itertools import product
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.benchmark import _store, experiment, load, verify_design
from smfvi_ft.m5.cohorts import Case
from smfvi_ft.m5.phase import SEEDS
from smfvi_ft.m5.physical import CONDITIONS, DEPTHS, PITCHES, WIDTHS, simulate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "archives/m5/physical")
    parser.add_argument("--out", type=Path, default=ROOT / "results/m5")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="Rebuild permitted designs on cached experiments")
    parser.add_argument("--refresh", action="store_true",
                        help="Verify previous designs and recompute stale fits")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    for seed, pitch, depth, condition in product(SEEDS, PITCHES, DEPTHS, CONDITIONS):
        study = simulate(pitch, depth, condition, seed)
        case = Case("physical", "disk55", "square", condition, study.a, study.b, 100., pitch, ())
        for width in WIDTHS:
            path = args.cache / f"{seed}_{pitch}_{depth}_{condition}_{width}.json.gz"
            run = None if args.force or not path.exists() else load(path)
            if run is not None and (args.verify or args.refresh):
                try:
                    verify_design(case, study.plan(width), run)
                except ValueError:
                    if not args.refresh:
                        raise
                    print("Refreshing", path.name, flush=True)
                    run = None
            if run is None:
                run = experiment(case, study.plan(width), seed,
                                 replay=seed == SEEDS[0] and width == WIDTHS[-1])
                _store(run, path)
                # The canonical JSON key order must also apply on the first run.
                run = load(path)
            oracle = study.oracle(width)
            if oracle.identifiable != (condition == "shared" and width >= 8):
                raise AssertionError("Unexpected log-rate rank")
            common = dict(seed=seed, pitch=pitch, depth=depth, condition=condition,
                          overlap=width, n_b=len(study.b.xy), oracle_rank=oracle.rank,
                          oracle_defect=oracle.relative_null_defect, oracle_gain=oracle.noise_gain,
                          oracle_identifiable=oracle.identifiable, twin_lower_bound=study.twin_gap,
                          preflight_gain=run["preflight"]["noise_gain"],
                          preflight_defect=run["preflight"]["defect"],
                          preflight_bound=run["preflight"]["error_bound"],
                          truth_sha256=run["truth_sha256"], design_sha256=run["design_sha256"],
                          replay="canary" in run, max_abs_diff=run.get("canary", {}).get("max_abs_diff"))
            for method, rec in run["scores"].items():
                records.append(dict(common, method=method, **rec["macro"]))
        print(seed, pitch, depth, condition, len(records), flush=True)
    df = pd.DataFrame(records)
    if df.groupby(["seed", "pitch", "depth"]).truth_sha256.nunique().max() != 1:
        raise ValueError("Ground truth changed across paired comparisons")
    blob = df.to_csv(index=False, float_format="%.12g").encode()
    (args.out / "physical_sweep.csv.gz").write_bytes(gzip.compress(blob, mtime=0))


if __name__ == "__main__":
    main()
