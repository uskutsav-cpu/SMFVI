#!/usr/bin/env python3
"""Run all registered M5b preflights, masked fits, poisoned replays and paired inference."""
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
import gzip
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5b.data import (
    FACTORS,
    SEEDS,
    TISSUES,
    TOTAL,
    WIDTHS,
    cases,
    synthetic_case,
)
from smfvi_ft.m5b.fit import MODELS, checked_fit, preflight
from smfvi_ft.m5b.scoring import score


def _lock():
    torch.use_deterministic_algorithms(True)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("Each worker must use one thread")


def _key(case, width):
    return f"{case.tissue}_q{case.factor}_m{width}_f{case.fold}_s{case.seed}"


def _plan(job):
    result = {}
    for case in cases(*job):
        for width in WIDTHS:
            x = case.release(width)
            result[_key(case, width)] = dict(
                tissue=case.tissue, fold=case.fold, seed=case.seed, factor=case.factor,
                width=width, p_ov=width / TOTAL, native_um=x.b_pitch, coarse_um=x.a_pitch,
                source=case.audit, preflight=preflight(x))
    return result


def _run(job, checks):
    frozen = []
    for case in cases(*job):
        for width in WIDTHS:
            name = _key(case, width)
            rec = checks[name]
            if rec["source"] != case.audit:
                raise ValueError("Source changed between phases")
            x, predictions, canary = checked_fit(case, width, rec["preflight"])
            frozen.append((name, case, x, predictions, canary))
    # Freeze BOTH masks and BOTH resolutions on the fold before scoring any of them.
    for name, case, x, predictions, canary in frozen:
        metrics, evidence, maps = score(case, x, predictions)
        yield name, dict(canary=canary, evidence=evidence, metrics=metrics), x.b_xy, maps


def _worker(job, checks):
    return list(_run(job, checks))


def _store(obj, path):
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(blob, compresslevel=6, mtime=0))
    tmp.replace(path)


def _maps(path, collected):
    arrays = {}
    for key, items in sorted(collected.items()):
        if sorted(items) != list(range(5)):
            raise ValueError("Missing query map")
        coords = np.vstack([items[f][0] for f in range(5)])
        values = np.concatenate([items[f][1] for f in range(5)])
        fold = np.repeat(np.arange(5, dtype=np.int8), [len(items[f][0]) for f in range(5)])
        if len(np.unique(coords, axis=0)) != len(coords):
            raise ValueError("Overlapping query maps")
        arrays[key + "_xy"] = coords
        arrays[key + "_values"] = values
        arrays[key + "_fold"] = fold
    np.savez_compressed(path, **arrays)


def _run_rows(plans, records):
    for key, rec in records.items():
        plan = plans[key]
        meta = {k: v for k, v in plan.items() if k not in ("source", "preflight")}
        c, e = rec["canary"], rec["evidence"]
        check = plan["preflight"]["certificate"]
        for method in MODELS:
            values = rec["metrics"][method].copy()
            markers = json.dumps(values.pop("marker_r"), sort_keys=True, allow_nan=False)
            yield dict(run=key, **meta, model=method, n_a=check["n_a"], n_b=check["n_b"],
                       hidden=TOTAL - plan["width"], n_scored=e["n_scored"], **values,
                       marker_r=markers, max_abs_diff=c["max_abs_diff"], n_landmarks=len(e["landmark_ids"]),
                       landmarks_sha256=e["landmarks_sha256"], truth_sha256=e["truth_sha256"],
                       allowed_sha256=c["allowed_sha256"], design_sha256=check["design_sha256"],
                       prediction_sha256=c["predictions"][method])


def measure(out):
    """One global barrier separates the pre-training phase from all training."""
    detail = out / "m5b"
    detail.mkdir(parents=True, exist_ok=True)
    jobs = list(product(TISSUES, range(5), SEEDS))
    plans, records, collected = {}, {}, {}
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_lock) as pool:
        batches = list(pool.map(_plan, jobs))
        for batch in batches:
            plans.update(batch)
        if len(plans) != len(jobs) * len(WIDTHS) * len(FACTORS):
            raise ValueError("Incomplete preflight")
        _store(plans, detail / "pretraining.json.gz")
        for batch in pool.map(_worker, jobs, batches):
            for name, record, xy, maps in batch:
                records[name] = record
                if maps is not None:
                    p = plans[name]
                    group = f"{p['tissue']}_q{p['factor']}_m{p['width']}"
                    collected.setdefault(group, {})[p["fold"]] = (xy, maps)
    if set(plans) != set(records):
        raise ValueError("Incomplete paired runs")
    _store(records, detail / "evidence.json.gz")
    _maps(detail / "marker_maps.npz", collected)
    rows = list(_run_rows(plans, records))
    with (out / "m5b_registered_superres_runs.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Two synthetic poisoned-target refits")
    mode.add_argument("--summarize-only", action="store_true", help="Recompute statistics from frozen runs")
    mode.add_argument("--measure-only", action="store_true", help="Produce fits and scores without summaries")
    args = parser.parse_args()
    _lock()
    if args.smoke:
        for q in FACTORS:
            case = synthetic_case(factor=q)
            check = preflight(case.release(8))
            _, _, receipt = checked_fit(case, 8, check, epochs=3)
            print(f"{q}x{q} synthetic maximum absolute difference {receipt['max_abs_diff']}")
        return
    if not args.summarize_only:
        measure(args.out)
    if not args.measure_only:
        from smfvi_ft.m5b.analysis import publish
        publish(args.out)


if __name__ == "__main__":
    main()
