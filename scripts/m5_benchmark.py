#!/usr/bin/env python3
"""Leakage-tested M5 panel expansion. Cache one complete, scored result per fit."""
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
import sys
import time
from dataclasses import replace
from pathlib import Path

from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.benchmark import run_case
from smfvi_ft.m5.cohorts import (
    COARSEN,
    HELD_OUT_FINE,
    PAIRS,
    coarsened_case,
    cross_case,
    donor_cases,
)


def cases(study, atlas, slides):
    if study in ("cross", "official"):
        names = slides or list(dict.fromkeys((*HELD_OUT_FINE, *PAIRS)))
        for slide in names:
            yield cross_case(atlas, slide)
    elif study == "whole":
        for slide in slides or HELD_OUT_FINE:
            if slide not in HELD_OUT_FINE:
                raise ValueError("Whole-section sensitivity uses the frozen fine holdouts")
            yield replace(cross_case(atlas, slide, size=None), study="whole")
    elif study == "coarsen":
        for name in COARSEN:
            for fold in range(5):
                for q in (2, 3, 4):
                    yield coarsened_case(name, fold, q)
    elif study == "donor":
        yield from donor_cases()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", nargs="+", choices=("cross", "coarsen", "donor", "official", "whole"),
                        default=("coarsen", "cross", "donor"))
    parser.add_argument("--slides", nargs="+", choices=PAIRS)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--cache", type=Path, default=ROOT / "archives/m5")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--verify", action="store_true",
                        help="Rebuild designs and check frozen operator hashes when resuming")
    parser.add_argument("--refresh", action="store_true",
                        help="Verify previous designs and recompute stale fits")
    args = parser.parse_args()
    if set(args.study) & {"cross", "official", "whole"} and not args.atlas:
        parser.error("Cross-platform runs require --atlas pointing to full_smfvi_81")
    with threadpool_limits(limits=1):
        if (torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
                or any(p["num_threads"] not in (1, None) for p in threadpool_info())):
            raise RuntimeError("A numerical backend is not single-threaded")
        for study in args.study:
            mosaic = args.cache / "spamosaic" if study == "official" else None
            for case in cases(study, args.atlas, args.slides):
                start = time.monotonic()
                for key in run_case(case, args.cache, mosaic=mosaic, force=args.force,
                                    verify=args.verify, refresh=args.refresh):
                    print(study, key, round(time.monotonic() - start, 2), flush=True)
                    start = time.monotonic()
                del case
                gc.collect()


if __name__ == "__main__":
    main()
