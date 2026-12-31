#!/usr/bin/env python3
"""Evaluate the exact identifiability transition of real A-derived gene programs."""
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
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.benchmark import _store, load
from smfvi_ft.m5.cohorts import PAIRS, WIDTHS, cross_case
from smfvi_ft.m5.evidence import require, write_table
from smfvi_ft.m5.phase import SEEDS
from smfvi_ft.m5.programs import PROGRAMS, experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "archives/m5")
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/m5")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    dest = args.cache / "programs"
    dest.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    records, future = [], []
    for slide in PAIRS:
        paths = {seed: dest / f"{slide}_{seed}.json.gz" for seed in SEEDS}
        case = None
        for seed, path in paths.items():
            if not path.exists() or args.force:
                if case is None:
                    case = cross_case(args.atlas, slide)
                _store(experiment(case, seed), path)
            result = load(path)
            records.extend(result["assays"])
            future.extend(result["frontier"])
            print(slide, seed, len(records), flush=True)
        del case
    df, grid = pd.DataFrame(records), pd.DataFrame(future)
    axes = ["slide", "seed", "programs", "width"]
    n = len(PAIRS) * len(SEEDS) * len(PROGRAMS)
    for table, width in ((df, len(WIDTHS)), (grid, max(WIDTHS))):
        require(len(table) == n * width and not table.duplicated(axes).any(), "Incomplete program grid")
    match = df.merge(grid, how="left", on=axes + ["unit", "library_sha256", "identifiable",
                                                 "operator_pass", "gain", "bound"],
                     validate="1:1")
    require(match["rank"].notna().all(), "Performance and frontier disagree")
    require(len(df[df.replay]) == 300 and (df.loc[df.replay, "max_abs_diff"] == 0.).all(),
            "Missing program poison replay")
    write_table(args.out / "program_frontier.csv.gz", grid)
    write_table(args.out / "program_scores.csv.gz", df)


if __name__ == "__main__":
    main()
