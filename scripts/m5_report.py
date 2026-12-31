#!/usr/bin/env python3
"""Build all paired M5 evidence tables from verified completed checkpoints."""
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
import importlib.metadata
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.analysis import BOOT_SEED, BOOTSTRAPS, METRICS
from smfvi_ft.m5.design import BAND_ORDER, HEAT_ORDER, K, PCS, REGULARIZE, SCENARIO
from smfvi_ft.m5.evidence import assemble, require, write_json, write_table
from smfvi_ft.m5.fit import EPOCHS, METHODS
from smfvi_ft.m5.publication import material


def program_summary(output, designs):
    scores = pd.read_csv(output / "program_scores.csv.gz")
    grid = pd.read_csv(output / "program_frontier.csv.gz")
    x = designs[designs.study == "cross"].set_index("run")
    require(set(scores.run) == set(x.index) and len(scores) == 1500 and len(grid) == 76800,
            "Unmatched real program sweep")
    for k in ("allowed_sha256", "truth_sha256", "width", "slide", "unit", "seed"):
        require((scores[k].to_numpy() == x.loc[scores.run, k].to_numpy()).all(), "Changed " + k)
    require(not scores.duplicated(["run", "programs"]).any(), "Duplicated program run")
    lookup = ["slide", "seed", "programs"]
    critical = (grid[grid.identifiable].groupby(lookup).width.min()
                .rename("first_identifiable_width").reset_index())
    require(len(critical) == 300, "Unresolved full program panel")
    check = grid.merge(critical, on=lookup, validate="m:1")
    require((check.identifiable == (check.width >= check.first_identifiable_width)).all(),
            "Failed monotonicity check")
    scores["operator_and_data"] = scores.feasible & scores.operator_pass
    metrics = [*METRICS, "field_rms"]
    grouped = ["programs", "width"]
    means = (scores.groupby([*grouped, "unit", "slide"])[metrics].mean()
             .groupby(level=[0, 1, 2]).mean().groupby(level=[0, 1]).mean())
    counts = scores.groupby(grouped).agg(n=("run", "size"), identifiable=("identifiable", "sum"),
                                        operator_pass=("operator_pass", "sum"), feasible=("feasible", "sum"),
                                        both=("operator_and_data", "sum"), median_gain=("gain", "median"),
                                        median_noise_floor=("minimum_observation_noise", "median"))
    require((counts.n == 75).all(), "Missing programs")
    write_table(output / "program_thresholds.csv", critical)
    write_table(output / "program_summary.csv", counts.join(means).reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "archives/m5")
    parser.add_argument("--out", type=Path, default=ROOT / "results/m5")
    args = parser.parse_args()
    designs, scores, summary, tests = assemble(args.cache, args.out)
    program_summary(args.out, designs)
    env = {k: importlib.metadata.version(k) for k in ("torch", "numpy", "scipy", "matplotlib",
                                                       "threadpoolctl", "pandas", "scikit-learn")}
    metadata = dict(python=sys.version.split()[0], libraries=env,
                    model="SMFVI_GF", c1_guardrail=True, epochs=EPOCHS, local_methods=METHODS,
                    k=K, pcs=PCS, heat_order=HEAT_ORDER, jackson_order=BAND_ORDER,
                    source_design=dict(SCENARIO, rcond=REGULARIZE),
                    gene_programs=dict(SCENARIO, radius=float(np.sqrt(304)), rcond=0.),
                    bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED, family_size=len(tests),
                    designs=len(designs), method_evaluations=len(scores),
                    threads={name: int(os.environ[name]) for name in
                             ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS")},
                    torch_threads=[torch.get_num_threads(), torch.get_num_interop_threads()])
    write_json(args.out / "protocol.json", metadata)
    (args.out / "REPORT.md").write_text(material(args.out))
    print(f"{len(designs)} designs, {len(scores)} method scores, {len(summary)} aggregate rows")


if __name__ == "__main__":
    main()
