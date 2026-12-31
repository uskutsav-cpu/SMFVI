#!/usr/bin/env python3
"""Test the assumed label-noise radius using only coarse training labels."""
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.benchmark import _store, key, load
from smfvi_ft.m5.cohorts import (
    COARSEN,
    PAIRS,
    WIDTHS,
    _load_assay,
    coarsened_case,
    donor_cases,
)
from smfvi_ft.m5.design import SCENARIO, grouped, source_design, standardize
from smfvi_ft.m5.panels import Panel, digest
from smfvi_ft.m5.phase import SEEDS


def source_records(study, atlas):
    if study == "cross":
        for source in sorted(set(PAIRS.values())):
            a, pitch = _load_assay(atlas, source)
            for slide, partner in PAIRS.items():
                if partner == source:
                    for seed in SEEDS:
                        for width in WIDTHS:
                            yield key(study, slide, -1, pitch, seed, width), a, pitch, None
            del a
    elif study == "coarsen":
        for slide in COARSEN:
            for fold, seed in enumerate(SEEDS):
                for q in (2, 3, 4):
                    c = coarsened_case(slide, fold, q)
                    yield key(study, slide, fold, c.pitch_a, seed, 128), c.a, c.pitch_a, None
    elif study == "donor":
        for c in donor_cases():
            for seed in SEEDS:
                yield key(study, c.slide, -1, c.pitch_a, seed, len(c.fixed.overlap)), c.a, c.pitch_a, c.sections


def audit(run, a, pitch, sections):
    panel = Panel(**run["panel"])
    ax = a.read(panel.overlap)
    ay = a.read(panel.hidden)
    if sections is None:
        sections = np.zeros(len(a.xy), dtype=np.int32)
    field, inverse, _ = source_design(ax, a.xy, pitch, sections)
    check = run["preflight"]
    if not (len(ay) == run["n_a"] and pitch == run["pitch_a"] and inverse.rank == check["rank"]
            and inverse.retained == check["retained_rank"]
            and abs(inverse.cutoff - check["cutoff"]) < 1e-12
            and field.graph.normalized.nnz == check["a_edges"]):
        raise ValueError("Source design drifted since the masked preflight")
    y = grouped(np.log1p(ay), sections, standardize) / np.sqrt(len(ay))
    residuals = inverse.minimum_source_noise(y, radius=SCENARIO["radius"])
    unconstrained = y - inverse.left[:, :inverse.rank] @ (inverse.left[:, :inverse.rank].T @ y)
    floor = np.linalg.norm(unconstrained, axis=0)
    if not (np.all(floor <= residuals + 1e-10)
            and np.all(residuals <= np.linalg.norm(y, axis=0) + 1e-10)):
        raise ArithmeticError("Inconsistent source feasibility calculation")
    return dict(run=run["run"], design_sha256=run["design_sha256"], hidden=panel.hidden,
                unconstrained=floor.tolist(), minimum_source_noise=residuals.tolist(),
                source_sha256=digest(ax, ay, a.xy, sections, pitch, panel.overlap, panel.hidden))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "archives/m5")
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--study", nargs="+", choices=("cross", "coarsen", "donor"),
                        default=("cross", "coarsen", "donor"))
    args = parser.parse_args()
    out = args.cache / "source_audit"
    out.mkdir(parents=True, exist_ok=True)
    for study in args.study:
        for i, (name, a, pitch, sections) in enumerate(source_records(study, args.atlas), 1):
            run = load(args.cache / study / (name + ".json.gz"))
            _store(audit(run, a, pitch, sections), out / (name + ".json.gz"))
            if i % 25 == 0:
                print(study, i, flush=True)
        print(study, "complete", flush=True)


if __name__ == "__main__":
    main()
