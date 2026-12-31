#!/usr/bin/env python3
"""Reproduce the complete M5 controlled identifiability experiment."""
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
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5 import phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/m5")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(phase.sweep())
    axes = ["factor", "overlap", "family", "noise", "seed"]
    if frame.duplicated(axes).any() or frame.shape[0] != (
        len(phase.FACTORS) * len(phase.WIDTHS) * len(phase.FAMILIES)
        * len(phase.NOISE) * len(phase.SEEDS)
    ):
        raise ValueError("Incomplete phase grid")
    payload = frame.to_csv(index=False, float_format="%.12g").encode()
    (out / "phase_diagram.csv.gz").write_bytes(gzip.compress(payload, mtime=0))
    summary = dict(factors=phase.FACTORS, widths=phase.WIDTHS, seeds=phase.SEEDS,
                   families=phase.FAMILIES, noise=phase.NOISE, tolerance=phase.TOLERANCE,
                   cells=len(frame), fields=int(frame.n_fields.sum()),
                   identifiable=int(frame.identifiable.sum()), certified=int(frame.certified.sum()),
                   attainable=int(frame.attainable.sum()),
                   worst_noise_excess=max(0., float((frame.cancellation_noise - frame.noise).max())),
                   bound_violations=int((frame.max_error > frame.bound + 1e-10).sum()),
                   worst_kernel_residual=float(frame.witness_residual.max()),
                   worst_identified_clean_error=float(
                       frame.loc[frame.identifiable & (frame.noise == 0), "max_error"].max()))
    (out / "phase_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, tuple)}))


if __name__ == "__main__":
    main()
