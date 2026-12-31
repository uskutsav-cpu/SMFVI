#!/usr/bin/env python3
"""Build patient-independent per-section patch profiles and held-gene diagnostics."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from smfvi_ft.m2.protocol import digest
from smfvi_ft.m6.common import (CACHE, METHODS, RESULT, SEEDS, check, fingerprint, records, sha, threads)
from smfvi_ft import sparse_diffusion
from smfvi_ft.m6 import smfvi_fast_ops, spatial_eval, spatial_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--gsm", action="append")
    args = parser.parse_args()
    threads()
    modules = [smfvi_fast_ops, spatial_eval, spatial_data, sparse_diffusion]
    version = fingerprint({m.__name__: sha(Path(m.__file__)) for m in modules})
    for method in (args.method or METHODS):
        path = CACHE / "patches" / method
        path.mkdir(exist_ok=True, parents=True)
        for row in records(RESULT / "input_manifest.csv"):
            gsm = row["gsm"]
            if args.gsm and gsm not in args.gsm:
                continue
            file = path / f"{gsm}.npz"
            fits = [] if method == "PCA" else [
                sha(CACHE / method / f"{gsm}_{s}.npz") for s in SEEDS]
            key = fingerprint([version, row, method, fits])
            if file.exists():
                with np.load(file, allow_pickle=False) as f:
                    d = dict(f)
                record = json.loads(str(d.pop("metadata")))
                if record["key"] == key:
                    check(record["sha256"] == digest(d), "stale patches")
                    continue
            data, stats, seeds, receipts = spatial_eval.evaluate(row, method)
            record = dict(stats=stats, seeds=seeds, fits=receipts, key=key, sha256=digest(data),
                          sparse_sha256=sha(Path(sparse_diffusion.__file__)))
            temp = file.with_suffix(".tmp.npz")
            np.savez_compressed(temp, metadata=json.dumps(record, sort_keys=True, allow_nan=False), **data)
            temp.replace(file)
            print(method, gsm, "patches", stats["patches"], "coverage", round(stats["coverage"], 3),
                  "held genes", seeds[0]["measured"], flush=True)
    threads()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
