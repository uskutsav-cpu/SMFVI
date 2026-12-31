"""Shared constants, one-thread checks and deterministic serialization."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info

ROOT = Path(__file__).resolve().parents[3]
RESULT = ROOT / "results/m6"
CLINICAL = ROOT / "data/m6_clinical"
CACHE = ROOT / "data/m6_cache"
COMPACT = ROOT / "data/gse293065_compact"
LOCK = ROOT / "results/m6_locked_signatures.json"
PROVENANCE = ROOT / "results/m6_cohort_provenance.json"
SEEDS = (17, 29, 43)
OFFICIAL = ("SpaMosaic", "MEFISTO", "scVI", "MISO")
METHODS = ("SMFVI_GF", *OFFICIAL, "PCA")
CONTROL = ("CCNB2", "CDK1", "CENPF", "MCM7", "MKI67", "PCNA", "TOP2A", "UBE2C")
PRIMARY = "Primary"
LUNG = "Lung_Metastasis"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def threads():
    pools = {p["prefix"]: p["num_threads"] for p in threadpool_info()}
    check(all(p["num_threads"] in {1, None} for p in threadpool_info()), "threaded BLAS")
    check(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "threaded torch")
    return dict(pools, torch=1, interop=1)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def fingerprint(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def records(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows):
    rows = list(rows)
    check(rows, f"no records for {path}")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        for row in rows:
            check(row.keys() == rows[0].keys(), f"incomplete record in {path}")
            out.writerow(row)


def zscore(x, axis=0, floor=1e-8):
    a = np.asarray(x, dtype=np.float64)
    return (a - a.mean(axis, keepdims=True)) / np.maximum(a.std(axis, keepdims=True), floor)
