#!/usr/bin/env python3
"""Verify the smoke tests from a second independent installation on the same host."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smfvi_ft.m2.audit import smoke_receipts
from smfvi_ft.m2.cache import file_sha, read
from smfvi_ft.m2.protocol import CACHE, RESULTS, ROOT, require


def compare(second):
    runtime = Path(".venv/m2/source_receipt.json")
    require(not (ROOT / runtime).samefile(second / runtime), "install the second environment separately")
    require(file_sha(ROOT / runtime) == file_sha(second / runtime), "changed runtime")
    receipts = smoke_receipts()
    rows = []
    for method in sorted(receipts):
        first = CACHE / "smoke" / (method + ".npz")
        other = second / "archives/m2/smoke" / (method + ".npz")
        require(not first.samefile(other), "independent replay required")
        m, _ = read(first)
        alt, _ = read(other)
        original_time, replay_time = m.pop("elapsed_s"), alt.pop("elapsed_s")
        require(m == alt and m["smoke"], f"nonidentical smoke payload or environment for {method}")
        rows.append(dict(route=method, model=m["model"], input_sha256=m["input_sha256"],
                         payload_sha256=m["payload_sha256"], repeat_payload_sha256=alt["payload_sha256"],
                         runtime_sha256=m["runtime_sha256"], first_file_sha256=file_sha(first),
                         repeat_file_sha256=file_sha(other), first_s=original_time, repeat_s=replay_time))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("second_root", type=Path)
    cases = compare(ap.parse_args().second_root)
    with (RESULTS / "smoke_repeat.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    print(f"{len(cases)} independent smoke payloads matched byte for byte")
