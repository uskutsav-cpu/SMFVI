#!/usr/bin/env python3
"""Record or check SHA-256 digests for the immutable M5 results, proofs and figure."""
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
from hashlib import file_digest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/m5"
LEDGER = DATA / "SHA256SUMS"


def material():
    files = [ROOT / "formal/IdentifiabilityResolution.lean", ROOT / "M5_PROTOCOL.md"]
    files.extend(p for p in DATA.iterdir() if p.suffix in {".md", ".gz", ".json", ".csv"})
    files.extend((ROOT / "results/figures").glob("fig8_m5_identifiability_resolution.*"))
    rows = []
    for path in sorted(files):
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        rows.append(f"{digest}  {path.relative_to(ROOT).as_posix()}\n")
    return "".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update the results manifest after a reproduction")
    args = parser.parse_args()
    computed = material()
    if args.write:
        LEDGER.write_text(computed)
    if LEDGER.read_text() != computed:
        raise ValueError("M5 released bytes do not match SHA256SUMS")
    print("Verified", len(computed.splitlines()), "M5 files")


if __name__ == "__main__":
    main()
