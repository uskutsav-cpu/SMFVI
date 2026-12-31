#!/usr/bin/env python3
"""Freeze discovery before external access. With a lock present this is read-only."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from smfvi_ft.m6.common import LOCK
from smfvi_ft.m6.lock import create_lock, envelope, read_lock, verify_document


if __name__ == "__main__":
    if LOCK.exists():
        doc = read_lock()
        print("Verified existing lock", doc["sha256"])
    else:
        from smfvi_ft.m6.discovery import assemble
        from smfvi_ft.m6 import replay
        from smfvi_ft.m6.sensitivity import compare_graphs
        weights = assemble()
        compare_graphs()
        candidate = envelope(weights)
        verify_document(candidate)
        print("Verified full cached fits", replay.receipts(caches=True), flush=True)
        print("Verified embeddings to patches", replay.refit_domains(), flush=True)
        print("Verified donor readouts", replay.readout(), flush=True)
        print("Verified state tests", replay.signatures(candidate), flush=True)
        print("Rebuilt states from compact spots", replay.atlas(candidate, refit=True), flush=True)
        doc = create_lock(weights)
        print("Wrote discovery-only lock", doc["sha256"])
