#!/usr/bin/env python3
"""Audit the M6 release offline, with optional local model-cache verification."""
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

from smfvi_ft.m6.common import threads
from smfvi_ft.m6.replay import verify


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-states", action="store_true",
                        help="Rebuild patch profiles, centroids and patient folds from raw compact counts")
    parser.add_argument("--refit-domains", action="store_true",
                        help="Recompute every held-gene readout and canonical patch from cached embeddings")
    parser.add_argument("--check-graph", action="store_true",
                        help="Recompute sensitivity to the retired degree cutoff from cached embeddings")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-fits", action="store_true",
                       help="Also verify all 375 original local M6 checkpoints against their receipts")
    group.add_argument("--rebuilt-fits", action="store_true",
                       help="Check payloads for regenerated fits without requiring identical runtimes")
    args = parser.parse_args()
    threads()
    print(json.dumps(verify(refit=args.refit_states, caches=args.check_fits or args.rebuilt_fits,
                            original=not args.rebuilt_fits), indent=2))
    if args.refit_domains:
        from smfvi_ft.m6.replay import refit_domains
        print("Replayed", refit_domains(), "measurements")
    if args.check_graph:
        from smfvi_ft.m6.sensitivity import compare_graphs
        compare_graphs()
    threads()
