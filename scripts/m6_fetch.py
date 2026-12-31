#!/usr/bin/env python3
"""Fetch public M6 inputs after validating the commit that added the signature lock."""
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

from smfvi_ft.m6.acquisition import Archive
from smfvi_ft.m6.common import threads

XENA = "https://gdc-hub.s3.us-east-1.amazonaws.com/download/"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/"
XENA_FILES = {
    "expression": ("TARGET-OS.star_tpm.tsv.gz", "TARGET-OS.htseq_fpkm.tsv.gz",
                   "TARGET-OS.htseq_counts.tsv.gz"),
    "survival": ("TARGET-OS.survival.tsv",),
    "phenotype": ("TARGET-OS.GDC_phenotype.tsv.gz",),
    "mapping": ("gencode.v36.annotation.gtf.gene.probemap", "gencode.v22.annotation.gene.probeMap"),
}
ARRAY = "series/GSE21nnn/GSE21257/matrix/GSE21257_series_matrix.txt.gz"
PLATFORM = ("platforms/GPL10nnn/GPL10295/annot/GPL10295.annot.gz",
            "platforms/GPL10nnn/GPL10295/soft/GPL10295_family.soft.gz")


def get_sources(archive):
    if archive.expected:
        # Exact replay. Do not replace a failed endpoint from the original run
        # with another version or a different annotation during verification.
        for name, item in archive.expected.items():
            print("Verifying", name, flush=True)
            archive.get(name, item["url"])
        return archive.verify()

    for category, names in XENA_FILES.items():
        print("Checking", category, flush=True)
        path = archive.first([(s, XENA+s) for s in names],
                             minimum=100000 if category in {"mapping", "expression"} else 100)
        print(path.name if path else "Fallback required", flush=True)

    print("Checking GEO", flush=True)
    archive.get(ARRAY.split("/")[-1], GEO+ARRAY, minimum=100000)
    gpl = archive.first([(s.split("/")[-1], GEO+s) for s in PLATFORM], minimum=100000)
    print(gpl.name if gpl else "Platform fallback required", flush=True)
    return archive.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-commit", required=True)
    args = parser.parse_args()
    threads()
    book = get_sources(Archive(args.lock_commit))
    for name, entry in book["downloads"].items():
        print(name, entry["bytes"], entry["sha256"])
