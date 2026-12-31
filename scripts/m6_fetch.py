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
import json
from urllib.parse import quote, urlencode

from smfvi_ft.m6.acquisition import Archive
from smfvi_ft.m6.common import check, threads
from smfvi_ft.m6.cohorts import (DICTIONARY, DISCOVERY, VALIDATION, api_rows,
                                 gdc_inventory, verified_file)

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


API = "https://api.gdc.cancer.gov/"
FIELDS = ("file_id,file_name,md5sum,file_size,data_type,access,analysis.workflow_type,"
          "associated_entities.entity_submitter_id,cases.submitter_id,cases.samples.submitter_id,"
          "cases.samples.sample_type,cases.samples.tissue_type")


def search(archive, endpoint, terms, name, **extra):
    filters = [{"op": "in", "content": {"field": key, "value": [value]}}
               for key, value in terms.items()]
    params = dict(filters=json.dumps({"op": "and", "content": filters}, separators=(",", ":")),
                  format="JSON", size=1000, **extra)
    url = API + endpoint + "?" + urlencode(params, quote_via=quote)
    archive.get(name, url)
    return api_rows(name)


def gdc_file(archive, record, name):
    check(record["access"] == "open", "only open GDC files")
    url = API+"data/"+record["file_id"]
    old = archive.book["downloads"].get(name)
    if old:
        path = archive.get(name, old["url"])
    else:
        path = archive.get(name, url, optional=True, minimum=record["file_size"])
        if path is None:
            path = archive.get(name, url+"?related_files=false", minimum=record["file_size"])
    return verified_file(record, path)


def gdc_fallback(archive):
    """Official harmonized records. Use the exact filters recorded in the release."""
    project = {"project.project_id": "TARGET-OS"}
    cases = search(archive, "cases", project, "TARGET-OS.cases.json", expand="demographic,diagnoses,samples")

    def files(data_type, name):
        return search(archive, "files", {"cases.project.project_id": "TARGET-OS", "data_type": data_type},
                      name, fields=FIELDS)

    star = files("Gene Expression Quantification", "TARGET-OS.expression_files.json")
    clinical = files("Clinical Supplement", "TARGET-OS.clinical_files.json")
    search(archive, "cases", project, "TARGET-OS.follow_ups.json", fields="submitter_id,follow_ups.days_to_follow_up")
    selected, _ = gdc_inventory({s["submitter_id"]: s for s in cases}, star)
    check(len(selected) >= 80, "insufficient primary tumors with STAR counts")
    for name in (DICTIONARY, DISCOVERY, VALIDATION):
        record, = [r for r in clinical if r["file_name"] == name]
        gdc_file(archive, record, name)
    for rec in sorted(star, key=lambda row: row["file_id"]):
        gdc_file(archive, rec, rec["file_id"]+".star.tsv")
    print("Verified GDC primary tumors", len(selected), flush=True)


def get_sources(archive):
    if archive.expected:
        # Exact replay. Do not replace a failed endpoint from the original run
        # with another version or a different annotation during verification.
        for name, item in archive.expected.items():
            print("Verifying", name, flush=True)
            archive.get(name, item["url"])
        return archive.verify()

    missing = []
    for category, names in XENA_FILES.items():
        print("Checking", category, flush=True)
        path = archive.first([(s, XENA+s) for s in names],
                             minimum=100000 if category in {"mapping", "expression"} else 100)
        if not path:
            missing.append(category)
        print(path.name if path else "Fallback required", flush=True)

    print("Checking GEO", flush=True)
    archive.get(ARRAY.split("/")[-1], GEO+ARRAY, minimum=100000)
    gpl = archive.first([(s.split("/")[-1], GEO+s) for s in PLATFORM], minimum=100000)
    print(gpl.name if gpl else "Platform fallback required", flush=True)
    if missing:
        gdc_fallback(archive)
    return archive.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-commit", required=True)
    args = parser.parse_args()
    threads()
    book = get_sources(Archive(args.lock_commit))
    for name, entry in book["downloads"].items():
        print(name, entry["bytes"], entry["sha256"])
