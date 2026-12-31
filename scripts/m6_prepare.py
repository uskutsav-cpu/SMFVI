#!/usr/bin/env python3
"""Audit frozen GSE293065 inputs, write label-free tensors and index cache coverage."""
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
from collections import Counter
from pathlib import Path
import csv
import gzip
import re
import urllib.request

import numpy as np

from smfvi_ft.m2.protocol import digest
from smfvi_ft.m6.common import (CACHE, CLINICAL, COMPACT, LOCK, RESULT, ROOT, PRIMARY, LUNG, OFFICIAL,
                                check, dump, records, sha, table, threads)
from smfvi_ft.m6.spatial_data import assay, manifest, panel_names, prepare

GEO_URL = ("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE293nnn/GSE293065/matrix/"
           "GSE293065_series_matrix.txt.gz")
GEO_SHA = "5651f9d66f627c5c1d38802ef4c6327ade85bbdc3c569611eecafcd86ccea3ce"
SITE = {"Primary bone osteosarcoma": PRIMARY,
        "Lung metastatic osteosarcoma": LUNG,
        "Lymph node metastatic osteosarcoma": "LN_Metastasis",
        "Heart metastatic osteosarcoma": "Cardiac_Metastasis",
        "Soft-tissue local osteosarcoma relapse": "SoftTissue_Relapse",
        "Soft-tissue local periprosthetic osteosarcoma relapse": "SoftTissue_Relapse"}


def metadata():
    CLINICAL.mkdir(parents=True, exist_ok=True)
    path = CLINICAL / GEO_URL.split("/")[-1]
    if not path.exists():
        with urllib.request.urlopen(GEO_URL, timeout=90) as f:
            path.write_bytes(f.read())
    check(sha(path) == GEO_SHA, "GEO series bytes changed")
    with gzip.open(path, "rt") as f:
        fields = {r[0]: r[1:] for r in csv.reader(f, delimiter="\t") if r and r[0].startswith("!Sample_")}
    source = zip(*(fields["!Sample_" + k] for k in
                   ("geo_accession", "title", "source_name_ch1", "characteristics_ch1")), strict=True)
    workspace = {r["sample_accession"]: r for r in records(RESULT / "workspace_qc.csv")}
    compact = {r["sample_accession"]: r for r in manifest()["sections"]}
    rows = []
    for gsm, title, tissue, description in source:
        qc = workspace[gsm]
        match = re.fullmatch(r"(PT|MR|LR)([0-9]+)[AB]?", title)
        check(match and title == qc["sample_title"] and description == "tissue: " + tissue,
              f"GEO title or tissue mismatch for {gsm}")
        site = SITE[tissue]
        donor = f"STUDY_DONOR_{int(match[2]):02d}"
        metastatic = site.endswith("_Metastasis")
        check(donor == qc["donor_group"] and metastatic == (match[1] == "MR")
              and (site == PRIMARY) == (match[1] == "PT"), f"donor or lesion mismatch {gsm}")
        use = qc["status"] == "PASS"
        check(use == (gsm in compact), "inconsistent frozen exclusion")
        if use:
            s = compact[gsm]
            for key in ("donor_group", "matrix_sha256", "position_sha256", "in_tissue_spots"):
                check(str(s[key]) == qc[key], f"{gsm} {key}")
            check(s["observed_features"] == int(qc["frozen_feature_overlap"]), "gene mask changed")
        rows.append(dict(gsm=gsm, title=title, patient_id=donor, lesion_site=site,
                         is_metastatic=int(metastatic), spots=int(qc["in_tissue_spots"]),
                         included=int(use), exclusion=qc["failed_gates"],
                         primary_contrast=int(use and site in (LUNG, PRIMARY))))
    check(len(rows) == len(workspace) == len({r["gsm"] for r in rows}) == 26, "incomplete series")
    check(Counter(r["lesion_site"] for r in rows) ==
          {PRIMARY: 9, LUNG: 12, "LN_Metastasis": 1, "Cardiac_Metastasis": 1, "SoftTissue_Relapse": 3},
          "unexpected lesion composition")
    return rows


def inventory():
    """Only the osteosarcoma slice of the old cache. Never run an M2 task."""
    summary = {}
    for r in records(ROOT / "results/m2/artifact_index.csv"):
        if r["model"] not in OFFICIAL or not (r["dataset"] == "Osteo" or r["task"].startswith("patient")):
            continue
        name = r["task"] + "/" + r["model"]
        rec = summary.setdefault(name, dict(entries=0, largest_embedding=0, verified_local=0))
        file = ROOT / r["path"]
        if file.is_file():
            check(sha(file) == r["sha256"], "stale official archive")
            with np.load(file, allow_pickle=False) as raw:
                z = raw["latent"]
                check(len(z) == (int(r["n_query"]) or int(r["n_train"])) and
                      np.isfinite(z).all(), "bad official embedding")
            rec["verified_local"] += 1
        rec["entries"] += 1
        rec["largest_embedding"] = max(rec["largest_embedding"], int(r["n_query"]) or int(r["n_train"]))
    return summary


QC_HASH = "ac0e5d4702cc0eefb03debf8367f4f393b774bab61b7cd78945eaf8db1b6a630"
CROSSWALK_HASH = "acb49488d30c63e6924fbcff8e654b6c782c92ba5253632d17b953f498eab019"


def verify_workspace(reports):
    """Verify the distributable QC extract against the two original workspace CSVs."""
    qc = reports / "GSE293065_CONFIRMATORY_QC.csv"
    source = reports / "GSE293065_GEO_METADATA_CROSSWALK.csv"
    check(sha(qc) == QC_HASH and sha(source) == CROSSWALK_HASH, "updated source metadata")
    x = {r["sample_accession"]: r for r in records(source)}
    rows = records(RESULT / "workspace_qc.csv")
    check(len(x) == len(rows) == 26, "missing workspace records")
    for r, q in zip(rows, records(qc), strict=True):
        check(r == {k: q[k] for k in r}, "changed QC record")
        s = x[r["sample_accession"]]
        check(all(r[k] == s[k] for k in ("sample_title", "donor_group")), "crosswalk disagreement")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, help="Original large_data_scaling reports directory")
    args = parser.parse_args()
    if args.reports:
        verify_workspace(args.reports)
    if LOCK.exists():
        from smfvi_ft.m6.lock import read_lock
        read_lock()
    dest = CACHE / "replay" if LOCK.exists() else RESULT
    meta = metadata()
    directory = CACHE / "inputs"
    directory.mkdir(exist_ok=True, parents=True)
    table(dest / "sections.csv", meta)
    panels = panel_names()
    dump(dest / "gene_panels.json", dict(view_A=panels[0].tolist(), view_B=panels[1].tolist(),
                                         withheld=panels[2].tolist()))
    inputs = []
    for row in meta:
        if not row["included"]:
            continue
        gsm = row["gsm"]
        c, lib, mm = assay(gsm)
        check(len(c) == row["spots"], "spots changed")
        packed = prepare(c, lib, mm).pack()
        tmp = directory / f"{gsm}.tmp.npz"
        np.savez_compressed(tmp, **packed)
        tmp.replace(directory / f"{gsm}.npz")
        inputs.append(dict(gsm=gsm, n=len(packed["train"]), zero_library=len(c)-len(packed["train"]),
                           compact_sha256=sha(COMPACT / f"{gsm}.npz"),
                           input_sha256=digest(packed)))
    table(dest / "input_manifest.csv", inputs)
    for filename in ("sections.csv", "gene_panels.json", "input_manifest.csv"):
        check(sha(dest/filename) == sha(RESULT/filename), f"replay differs for {filename}")
    summary = dict(accession="GSE293065", url=GEO_URL, sha256=GEO_SHA,
                   manifest_sha256=sha(COMPACT / "manifest.json"),
                   workspace_extract_sha256=sha(RESULT / "workspace_qc.csv"),
                   source_workspace_qc_sha256=QC_HASH, source_crosswalk_sha256=CROSSWALK_HASH,
                   study="https://doi.org/10.1038/s41467-026-74603-x",
                   compact_spots=sum(r["spots"] for r in meta if r["included"]), spots=sum(i["n"] for i in inputs), eligible_sections=len(inputs),
                   patients=len({r["patient_id"] for r in meta if r["included"]}), threads=threads(),
                   M2_inventory=inventory(),
                   reuse="Joint osteo covers 14 x 150 spots. Patient files are query-only. "
                   "No previous fit matches the M6 full-spot, held-gene design.")
    dump(dest / "discovery_provenance.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
