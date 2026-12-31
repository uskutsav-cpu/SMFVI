#!/usr/bin/env python3
"""Recheck the frozen M6 scores from raw clinical files in R, after the analysis."""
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
import csv
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from openpyxl import load_workbook

from smfvi_ft.m6 import replay
from smfvi_ft.m6.acquisition import Archive
from smfvi_ft.m6.common import CACHE, CLINICAL, PROVENANCE, RESULT, ROOT, check, records, sha, threads
from smfvi_ft.m6.lock import NAMES


def export_supplement(directory):
    """Pass the site fields in the discovery workbook to R via a second XLSX reader."""
    book = load_workbook(CLINICAL/"TARGET_OS_ClinicalData_Discovery_20230709.xlsx",
                         read_only=True, data_only=True)
    try:
        rows = book.worksheets[0].iter_rows(values_only=True)
        headings = list(next(rows))
        indices = [headings.index(name) for name in ("TARGET USI", "Primary tumor site",
                                                     "Specific tumor site")]
        with (directory/"sites.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("key", "broad", "specific"))
            for row in rows:
                if row[indices[0]]:
                    writer.writerow([row[j] for j in indices])
    finally:
        book.close()


def export_draws(directory):
    """Export zero-based indices and reference statistics. Rebuild the scores from scratch."""
    with np.load(RESULT/"matched_controls.npz", allow_pickle=False) as arrays:
        for cohort in ("TARGET-OS", "GSE21257"):
            with (directory/f"{cohort}.csv").open("w", newline="") as f:
                out = csv.writer(f)
                out.writerow(("gene", "average", "bin"))
                out.writerows(zip(*(arrays[cohort+"__"+k] for k in ("universe", "mean", "bin")),
                                  strict=True))
            for name in NAMES:
                key = cohort+"__"+name
                np.savetxt(directory/f"{key}.csv", arrays[key+"__draws"], fmt="%d", delimiter=",")
                columns = [arrays[key+"__wald_z"]]
                if cohort == "GSE21257":
                    columns.append(arrays[key+"__auc"])
                np.savetxt(directory/f"{key}.ref", np.column_stack(columns), delimiter=",")


def main(commit):
    archive = Archive(commit)
    archive.verify()
    provenance = json.loads(PROVENANCE.read_text())
    check(provenance["lock_commit"] == commit and replay.chronology() == archive.doc, "lock discrepancy")
    for name, expected in provenance["analysis_sha256"].items():
        check(sha(RESULT/name) == expected, f"changed analysis file {name}")
    local = CACHE/"clinical"
    check((local/"models.csv").exists(), "first replay m6_validate.py")
    with TemporaryDirectory(prefix="raw-check-", dir=local) as tmp:
        directory = Path(tmp)
        export_supplement(directory)
        export_draws(directory)
        subprocess.run(["Rscript", "--vanilla", "scripts/m6_raw_audit.R", str(directory)],
                       cwd=ROOT, check=True)
        path = directory/"raw_agreement.csv"
        rows = records(path)
        check(len(rows) == 16 and {(r["cohort"], r["signature"]) for r in rows} ==
              {(a, b) for a in ("TARGET-OS", "GSE21257") for b in NAMES}, "incomplete raw-file checks")
        check(all(0 <= float(v) < 2e-6 for r in rows for k, v in r.items()
                  if k.startswith("abs_") and v), "numerical discrepancy")
        dest = RESULT/path.name
        if dest.exists():
            dest = local/path.name
        shutil.copyfile(path, dest)
        print("R reconstruction agrees for 16 scores, 16,000 survival controls and 8,000 AUC controls.")
    threads()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-commit", required=True)
    threads()
    main(parser.parse_args().lock_commit)
