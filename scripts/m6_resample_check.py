#!/usr/bin/env python3
"""Expand each paired bootstrap sample and check every reported interval endpoint."""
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
import gzip

from lifelines.utils import concordance_index
import numpy as np
from scipy.stats import rankdata

from smfvi_ft.m6.acquisition import Archive
from smfvi_ft.m6.common import CACHE, CLINICAL, RESULT, check, records, threads
from smfvi_ft.m6.lock import NAMES
from smfvi_ft.m6.replay import chronology


def case_labels():
    with gzip.open(CLINICAL/"GSE21257_series_matrix.txt.gz", mode="rt", encoding="utf-8-sig") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if row and row[0] == "!Sample_characteristics_ch1" and row[1].startswith("group: "):
                case = np.array(["No metastases" not in x for x in row[1:]])
                check(len(case) == 53 and case.sum() == 34, "incorrect GEO grouping")
                return case
    raise ValueError("GEO grouping missing")


def patient_indices(n, case, seed):
    """Replay the original random draws and expand their multiplicities to row indices."""
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    groups = [indices] if case is None else [indices[~case], indices[case]]
    out = np.empty((2000, n), int)
    for group in groups:
        k = len(group)
        reps = rng.multinomial(k, np.repeat(1/k, k), size=len(out))
        for j, multiplicities in enumerate(reps):
            out[j, group] = np.repeat(group, multiplicities)
    return out


def compare(cohort, rows, estimates, seed, case=None):
    observations = [r for r in rows if r["cohort"] == cohort]
    scores = {}
    for name in NAMES:
        same = [r for r in observations if r["signature"] == name]
        y = np.array([(float(r["time"]), int(r["event"])) for r in same])
        if name == NAMES[0]:
            t, e = y.T
            resamples = patient_indices(len(t), case, seed)
        check(np.array_equal(t, y[:, 0]) and np.array_equal(e, y[:, 1]), "row misalignment")
        v = np.array([float(r["score"]) for r in same])
        if case is None:
            scores[name] = np.array([concordance_index(t[r], -v[r], e[r]) for r in resamples])
        else:
            n = case.sum()
            ranks = rankdata(v[resamples], axis=1)
            scores[name] = (ranks[:, case].sum(1)-n*(n+1)/2)/(n*(len(case)-n))
    gaps = []
    for row in estimates:
        if int(row["seed"]) != seed:
            continue
        check(row["cohort"] == cohort and int(row["informative"]) == len(resamples), "bootstrap design")
        series = scores[row["signature"]]
        for field, v in (("fixed", series), ("minus_proliferation", series-scores["Proliferation"]),
                         ("gf_minus_score", scores["SMFVI_GF"]-series)):
            for suffix, val in zip(("_lo", "_hi"), np.percentile(v, [2.5, 97.5]), strict=True):
                gaps.append(abs(val-float(row[field+suffix])))
    check(len(gaps) == 48 and max(gaps) < 1e-12, "paired interval discrepancy")
    print(cohort, seed, len(gaps), "checked limits, largest absolute difference", max(gaps))


def main(commit):
    archive = Archive(commit)
    archive.verify()
    check(chronology() == archive.doc, "lock discrepancy")
    rows = records(CACHE/"clinical/models.csv")
    estimates = records(RESULT/"paired_discrimination.csv")
    check(len(estimates) == 24, "incomplete paired contrasts")
    compare("TARGET-OS", rows, estimates, 6011)
    compare("GSE21257", rows, estimates, 6012)
    compare("GSE21257", rows, estimates, 6013, case_labels())
    threads()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-commit", required=True)
    threads()
    main(parser.parse_args().lock_commit)
