#!/usr/bin/env python3
"""Recompute the recorded Cox specifications in a second software stack."""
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
from importlib.metadata import version
from pathlib import Path

from lifelines.utils import concordance_index
import numpy as np
from statsmodels.duration.hazard_regression import PHReg

from smfvi_ft.m6.common import CACHE, RESULT, check, records, table, threads
from smfvi_ft.m6.lock import require_commit


def crosscheck(inputs, fits):
    samples = records(inputs)
    output = []
    for r in records(fits):
        key = {k: r[k] for k in ("cohort", "signature", "model")}
        names = ["score"]+[k for k in r["adjusted_for"].split("+") if k]
        rows = [s for s in samples if s["cohort"] == r["cohort"] and s["signature"] == r["signature"]
                and all(s[k] for k in names)]
        t = np.array([s["time"] for s in rows], float)
        e = np.array([s["event"] for s in rows], int)
        check(len(rows) == int(r["n"]) and e.sum() == int(r["deaths"]), "complete-case discrepancy")
        entry = dict(**key, n=len(rows), deaths=e.sum(), statsmodels=version("statsmodels"),
                     lifelines=version("lifelines"), status=r["status"], abs_beta=None, abs_se=None,
                     abs_p=None, abs_fitted_c=None, abs_fixed_c=None)
        if r["status"] == "ok":
            design = np.array([[s[k] for k in names] for s in rows], float)
            res = PHReg(t, design, status=e, ties="efron", missing="raise").fit(disp=False, maxiter=100)
            linear = design @ res.params
            # lifelines takes predicted survival in the high direction.
            fitted = concordance_index(t, -linear, e)
            fixed = concordance_index(t, -design[:, 0], e)
            differences = dict(abs_beta=abs(res.params[0]-float(r["beta"])),
                               abs_se=abs(res.bse[0]-float(r["se"])),
                               abs_p=abs(res.pvalues[0]-float(r["p"])),
                               abs_fitted_c=abs(fitted-float(r["c_index"])),
                               abs_fixed_c=abs(fixed-float(r["fixed_c"])))
            check(all(np.isfinite(d) and d < 2e-6 for d in differences.values()),
                  f"Independent comparison failed {key}, {differences}")
            entry.update(differences)
        output.append(entry)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-commit", required=True)
    args = parser.parse_args()
    require_commit(args.lock_commit)
    threads()
    path = CACHE/"clinical"/"models.csv"
    fits = RESULT/"cox.csv"
    rows = crosscheck(path, fits)
    output = RESULT/"model_agreement.csv"
    if output.exists():
        output = CACHE/"clinical"/"model_agreement.csv"
    table(Path(output), rows)
    print(len(rows), "model specifications,", sum(r["status"] == "ok" for r in rows),
          "independently checked estimates")
    threads()


if __name__ == "__main__":
    main()
