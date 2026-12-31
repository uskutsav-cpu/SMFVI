#!/usr/bin/env python3
"""Run the signed M6 analysis once, then reproduce without rewriting published estimates."""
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
import json
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from smfvi_ft.m2.protocol import digest
from smfvi_ft.m6 import replay
from smfvi_ft.m6.acquisition import Archive, utc
from smfvi_ft.m6.common import CACHE, PROVENANCE, RESULT, ROOT, check, dump, records, sha, threads
from smfvi_ft.m6.validation import evaluate_clinical

PUBLIC = ("coverage.csv", "cox.csv", "logrank.csv", "km_curves.csv", "metastasis.csv",
          "roc.csv", "matched_null.csv", "paired_discrimination.csv", "matched_controls.npz",
          "validation_checks.json")


def cohort_index(c):
    """A single digest of the aligned analysis input. No row-level identifiers leave the cache."""
    use = c.validate()
    arrays = dict(ids=np.asarray(c.identifiers, dtype=str), genes=np.asarray(c.symbols, dtype=str),
                  months=c.months, deaths=c.deaths, expression=c.expression, **c.covariates)
    if c.case is not None:
        arrays["case"] = c.case
    return dict(patients=len(c.identifiers), overall_survival=int(use.sum()),
                deaths=int(c.deaths[use].sum()), symbols=len(c.symbols), aligned_sha256=digest(arrays),
                cases=int(c.case.sum()) if c.case is not None else None,
                covariate_nonmissing={k: int(np.isfinite(v[use]).sum()) for k, v in c.covariates.items()})


def check_outputs(doc, folder):
    check({p.name for p in folder.iterdir()} == set(PUBLIC), "unexpected output inventory")
    return dict(cox_models=replay.effects(folder), survival_scores=replay.km_consistency(folder),
                matched_gene_sets=replay.matched_controls(doc, folder))


def compare_csv(first, second):
    """Check numeric cells within roundoff, text and ordering exactly."""
    a, b = records(first), records(second)
    check(len(a) == len(b) and len(a) > 0, f"different row counts in {first.name}")
    largest = 0.
    for j, (left, right) in enumerate(zip(a, b, strict=True)):
        check(list(left) == list(right), f"column names or order changed in {first.name}")
        for key, value in left.items():
            if value == right[key]:
                continue
            where = f"{first.name} row {j+1} column {key}"
            try:
                x, y = float(value), float(right[key])
            except ValueError as exc:
                raise ValueError(f"non-numeric discrepancy in {where}") from exc
            check(np.isfinite([x, y]).all() and np.isclose(x, y, rtol=1e-8, atol=1e-8),
                  f"estimate changed in {where}")
            largest = max(largest, abs(y-x))
    return dict(rows=len(a), max_absolute_error=largest)


def compare_controls(first, second):
    checks, largest = 0, 0.
    with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
        check(set(a.files) == set(b.files), "control fields changed")
        for key in a.files:
            u, v = a[key], b[key]
            check(u.shape == v.shape and u.dtype.kind == v.dtype.kind, f"control shape changed {key}")
            if u.dtype.kind == "f":
                check(np.allclose(u, v, rtol=1e-8, atol=1e-8, equal_nan=True), f"control estimates {key}")
                finite = np.isfinite(u)
                if finite.any():
                    largest = max(largest, float(np.max(np.abs(u[finite]-v[finite]))))
            else:
                check(np.array_equal(u, v), f"control draws changed {key}")
            checks += 1
    return dict(arrays=checks, max_absolute_error=largest)


def replay_release(directory, provenance):
    saved = json.loads(PROVENANCE.read_text())
    for key in ("lock_commit", "lock_sha256", "lock_file_sha256", "cohort_counts", "checked"):
        check(provenance[key] == saved[key], f"released metadata changed {key}")
    diff = {}
    for name in PUBLIC:
        first, second = RESULT/name, directory/name
        check(sha(first) == saved["analysis_sha256"][name], f"published bytes changed {name}")
        if name.endswith(".csv"):
            diff[name] = compare_csv(first, second)
        elif name.endswith(".npz"):
            diff[name] = compare_controls(first, second)
        else:
            a, b = [json.loads(p.read_text()) for p in (first, second)]
            for k in ("lock_sha256", "univariate_crosschecks", "comparisons", "skipped", "nonestimable"):
                check(a[k] == b[k], f"changed validation diagnostics {k}")
            diff[name] = dict(independent_error=b["max_absolute_error"], software=b["software"])
    dump(CACHE/"clinical"/"reproduction.json", diff)
    print("Matched public estimates, random controls and aligned cohort digests", flush=True)


def publish(directory, provenance):
    """Publish an audited run. A rerun must never update an existing measurement."""
    for name in PUBLIC:
        dest = RESULT/name
        if dest.exists():
            check(sha(dest) == provenance["analysis_sha256"][name], f"refusing to overwrite {name}")
        else:
            shutil.copyfile(directory/name, dest)
    check(not PROVENANCE.exists(), "the clinical release already exists")
    dump(PROVENANCE, provenance)


def main(commit):
    archive = Archive(commit)
    archive.verify()
    # Keep interpretation of source-specific column names behind the Git boundary.
    from smfvi_ft.m6.cohorts import load_cohorts
    start = utc()
    cohorts, methods = load_cohorts(archive)
    counts = {c.name: cohort_index(c) for c in cohorts}
    print("Matched inputs", json.dumps(counts, sort_keys=True), flush=True)
    software = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "torch")}
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="validation-", dir=CACHE) as td:
        directory = Path(td)
        evaluate_clinical(archive.doc, cohorts, directory=directory)
        checked = check_outputs(archive.doc, directory)
        print("Checked", checked, flush=True)
        readers = ("scripts/m6_fetch.py", "scripts/m6_validate.py", "src/smfvi_ft/m6/acquisition.py",
                   "src/smfvi_ft/m6/cohorts.py", "results/m6/CLINICAL_SOURCES.md")
        provenance = dict(**archive.verify(), analysis_started_utc=start, analysis_finished_utc=utc(),
                          source_decoder_sha256={name: sha(ROOT/name) for name in readers},
                          cohort_counts=counts, cohorts=methods, checked=checked,
                          discovery=json.loads((RESULT/"discovery_provenance.json").read_text()),
                          analysis_sha256={file: sha(directory/file) for file in PUBLIC},
                          python=platform.python_version(), software=software, threads=threads())
        if PROVENANCE.exists():
            replay_release(directory, provenance)
        else:
            publish(directory, provenance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-commit", required=True)
    args = parser.parse_args()
    threads()
    main(args.lock_commit)
