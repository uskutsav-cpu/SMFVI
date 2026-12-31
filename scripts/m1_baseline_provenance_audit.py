#!/usr/bin/env python3
"""Milestone 1 — Task 4: Execute Programmatic Baseline Provenance Audit.

Runs static AST import analysis + runtime package inspection + SHA-256 source hashing across
`src/smfvi_ft/baselines.py`, `src/smfvi_ft/metrics.py`, and all Phase 4 benchmark scripts,
writing machine-readable JSON (`results/m1/baseline_provenance_audit.json`) and CSV
(`results/m1/baseline_provenance_table.csv`).
"""

from __future__ import annotations

import os
for _v in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
import sys
from pathlib import Path

import pandas as pd

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

from smfvi_ft.provenance import run_programmatic_provenance_audit

OUT_DIR = PROJ_ROOT / "results" / "m1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print("=== M1 TASK 4: PROGRAMMATIC BASELINE PROVENANCE AUDIT ===", flush=True)
    audit = run_programmatic_provenance_audit(PROJ_ROOT)
    assert not audit["summary"]["misrepresentation_errors"], audit["summary"]["misrepresentation_errors"]
    assert not audit["summary"]["uncovered_baselines_py_symbols"], audit["summary"]["uncovered_baselines_py_symbols"]

    (OUT_DIR / "baseline_provenance_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    rows = []
    for r in audit["records"]:
        rows.append({
            "baseline_id": r["baseline_id"],
            "provenance_tier": r["provenance_tier"],
            "official_package": r["official_package_name"],
            "official_pkg_installed": r["official_package_installed"],
            "imports_official_pkg": r["actually_imports_official_package"],
            "source_file": f"{r['source_file']}:L{r['line_number']}",
            "symbol_name": r["symbol_name"],
            "source_sha256_12": r["source_sha256_12"],
            "reference_paper": r["reference_paper"],
            "known_deviations": r["known_deviations_from_official"],
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "baseline_provenance_table.csv", index=False)

    print("Tier counts:", audit["summary"]["tier_counts"])
    print("External SOTA packages installed:", audit["summary"]["official_external_sota_packages_installed"])
    print(df[["baseline_id", "provenance_tier", "official_package", "official_pkg_installed", "source_file"]].to_string(index=False))
    print("DONE! Saved programmatic provenance audit to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
