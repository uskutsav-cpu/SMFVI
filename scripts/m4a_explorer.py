#!/usr/bin/env python3
"""Embed measured M4a rows and original downloads in the shared offline explorer."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


from base64 import b64encode
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "scripts/m4a_web"
FIGURE = ROOT / "results/figures/fig10_m4a_sparse_scaling"
RESULTS = ROOT / "results/m4a"
TABLES = (
    "scaling_summary", "scaling_runs", "scaling_fits", "scaling_returns",
    "equivalence", "convergence", "spectral_accuracy", "full_heat", "integration_summary",
    "integration_runs", "integration_controls", "paired_summary", "paired_sections",
    "laplacian_contrasts", "paired_tests", "replay_errors",
)
EXTRA = ("paired_folds", "paired_runs", "reference_runs")


def records(df):
    """Keep full float precision, particularly for the dense oracle errors."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def payload():
    def rows(name, milestone="m4a"):
        return pd.read_csv(ROOT / "results" / milestone / (name + ".csv"), float_precision="round_trip")

    data = {name: records(rows(name)) for name in TABLES}
    data["files"] = {name + ".csv": (RESULTS / (name + ".csv")).read_text()
                     for name in TABLES + EXTRA}
    data["files"]["environment.json"] = (RESULTS / "environment.json").read_text()
    data["env"] = json.loads(data["files"]["environment.json"])
    data["figure"] = {ext: b64encode(FIGURE.with_suffix("." + ext).read_bytes()).decode("ascii")
                      for ext in ("svg", "pdf")}
    # Render the original M2 counterresults from the official protocol tables.
    tissues = rows("paired_sections", "m2")
    data["spa"] = records(tissues[tissues.family == "SpaMosaic"])
    patients = rows("patient_summary", "m2")
    data["patients"] = records(patients[patients.model.isin(["SMFVI_GF_Expanded_MultiPlat_48", "MEFISTO_GP"])])
    return data


def fragment():
    blob = json.dumps(payload(), separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    blob = blob.replace("<", "\\u003c").replace("&", "\\u0026")
    return "\n".join((
        "<style>", (WEB / "style.css").read_text(), "</style>",
        (WEB / "view.html").read_text(),
        '<script type="application/json" id="m4a-data">' + blob + "</script>",
        "<script>", (WEB / "explorer.js").read_text(), "</script>",
    ))
