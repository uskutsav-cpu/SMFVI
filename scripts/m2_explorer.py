#!/usr/bin/env python3
"""Build the offline M2 explorer and supply its fragment to the unified explorer."""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import base64
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "scripts/m2_web"
sys.path.insert(0, str(ROOT / "src"))
from smfvi_ft.m2.evaluation import METRICS, SCOPES
from smfvi_ft.m2.protocol import MUX, RESULTS


def records(df):
    # Explicit JSON nulls for undefined quantities. No NaNs in JavaScript.
    return json.loads(df.to_json(orient="records", double_precision=11))


def maps():
    data = []
    with np.load(RESULTS / "marker_maps.npz", allow_pickle=False) as z:
        keys = [k[:-len("__truth")] for k in z.files if k.endswith("__truth")]
        for prefix in keys:
            name, gene = prefix.split("__")
            xy = z[name + "__xy"].astype(int)
            values = {k.split("__")[-1]: base64.b64encode(z[k].astype("<f4").tobytes()).decode()
                      for k in z.files if k.startswith(prefix + "__")}
            y = z[prefix + "__truth"]
            data.append(dict(tissue=name, gene=gene, xy=xy.tolist(), fields=values,
                             upper=float(np.quantile(y, .99))))
    return sorted(data, key=lambda r: (r["tissue"] != MUX, r["gene"] != "Myh3", r["gene"]))


def figures():
    from m2_report import figure_text
    panels = []
    for code, stem, title, description in figure_text():
        links = {}
        for extension in ("svg", "pdf"):
            data = (ROOT / "results/figures" / f"m2_{stem}.{extension}").read_bytes()
            links[extension] = base64.b64encode(data).decode("ascii")
        panels.append(dict(code=code, stem=stem, title=title, description=description, **links))
    return panels


def payload():
    def frame(key):
        return pd.read_csv(RESULTS / (key + ".csv"))
    paired = frame("paired_sections")
    first = frame("paired_runs")
    first = first[first.seed == 17].groupby(["tissue", "family", "model"], as_index=False)[METRICS].mean()
    registry = json.loads((ROOT / "baselines_registry.json").read_text())
    indices = frame("artifact_index")
    return dict(figures=figures(), summary=records(frame("paired_summary")), scopes=SCOPES, matched=records(paired),
                seed17=records(first), rotations=records(frame("official_oof_by_seed")),
                tests=records(frame("paired_tests")), pairedDeltas=records(frame("paired_contrast_sections")),
                policy=records(frame("integration_m1_policy")),
                joint=records(frame("integration_summary")), markers=records(frame("markers")),
                maps=maps(), patient=records(frame("patient_summary")), donors=records(frame("patient_donors")),
                patientTests=records(frame("patient_tests")), patientPairs=records(frame("patient_paired_donors")),
                counts=registry["summary"],
                registry=[r for r in registry["records"] if r.get("milestone") == "M2"],
                cacheSize=int(indices.bytes.sum()), cacheHash=registry["artifact_index_sha256"],
                verified=int(len(frame("checkpoint_replay"))),
                rawRows=int(frame("paired_splits").validation.sum()))


def fragment(data=None):
    if data is None:
        data = payload()
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
    return "\n".join((
        "<style>", (ASSETS / "style.css").read_text(), "</style>",
        (ASSETS / "view.html").read_text(),
        '<script type="application/json" id="m2-data">' + blob + "</script>",
        "<script>", (ASSETS / "explorer.js").read_text(), "</script>",
    ))


def document(data=None):
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>SMFVI-GF | Milestone 2 spatial multi-omics benchmark</title>
<style>html,body{margin:0;background:#f7f7f3;color:#132f36}body{padding:0 2vw}</style>
</head><body>
""" + fragment(data) + "\n</body></html>\n"


if __name__ == "__main__":
    (RESULTS / "Explorer.html").write_text(document(), encoding="utf-8")
