#!/usr/bin/env python3
"""Rebuild the M6 explorer from verified aggregate tables without network access."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from base64 import b64encode
import csv
import io
import json
from pathlib import Path

import numpy as np

from smfvi_ft.m6.common import COMPACT, LOCK, METHODS, PROVENANCE, RESULT, ROOT, check, records, sha
from smfvi_ft.m6.lock import NAMES, read_lock

WEB = Path(__file__).with_name("m6_web")
FIG = ROOT / "results/figures/fig9_m6_osteosarcoma"
TABLES = ("sections", "section_fractions", "readout_summary", "site_tests", "state_contrasts",
          "marker_stability", "patient_site", "coverage", "cox", "logrank", "km_curves", "metastasis",
          "roc", "matched_null", "paired_discrimination", "graph_sensitivity")
RAW = ("readout_patients", "spatial_sections", "readout_runs", "centers", "input_manifest",
       "workspace_qc", "pilot_diagnostics", "state_support", "model_agreement", "raw_agreement", "graph_sections")


def encode(data):
    return b64encode(data).decode("ascii")


def convert(item):
    if item == "":
        return None
    try:
        return float(item)
    except ValueError:
        return item


def tissues():
    maps = {}
    with np.load(RESULT/"spatial_atlas.npz", allow_pickle=False) as atlas:
        for section in records(RESULT/"input_manifest.csv"):
            g = section["gsm"]
            n = int(section["n"])
            with np.load(COMPACT/(g+".npz"), allow_pickle=False) as sample:
                xy = sample["coords"][atlas[g+"_row"]]
            check(xy.shape == (n, 2) and np.array_equal(xy, xy.astype("u1")), "invalid array grid")
            maps[g] = dict(xy=encode(xy.astype("u1").tobytes()))
            for name in METHODS:
                states = atlas[g+"_"+name]
                check(states.shape == (n,) and np.isin(states, np.arange(-1, 6)).all(), "unknown state")
                maps[g][name] = encode(np.where(states == -1, 6, states).astype("u1").tobytes())
    return maps


def payload():
    doc = read_lock()
    source = json.loads(PROVENANCE.read_text())
    check(source["lock_sha256"] == doc["sha256"] and source["lock_file_sha256"] == sha(LOCK),
          "provenance belongs to a different lock")
    for name, expected in source["analysis_sha256"].items():
        check(sha(RESULT/name) == expected, f"clinical table changed {name}")
    data = dict(methods=METHODS, names=NAMES, maps=tissues(), files={},
                figure={ext: encode(FIG.with_suffix("."+ext).read_bytes()) for ext in ("svg", "pdf")})
    arrays = ("matched_controls.npz", "site_randomizations.npz", "spatial_atlas.npz")
    data["arrays"] = {name: encode((RESULT/name).read_bytes()) for name in arrays}
    with np.load(RESULT/"matched_controls.npz", allow_pickle=False) as controls:
        data["nulls"] = {
            name: [round(float(v), 7) if np.isfinite(v) else None for v in controls[name]]
            for name in controls if name.endswith(("__wald_z", "__auc"))}
    for stem in TABLES+RAW:
        name = stem+".csv"
        text = (RESULT/name).read_text()
        data["files"][name] = text
        if stem in TABLES:
            data[stem] = [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(io.StringIO(text))]
    for file in (LOCK, PROVENANCE, ROOT/"M6_PROTOCOL.md", RESULT/"validation_checks.json",
                 RESULT/"discovery_provenance.json", RESULT/"gene_panels.json", RESULT/"engine.json",
                 RESULT/"runtime_recheck.json", RESULT/"CLINICAL_SOURCES.md", RESULT/"ESTIMATES.md",
                 RESULT/"REPORT.md", RESULT/"fit_receipts.json", RESULT/"discovery_folds.json",
                 ROOT/"M6_REPRODUCE.md"):
        data["files"][file.name] = file.read_text()
    return data


def fragment():
    blob = json.dumps(payload(), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    blob = blob.replace("<", "\\u003c")
    return ("<style>\n"+(WEB/"style.css").read_text()+"</style>\n"
            +(WEB/"view.html").read_text()+'<script type="application/json" id="m6-data">'+blob
            +"</script>\n<script>\n"+(WEB/"explorer.js").read_text()+"</script>\n")


def standalone():
    return ("""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Osteosarcoma micro-niches | SMFVI-GF · M6</title>
<style>body{margin:0;background:#e8efef}main{max-width:1380px;margin:0 auto}</style>
</head><body><main>""" + fragment() + "</main></body></html>\n")


if __name__ == "__main__":
    path = RESULT/"Explorer.html"
    path.write_text(standalone())
    print(path.relative_to(ROOT), path.stat().st_size, "bytes")
