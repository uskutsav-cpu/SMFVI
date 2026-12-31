#!/usr/bin/env python3
"""Assemble a fully offline M5 section for the shared results explorer."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import gzip
import json
from base64 import b64encode
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/m5"
WEB = ROOT / "scripts/m5_web"
FIGURE = ROOT / "results/figures/fig8_m5_identifiability_resolution"


def records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def phase_cells(data):
    raw = pd.read_csv(data / "phase_diagram.csv.gz")
    raw["mse"] = raw.rms_error**2
    keys = ["family", "noise", "factor", "overlap"]
    grouped = raw.groupby(keys).agg(rank=("rank", "first"), exact=("identifiable", "all"),
                                    ok=("certified", "all"), gain=("noise_gain", "max"),
                                    bound=("bound", "max"), error=("mse", "mean"),
                                    minimax=("minimax_error", "max")).reset_index()
    grouped.error = np.sqrt(grouped.error)
    size = len(grouped)
    cells = {}
    for (family, noise), table in grouped.groupby(["family", "noise"]):
        rows = table.sort_values(["factor", "overlap"])
        cells[f"{family}/{noise:g}"] = rows[["rank", "exact", "ok", "gain",
                                             "bound", "error", "minimax"]].round(10).values.tolist()
    if size != 8320 or not all(len(x) == 520 for x in cells.values()):
        raise ValueError("Incomplete phase cells")
    return cells


def marker_maps(data):
    maps = json.loads(gzip.decompress((data / "marker_maps.json.gz").read_bytes()))
    for item in maps.values():
        xy = np.asarray(item["xy"])
        item["xy"] = xy.round(5).tolist()
        item["series"] = {k: np.round(v, 6).tolist() for k, v in item["series"].items()}
        if item["study"] == "cross":
            # The same location-only crop as Figure 8. Keep the native
            # position indices for showing predictions and truth together.
            dist = np.sum((xy - np.quantile(xy, .25, axis=0)) ** 2, axis=1)
            item["crop"] = np.argsort(dist, kind="stable")[:1024].tolist()
    return maps


def encode(path):
    return b64encode(path.read_bytes()).decode("ascii")


def payload(data=DATA, figure=FIGURE):
    def rows(file):
        return pd.read_csv(data / file, float_precision="round_trip")

    tables = {k: records(rows(k + ".csv").round(10)) for k in (
        "summary", "units", "paired_tests", "program_summary")}
    docs = {k: (data / k).read_text() for k in (
        "summary.csv", "paired_tests.csv", "program_summary.csv", "baseline_provenance_audit.json")}
    docs["IdentifiabilityResolution.lean"] = (ROOT / "formal/IdentifiabilityResolution.lean").read_text()
    docs["M5_PROTOCOL.md"] = (ROOT / "M5_PROTOCOL.md").read_text()
    source = rows("source_noise.csv.gz").groupby("run", sort=False)
    noise = source.minimum_source_noise.apply(list)
    genes = source.gene.apply(list)
    designs = rows("designs.csv")
    subset = designs.loc[designs.study == "cross", [
        "run", "source", "slide", "width", "seed", "rank", "retained_rank", "noise_gain",
        "defect", "fine_gain", "fine_defect", "supported_fraction", "identifiable", "n_b",
        "n_a", "design_sha256", "fine_identifiable"]].copy()
    subset["noise_floor"] = [noise[r] for r in subset.run]
    subset["hidden"] = [genes[r] for r in subset.run]
    physical = rows("physical_sweep.csv.gz")
    cells = physical[physical.method == "SMFVI_GF"].groupby(
        ["pitch", "depth", "condition", "overlap"])[["r", "fine_r", "within_r", "partial_r"]].mean()
    return dict(tables, phase=phase_cells(data), markers=marker_maps(data),
                physical=records(cells.reset_index().round(8)), designs=records(subset),
                files=docs, pdf=encode(figure.with_suffix(".pdf")), png=encode(figure.with_suffix(".png")))


def fragment(data=DATA, figure=FIGURE):
    obj = json.dumps(payload(data, figure), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    obj = obj.replace("<", "\\u003c").replace("&", "\\u0026")
    return "\n".join((
        "<style>", (WEB / "style.css").read_text(), "</style>", (WEB / "view.html").read_text(),
        '<script type="application/json" id="m5-data">' + obj + "</script>",
        "<script>", (WEB / "explorer.js").read_text(), "</script>",
    ))
