#!/usr/bin/env python3
"""Build the fully offline M5b explorer from the paired results and marker archive."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import csv
import json
import sys
from base64 import b64encode
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import to_hex

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5b.analysis import CONTRAST, RUNS, STATS
from smfvi_ft.m5b.data import FACTORS, TISSUES, TITLES, WIDTHS

WEB = ROOT / "scripts/m5b_web"
FIG = "fig8b_m5b_registered_superres"


def payload(data):
    maps = {}
    with np.load(data / "m5b/marker_maps.npz", allow_pickle=False) as z:
        for name, q, w in product(TISSUES, FACTORS, WIDTHS):
            k = f"{name}_q{q}_m{w}"
            pitch = 50 if name == TISSUES[0] else 25
            coords = np.floor(z[k + "_xy"] / pitch).astype(int)
            values = z[k + "_values"].astype("<f4")
            maps[k] = dict(pitch=pitch, ids=(coords[:, 0]+50*coords[:, 1]).tolist(),
                           folds=z[k + "_fold"].tolist(), values=b64encode(values.tobytes()).decode())
    with (data / CONTRAST).open() as f:
        certificate = list(csv.DictReader(f))
    files = {name: (data / name).read_text() for name in (RUNS, CONTRAST, STATS)}
    figure = {ext: b64encode((data / "figures" / f"{FIG}.{ext}").read_bytes()).decode()
              for ext in ("pdf", "png")}
    return dict(titles=TITLES, maps=maps, certificate=certificate, files=files, figure=figure,
                palette=[to_hex(c) for c in matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))])


def fragment(data=ROOT / "results"):
    obj = json.dumps(payload(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    obj = obj.replace("<", "\\u003c").replace("&", "\\u0026")
    return "\n".join((
        "<style>", (WEB / "style.css").read_text(), "</style>", (WEB / "view.html").read_text(),
        '<script type="application/json" id="m5b-data">' + obj + "</script>",
        "<script>", (WEB / "explorer.js").read_text(), "</script>",
    ))
