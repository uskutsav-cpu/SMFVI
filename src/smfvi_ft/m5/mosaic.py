"""Transport for the M2 SpaMosaic adapter. The worker sees no B response,
raw assay path, whole-library size or post hoc scoring information.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..m2.protocol import PARAMS, Inputs, digest, require
from .fit import MOSAIC, response


def missing_view(x, design):
    """One fully paired A batch, one B batch with only the overlap view."""
    n, q = len(x.a_xy), len(x.b_xy)
    view = np.vstack([design.a.focal, design.b.focal]).astype(np.float32)
    mm = np.vstack([x.a_xy, x.b_xy]).astype(np.float32) / 1000.
    return Inputs("M5_cross", 0, np.arange(n), np.arange(n, n + q),
                  np.array(x.panel.hidden), mm, np.r_[np.zeros(n, int), np.ones(q, int)],
                  x.a_y.astype(np.float32), x.a_y.sum(1), response(x).astype(np.float32),
                  (view,), (view,)).check()


def cache_path(cache, slide, seed):
    return Path(cache) / f"{slide}_{seed}.npz"


def checked_prediction(path, payload, seed):
    with np.load(path, allow_pickle=False) as z:
        values = z["prediction"]
        record = json.loads(str(z["record"]))
    require(record["input_sha256"] == digest(payload.pack()), "Changed masked SpaMosaic input")
    require(record["prediction_sha256"] == digest({"prediction": values}), "Prediction changed")
    require(record["seed"] == seed and record["parameters"] == PARAMS[MOSAIC],
            "Incorrect SpaMosaic fit")
    require(values.shape == (payload.q, len(payload.genes)) and np.isfinite(values).all()
            and np.ptp(values, axis=0).max() > 0, "Invalid SpaMosaic prediction")
    return values, record
