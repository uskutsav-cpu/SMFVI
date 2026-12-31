"""Read the frozen compact panel. No clinical or outcome fields enter model inputs."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree

from .common import COMPACT, CONTROL, check
from ..m2.protocol import Inputs, projection, standardize


@lru_cache
def manifest():
    raw = json.loads((COMPACT / "manifest.json").read_text())
    code = hashlib.sha256("\n".join(raw["genes"]).encode()).hexdigest()
    check(code == raw["feature_hash"] and len(set(raw["genes"])) == 512, "gene panel changed")
    check(len(raw["sections"]) == 25, "unexpected QC panel")
    return raw


@lru_cache
def panels():
    keep = np.ones(512, bool)
    for rec in manifest()["sections"]:
        with np.load(COMPACT / (rec["sample_accession"] + ".npz")) as f:
            keep &= f["observed_mask"]
    names = np.asarray(manifest()["genes"])
    check(keep.sum() == 501 and set(CONTROL) <= set(names[keep]), "changed common assay")
    # 100 held out, 128 and 273 disjoint RNA views. Reserve proliferation markers
    # for the fixed external control only, outside the held-out spatial assay.
    all_idx = np.flatnonzero(keep)
    rng = np.random.default_rng(6001)
    test = rng.choice(all_idx[~np.isin(names[all_idx], CONTROL)], 100, replace=False)
    train = rng.permutation(np.setdiff1d(all_idx, test))
    return train[:128], train[128:], np.sort(test)


def panel_names():
    names = np.asarray(manifest()["genes"])
    return [names[idx] for idx in panels()]


def coords_mm(coords):
    """10x Visium array_col is double indexed and alternate rows are staggered."""
    xy = np.asarray(coords, float)
    mm = (xy - xy.min(0)) * np.array([0.05, np.sqrt(3.) * 0.05])
    distance = cKDTree(mm).query(mm, k=2, workers=1)[0][:, 1]
    check(distance.min() > .09999 and np.isclose(np.median(distance), .1), "invalid Visium pitch")
    return mm


def assay(gsm):
    with np.load(COMPACT / f"{gsm}.npz", allow_pickle=False) as raw:
        return raw["counts_512"], raw["libraries"], coords_mm(raw["coords"])


def prepare(counts, library, mm):
    a, b, held = panels()
    # The count model receives a remainder channel. Remove held genes from this
    # denominator too. Changing a held count and its library cannot affect a fit.
    lib = library - counts[:, held].sum(1, dtype=float)
    rows = np.flatnonzero(lib > 0)
    lib, counts, mm = lib[rows], counts[rows], mm[rows]
    norm = lambda ids: np.log1p(counts[:, ids] * (1e4 / lib[:, None])).astype(np.float32)
    n = len(lib)
    view = projection(standardize(norm(b), n)[0], n)[0]
    return Inputs("Osteo", 0, rows, np.empty(0, int), panel_names()[0],
                  mm.astype(np.float32), np.zeros(n, np.int32), counts[:, a], lib, norm(a),
                  (view,), (counts[:, b],)).check()


def observed(x):
    """401 genes for native input and marker scoring in the same order."""
    return np.column_stack([x.target, np.log1p(x.raw[0] * (1e4 / x.library[:, None]))])


def pc_views(x):
    return np.hstack((projection(standardize(x.target, x.n)[0], x.n)[0], x.views[0]))
