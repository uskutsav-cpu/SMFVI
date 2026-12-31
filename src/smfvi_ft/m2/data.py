"""Fold serialization boundary. Only Inputs.pack() is sent to an adapter.

The z-scored targets, projections, size factors and feature rankings depend solely
on training rows. The scoring path opens held-out measurements separately.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import zipfile
from hashlib import sha256

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.utils.extmath import randomized_svd

from .protocol import CITE, DBIT, MUX, PAIRED, PROTOCOLS, ROOT, Inputs, require, projection, standardize

MOUSE_FOLD_HASH = "c3235cccfd3ed4063ba356fd97a7331cdf6b3893224ea9b8c58c347a950e63c5"
PITCH = {**dict.fromkeys(CITE, 25.), **dict(zip(DBIT, (50., 25., 10., 50.), strict=True)), MUX: 50.}
PATIENT_DIR = ROOT / "data/gse293065_compact"


def input_dir():
    return Path(os.environ.get("M2_INPUT", ROOT / "data/m2_input")).expanduser()


def section(name):
    require(name in CITE + DBIT, "unknown tissue")
    path = input_dir() / name
    with np.load(path / "metadata.npz", allow_pickle=False) as z:
        a = dict(z)
    y = sparse.load_npz(path / "rna.npz").tocsr()
    require(y.shape == (len(a["xy"]), len(a["genes"])), "RNA axis mismatch")
    require(len(a["x"]) == len(a["xy"]), "protein alignment mismatch")
    return a, y


def coords_mm(xy, pitch):
    c = np.asarray(xy, np.float64)
    c = c - c.min(0)
    nn = np.median(cKDTree(c).query(c, k=2)[0][:, 1])
    require(nn > 0, "duplicate coordinates")
    return (c / nn * (pitch / 1000.)).astype(np.float32)


def log_scaled(counts, libs, scale=10000.):
    return np.log1p(counts * (scale / np.maximum(libs[:, None], 1.))).astype(np.float32)


def tile_folds(xy):
    """Reproduce the fixed greedy assignment in the archived Paired-Code data.py."""
    grid = (xy - 1) // 10
    tile = grid[:, 0] * 5 + grid[:, 1]
    require(np.min(xy) >= 1 and np.max(xy) <= 50, "invalid grid")
    sizes = np.zeros(5, dtype=int)
    f = np.zeros(len(xy), dtype=int)
    for t in np.random.default_rng(557108).permutation(np.unique(tile)):
        k = sizes.argmin()
        m = tile == t
        f[m] = k
        sizes[k] += m.sum()
    require(np.all(sizes > 0), "empty fold")
    return f, tile


def validate_partition(xy, tr, va, tiles=None, guard=1., p=np.inf):
    require(min(len(tr), len(va)) > 0 and np.intersect1d(tr, va).size == 0, "fold overlap")
    require(len(np.unique(np.r_[tr, va])) == len(tr) + len(va), "duplicate spots")
    d = cKDTree(xy[va]).query(xy[tr], k=1, p=p)[0].min()
    require(d > guard, f"violated spatial buffer ({d})")
    if tiles is not None:
        require(not np.intersect1d(tiles[tr], tiles[va]).size, "shared held-out tile")


def protein_fold(name, fold, *, score=False, supplied=None):
    a, y = section(name) if supplied is None else supplied
    xy = a["xy"]
    folds, tiles = tile_folds(xy)
    va = np.flatnonzero(folds == fold)
    distance = cKDTree(xy[va]).query(xy, k=1, p=np.inf)[0]
    tr = np.flatnonzero(distance > 1.001)
    validate_partition(xy, tr, va, tiles)
    # Slicing precedes *every* RNA statistic, including the panel selection.
    names = a["genes"].astype(str)
    use = np.array([not re.match(r"^ERCC[.-]", t.upper()) for t in names])
    eligible = np.array([not re.match(r"^(ERCC[.-]|MT-|RPL|RPS)", t.upper()) for t in names])
    train_y = y[tr]
    mass = np.asarray(train_y.sum(0)).ravel().astype(float)
    panel = np.argsort(-np.where(eligible, mass, -1), kind="stable")[:128]
    require(mass[panel].min() > 0 and eligible[panel].all(), "bad panel")
    lib = np.asarray(train_y[:, use].sum(1)).ravel().astype(float)
    c = train_y[:, panel].toarray()
    active = np.r_[tr, va]
    iso = np.array(["isotype" in t.lower() for t in a["proteins"]])
    obs = a["x"][active][:, ~iso].astype(float)
    lp = log_scaled(obs, obs.sum(1))
    m, _ = projection(standardize(lp, len(tr))[0], len(tr))
    x = Inputs(name, fold, tr, va, names[panel], coords_mm(xy, PITCH[name])[active],
               np.zeros(len(active), np.int32), c, lib, log_scaled(c, lib),
               (m,), (obs.astype(np.float32),)).check()
    if not score:
        return x
    vy = y[va]
    vlib = np.asarray(vy[:, use].sum(1)).ravel().astype(float)
    return x, dict(truth=log_scaled(vy[:, panel].toarray(), vlib), tiles=tiles[va],
                   xy=xy[va].astype(float), total=len(xy), ids=va)


def mux_archive(fold):
    """Use the archived coordinates and *ordered* training gene names verbatim."""
    kit = Path(os.environ.get("M2_KIT", ROOT / "archives/SMFVI-Research-Kit.zip"))
    d = f"SMFVI-Research-Kit/results/rotations/fold{fold}/"
    if not kit.exists() and not os.environ.get("M2_KIT"):
        from .protocol import RESULTS
        # Exact compact copy written by m2_verify_inputs after checking the archives.
        with np.load(RESULTS / "mux_splits.npz", allow_pickle=False) as z:
            return ({k: z[f"f{fold}_{k}"] for k in ("train", "validation", "guard")},
                    z[f"f{fold}_genes"])
    with zipfile.ZipFile(kit) as z:
        splits = dict(np.load(io.BytesIO(z.read(d + "split.npz")), allow_pickle=False))
        genes = [line.split("\t")[1] for line in z.read(d + "training_genes.tsv").decode().splitlines()]
    return splits, np.asarray(genes)


def mux_input():
    path = ROOT / "data/gse263333_compact.npz"
    content = path.read_bytes()
    # This particular legacy file encodes names as a pickled object array.
    # Never unpickle a different file.
    require(sha256(content).hexdigest() == MOUSE_FOLD_HASH, "untrusted compact Mux archive")
    with np.load(io.BytesIO(content), allow_pickle=True) as z:
        return dict(z)


def mux_fold(fold, *, score=False, supplied=None):
    a = mux_input() if supplied is None else supplied
    xy = a["xy"]
    split, genes = mux_archive(fold)
    def idx(key):
        keys = set(map(tuple, split[key].tolist()))
        rows = np.flatnonzero([tuple(pt) in keys for pt in xy.tolist()])
        require(len(rows) == len(split[key]), "missing archived coordinates")
        return rows
    tr, va, guard = idx("train"), idx("validation"), idx("guard")
    require(np.array_equal(np.sort(np.r_[tr, va, guard]), np.flatnonzero(a["ok"])),
            "tissue coverage mismatch")
    tiles = xy[:, 0] // 10 * 100 + xy[:, 1] // 10
    validate_partition(xy, tr, va, tiles)
    require(len(genes) == 256 and len(set(genes)) == 256, "invalid RNA gene set")
    by_name = {str(g): i for i, g in enumerate(a["gene_names"])}
    panel = np.asarray([by_name[g] for g in genes])
    # Do not use the global top-512 ranking in the compact container.
    c = a["rna_counts"][np.ix_(tr, panel)].astype(np.float64)
    lib = a["rna_lib"][tr].astype(np.float64)
    views, raw = [], []
    active = np.r_[tr, va]
    for mark in ("H3K4me3", "H3K27me3"):
        b = a[f"{mark}_bins"][active].astype(np.float32)
        depth = a[f"{mark}_depth"][active].astype(np.float32)
        z = log_scaled(b, depth)
        z -= z[:len(tr)].mean(axis=0, keepdims=True)
        v = randomized_svd(z[:len(tr)], n_components=24, n_iter=4, random_state=29)[2]
        views.append(standardize(z @ v.T, len(tr))[0])
        raw.append(b)
    x = Inputs(MUX, fold, tr, va, genes, coords_mm(xy, PITCH[MUX])[active],
               np.zeros(len(active), np.int32), c, lib, log_scaled(c, lib),
               tuple(views), tuple(raw)).check()
    if not score:
        return x
    truth = log_scaled(a["rna_counts"][np.ix_(va, panel)].astype(np.float64),
                       a["rna_lib"][va].astype(np.float64))
    return x, dict(truth=truth, tiles=tiles[va], xy=xy[va].astype(float), total=int(a["ok"].sum()),
                   ids=np.searchsorted(np.flatnonzero(a["ok"]), va))


def patient_partition(z, protocol, offset):
    xy = z["coords"].astype(float)
    if protocol == "contiguous":
        tr, va = z["support_seed101"], z["evaluation_seed101"]
        for seed in (202, 303):
            require(np.array_equal(tr, z[f"support_seed{seed}"]) and
                    np.array_equal(va, z[f"evaluation_seed{seed}"]), "seed-specific partition")
        require(not np.intersect1d(np.r_[tr, va], z["calibration_seed101"]).size, "calibration entered")
        validate_partition(xy, tr, va, guard=0.)
        return tr, va
    require(protocol == "tile", "unknown patient protocol")
    gx, gy = ((xy - xy.min(0)) // 10).astype(int).T
    tiles = gx * (gy.max() + 2) + gy
    u = np.random.default_rng(2026 + offset).permutation(np.unique(tiles))
    va = np.flatnonzero(np.isin(tiles, u[:max(1, round(.20 * len(u)))]))
    tr = np.flatnonzero(cKDTree(xy[va]).query(xy)[0] > 1.5)
    require(len(tr) >= 20, "insufficient guarded support")
    validate_partition(xy, tr, va, tiles, 1.5, 2)
    return tr, va


def patients(protocol, *, score=False):
    manifest = json.loads((PATIENT_DIR / "manifest.json").read_text())
    names = np.array(manifest["genes"])
    support, query, counts, libs, sections = [], [], [], [], []
    xx, bb, ids, offset = [[], []], [[], []], [], 0
    for i, rec in enumerate(manifest["sections"]):
        gsm = rec["sample_accession"]
        with np.load(PATIENT_DIR / (gsm + ".npz"), allow_pickle=False) as z:
            xy = z["coords"].astype(float)
            tr, va = patient_partition(z, protocol, rec["offset"])
            mm = coords_mm(xy, 100.)
            support.append(tr.astype(np.int64) + offset)
            query.append(va.astype(np.int64) + offset)
            c, l = z["counts_512"][tr], z["libraries"][tr]
            require(c.max() <= 65535 and np.array_equal(c, c.astype(np.uint16)), "non-count support")
            counts.append(c.astype(np.uint16))
            libs.append(l)
            for j, rows in enumerate((tr, va)):
                xx[j].append(mm[rows])
                bb[j].append(np.full(len(rows), i, dtype=np.int32))
            ids.append(gsm)
            if score:
                median = float(np.median(l[l > 0]))
                vlib = z["libraries"][va]
                vcounts = z["counts_512"][va].astype(float)
                truth = np.zeros_like(vcounts)
                nz = vlib > 0
                truth[nz] = np.log1p(vcounts[nz] * (median / vlib[nz, None]))
                sections.append(dict(gsm=gsm, donor=rec["donor_group"], truth=truth,
                                     observed=z["observed_mask"], xy=xy[va], local=va))
            offset += len(xy)
    require(len(set(ids)) == 25, "lost section")
    # The pooled RNA protocol has no complementary query view. It uses counts only.
    # An empty target axis keeps the supervised expression target out of this branch.
    c = np.vstack(counts)
    x = Inputs(protocol, 0, np.concatenate(support), np.concatenate(query), names,
               np.vstack(xx[0] + xx[1]), np.concatenate(bb[0] + bb[1]), c,
               np.concatenate(libs), np.empty((len(c), 0), np.float32), (), ()).check()
    return (x, sections) if score else x


def prepare(name, fold=0, *, score=False):
    if name == MUX:
        return mux_fold(fold, score=score)
    if name in PAIRED:
        return protein_fold(name, fold, score=score)
    if name in PROTOCOLS:
        return patients(name, score=score)
    from .integration import cohort
    return cohort(name, score=score)
