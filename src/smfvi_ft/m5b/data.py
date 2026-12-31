"""Coordinate-only registration, guarded coarsening and raw count release.

The reader owns the unreleased B matrix. Only Visible crosses into fitting.
The 200-gene universe, platform shift and split are paired across widths.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from .. import smfvi_fast_ops as ops
from ..m2 import data
from ..m2.cache import file_sha
from ..m5.cohorts import COARSEN, eligible
from ..m5.panels import Assay, Panel, Visible, digest

ROOT = Path(__file__).resolve().parents[3]
TISSUES = COARSEN
SEEDS = (101, 202, 303)
FACTORS = (2, 3)
WIDTHS = (40, 80)
TOTAL = 200
TITLES = dict(zip(TISSUES, ("GSE263333 E13", "Human tonsil", "Human spleen"), strict=True))
# Canonical names fixed independently of all new query expression. The variable
# marker lists below are checked against abundance on each guarded A region.
MARKERS = {
    "GSE263333_E13": ("Myh3", "Ttn", "Col3a1", "Col1a2", "Col1a1"),
    "humantonsil": ("IGKC", "IGHG1", "CD74"),
    "humanspleen": ("CD74", "MS4A1", "C1QA", "HBA1"),
}
DEVELOPMENT = ("Ttn", "Map2", "Nes", "Col1a1", "Col1a2", "Col3a1")
WHITE = ("CD74", "MS4A1", "CD79A", "IGHM")
RED = ("C1QA", "C1QB", "HBA1", "HBA2")


@dataclass(frozen=True)
class Native:
    names: tuple[str, ...]
    xy: np.ndarray
    raw: sparse.csr_matrix
    folds: np.ndarray
    tiles: np.ndarray
    pitch: float
    candidates: tuple[tuple[str, ...], ...]


@lru_cache(maxsize=1)
def native(tissue):
    """Check the M5 measurement receipts. No stored RNA library or other view is loaded."""
    if tissue not in TISSUES:
        raise ValueError("Unknown M5b section")
    ref = json.loads((ROOT / "results/m5/input_manifest.json").read_text())
    pitch = data.PITCH[tissue]

    def checked(base, name, key):
        path = base / name
        if file_sha(path) != ref["compact_sha256"][key + name]:
            raise ValueError(f"Measurement digest differs for {name}")
        return path

    if tissue == data.MUX:
        path = checked(ROOT / "data", "gse263333_compact.npz", "data/")
        # The hash above pins this legacy object-array archive before opening it.
        with np.load(path, allow_pickle=True) as z:
            ok = z["ok"].astype(bool)
            xy = z["xy"][ok].astype(int)
            names = tuple(map(str, z["gene_names"]))
            raw = sparse.csr_matrix(z["rna_counts"][ok])
        key = "results/m2/mux_splits.npz"
        if len(xy) != 2133 or file_sha(ROOT / key) != ref["split_sha256"][key]:
            raise ValueError("Incorrect archived E13 positions")
        lookup = {tuple(row): i for i, row in enumerate(xy)}
        folds = np.full(len(xy), -1, int)
        candidates = []
        with np.load(ROOT / key, allow_pickle=False) as archive:
            for f in range(5):
                query = [lookup[tuple(p)] for p in archive[f"f{f}_validation"]]
                if np.any(folds[query] != -1):
                    raise ValueError("Repeated archived query")
                folds[query] = f
                candidates.append(tuple(map(str, archive[f"f{f}_genes"])))
        tiles = xy[:, 0] // 10 * 5 + xy[:, 1] // 10
    else:
        base, key = data.input_dir() / tissue, f"data/m2_input/{tissue}/"
        with np.load(checked(base, "metadata.npz", key), allow_pickle=False) as z:
            xy = z["xy"].astype(int)
            names = tuple(map(str, z["genes"]))
        raw = sparse.load_npz(checked(base, "rna.npz", key)).tocsr()
        folds, tiles = data.tile_folds(xy)
        xy -= 1  # Spatial-CITE is one-based. The E13 archive is zero-based.
        candidates = [eligible(names)] * 5
    if (raw.shape != (len(xy), len(names)) or len(np.unique(xy, axis=0)) != len(xy)
            or set(folds) != set(range(5)) or xy.min() < 0 or xy.max() >= 50):
        raise ValueError("Invalid native coordinate or count axes")
    return Native(names, ops.as_float((xy + .5) * pitch), raw, folds, tiles, pitch, tuple(candidates))


def partition(section, fold, factor):
    """Guard one native step and reject an entire coarse cell if any query lies in it."""
    if fold not in range(5) or factor not in FACTORS:
        raise ValueError("Invalid split")
    query = np.flatnonzero(section.folds == fold)
    distance = cKDTree(section.xy[query]).query(section.xy, p=np.inf, workers=1)[0]
    cells = ops.grid(section.xy, factor * section.pitch)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.ravel()
    train = np.flatnonzero((distance > section.pitch) & ~np.isin(inv, inv[query]))
    data.validate_partition(section.xy, train, query, section.tiles, guard=section.pitch)
    if np.intersect1d(inv[train], inv[query]).size:
        raise ValueError("A bin contains a query position")
    return train, query, float(distance[train].min())


def select_universe(tissue, section, fold, seed):
    """Use only source rows permitted at both factors and preserve nested prefixes."""
    rows = np.intersect1d(*(partition(section, fold, q)[0] for q in FACTORS))
    source = Assay(section.names, section.raw[rows], section.xy[rows])
    counts = np.asarray(source.raw.sum(axis=0, dtype=np.float64)).ravel()
    mass = {g: int(counts[source.column[g]]) for g in section.candidates[fold] if g in source.column}

    def ranked(genes):
        return sorted((g for g in genes if mass.get(g, 0) > 0), key=lambda g: (-mass[g], g))

    locked = MARKERS[tissue]
    if tissue == data.MUX and set(ranked(DEVELOPMENT)[:4]) != set(locked[1:]):
        raise ValueError("Developmental marker ranking changed")
    if tissue == "humanspleen" and set(ranked(WHITE)[:2] + ranked(RED)[:2]) != set(locked):
        raise ValueError("Compartment marker ranking changed")
    pool = ranked(set(mass) - set(locked))[:TOTAL - len(locked)]
    if len(pool) + len(locked) != TOTAL or not all(mass.get(g, 0) for g in locked):
        raise ValueError("Missing markers or insufficient common source genes")
    names = tuple(pool[j] for j in np.random.default_rng(seed).permutation(len(pool))) + locked
    return names, {g: mass[g] for g in locked}


@dataclass(frozen=True)
class Registered:
    tissue: str
    fold: int
    seed: int
    factor: int
    names: tuple[str, ...]
    a_xy: np.ndarray
    counts_a: np.ndarray
    b: Assay
    pitch: float
    audit: dict

    def panel(self, width):
        return Panel(self.names[:width], self.names[width:])

    def release(self, width):
        """The first B count operation is a positive slice. Never compute a full B total."""
        panel = self.panel(width)
        only = self.b.raw[:, [self.b.column[g] for g in panel.overlap]]
        bx = only.astype(np.float32).toarray(order="C")
        return Visible(panel, self.a_xy.copy(), self.counts_a[:, :width].copy(),
                       self.counts_a[:, width:].copy(), self.b.xy.copy(), bx,
                       self.factor * self.pitch, self.pitch, np.zeros(len(self.a_xy), np.int32))

    def poison(self, width):
        """Inject one million into every hidden entry, including CSR structural zeros."""
        hidden = np.array([self.b.column[g] for g in self.panel(width).hidden])
        keep = np.setdiff1d(np.arange(len(self.b.names)), hidden)
        ones = np.full((len(self.b.xy), len(hidden)), 1_000_000, np.float32)
        raw = sparse.hstack((self.b.raw[:, keep], sparse.csr_matrix(ones)), format="csr")
        raw = raw[:, np.argsort(np.r_[keep, hidden])]
        return replace(self, b=replace(self.b, raw=raw))


def cases(tissue, fold, seed):
    section = native(tissue)
    names, marker_mass = select_universe(tissue, section, fold, seed)
    for q in FACTORS:
        train, query, distance = partition(section, fold, q)
        xy, membership = ops.bins(section.xy[train], q * section.pitch)
        a = Assay(section.names, section.raw[train], section.xy[train])
        src = a.raw[:, [a.column[g] for g in names]].astype(np.float32)
        raw_sums = (membership @ src).toarray(order="C")
        if (np.max(np.diff(membership.indptr)) > q*q
                or not np.array_equal(raw_sums.sum(0), np.asarray(src.sum(0)).ravel())):
            raise ArithmeticError("Coarsening did not conserve counts")
        # Independent gene efficiencies and local capture shifts, paired across
        # widths. Only A is thinned. Both views of B retain native observations.
        seed_seq = [seed, fold, TISSUES.index(tissue)]
        gains = np.random.default_rng(seed_seq).lognormal(0., .12, (1, TOTAL))
        rng = np.random.default_rng([*seed_seq, q])
        depth = rng.lognormal(0., .18, (len(xy), 1))
        prob = np.clip(.72 * gains * depth, .30, .98)
        measured = ops.as_float(rng.binomial(raw_sums.astype(np.int64), prob))
        b = Assay(section.names, section.raw[query], section.xy[query])
        audit = dict(n_train=len(train), n_query=len(query), n_a=len(xy), min_gap_um=distance,
                     n_full_bins=int(np.count_nonzero(np.diff(membership.indptr) == q*q)),
                     native_sha256=digest(section.xy, section.folds), split_sha256=digest(train, query),
                     raw_sum_sha256=digest(raw_sums), shifted_sha256=digest(measured),
                     marker_mass=marker_mass, native_count=int(raw_sums.sum(dtype=np.float64)),
                     measured_count=int(measured.sum(dtype=np.float64)), mean_capture=float(prob.mean()))
        yield Registered(tissue, fold, seed, q, names, xy, measured, b, section.pitch, audit)


def synthetic_case(seed=101, factor=2):
    """Disjoint training and target rectangles with structured shared programs."""
    rng = np.random.default_rng(seed)
    pitch = 25.
    xy = (np.indices((12, 12)).reshape(2, -1).T.astype(np.float32) + .5) * pitch
    centers, m = ops.bins(xy, factor * pitch)
    names = tuple(f"gene_{i:02d}" for i in range(16))
    rates = rng.uniform(.5, 3., (3, len(names)))
    u = xy / pitch
    x = np.stack((np.ones(len(xy)), 1. + np.sin(u[:, 0]), 1. + np.cos(u[:, 1])), axis=1)
    source = m @ ops.as_float(rng.poisson(x @ rates))
    target = Assay(names, sparse.csr_matrix(ops.as_float(rng.poisson(x @ rates))), xy + 450.)
    return Registered("synthetic", 0, seed, factor, names, centers, source, target, pitch, {})
