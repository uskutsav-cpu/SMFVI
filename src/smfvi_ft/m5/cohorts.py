"""Benchmarks with distinct estimands, physical rulers and target-free splits.

Crossover uses unregistered same-tissue assays. The matched controls use
exact raw sums on the source side of guarded folds. GSE293065 is a separate
same-pitch leave-donor-out panel control. No clinical outcomes are used.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from ..m2 import data
from .panels import Assay, Panel, digest, paired_panel

# All 15 locally cached fine assays with a same-tissue Visium-family source.
# This pairing uses tissue and platform labels alone, with no registration.
PAIRS = {
    "visiumhd_bladder": "cytassist_bladder",
    "visiumhd_lung": "cytassist_lung",
    "xenium_bladder": "cytassist_bladder",
    "xenium_breast": "visium_breast",
    "xenium_colorectal": "visium_colorectal",
    "xenium_lung": "visium_lung",
    "xenium_lymphoma": "visium_lymphoma",
    "xenium_ovarian": "cytassist_ovarian",
    "xeniumMT_breast": "visium_breast",
    "xeniumMT_colorectal": "cytassist_colorectal",
    "xeniumMT_lung": "cytassist_lung",
    "xeniumMT_lymphoma": "cytassist_lymphoma",
    "xeniumMT_ovarian": "cytassist_ovarian",
    "xenium5K_breast": "visium_breast",
    "xenium5K_lung": "visium_lung",
}
HELD_OUT_FINE = ("visiumhd_lung", "xenium_colorectal", "xeniumMT_ovarian")
COARSEN = ("GSE263333_E13", "humantonsil", "humanspleen")
MARKERS = {"GSE263333_E13": ("Myh3",), "humantonsil": ("IGKC", "IGHG1", "CD74"),
           "humanspleen": ("CD74",)}
WIDTHS = (16, 32, 64, 128, 256)
HIDDEN = 48
SPOTS = 4096


@dataclass(frozen=True)
class Case:
    study: str
    source: str
    slide: str
    unit: str
    a: Assay
    b: Assay
    pitch_a: float
    pitch_b: float
    candidates: tuple[str, ...]
    sections: np.ndarray | None = None
    fixed: Panel | None = None
    fold: int = -1
    eval_rows: np.ndarray | None = None

    def plan(self, seed):
        if self.fixed is not None:
            return self.fixed
        return paired_panel(self.candidates, self.a, width=256 if self.study in ("cross", "whole") else 128,
                            held_out=HIDDEN, seed=seed, markers=MARKERS.get(self.slide, ()))

    def metadata(self):
        return dict(study=self.study, source=self.source, slide=self.slide, unit=self.unit,
                    pitch_a=self.pitch_a, pitch_b=self.pitch_b, fold=self.fold,
                    n_a=len(self.a.xy), n_b=len(self.b.xy), native_a=self.a.raw.shape[0],
                    native_b=self.b.raw.shape[0], coordinates_sha256=digest(self.a.xy, self.b.xy))


def eligible(names):
    return tuple(g for g in names if not re.match(r"^(ERCC[.-]|MT-|RPL|RPS)", g.upper()))


def membership(inverse, n_bins):
    return sparse.csr_matrix((np.ones(len(inverse)), (inverse, np.arange(len(inverse)))),
                             shape=(n_bins, len(inverse)))


def occupied_grid(xy, pitch):
    """Aggregate by the physical coordinate grid, never by depth or feature values."""
    cell = np.floor(xy / pitch).astype(np.int64)
    low = np.min(cell, axis=0)
    cell -= low
    stride = int(np.max(cell[:, 1]) + 1)
    keys, index = np.unique(cell[:, 0] * stride + cell[:, 1], return_inverse=True)
    centers = (np.column_stack((keys // stride, keys % stride)) + low + .5) * pitch
    return centers, index.reshape(-1)


def regions(xy, size):
    """Four disjoint local regions near the coordinate quartiles.

    Select whole neighborhoods so that thinning does not redefine the
    apparent spatial pitch. Deterministic ties use the native row index.
    """
    if size is None or len(xy) <= size:
        return np.arange(len(xy))
    if size < 4 or size % 4:
        raise ValueError("Use a positive multiple of four target positions")
    anchors = np.quantile(xy, [.25, .75], axis=0)
    keep = np.zeros(len(xy), dtype=bool)
    for x in anchors[:, 0]:
        for y in anchors[:, 1]:
            dist = np.sum((xy - (x, y)) ** 2, axis=1)
            dist[keep] = np.inf
            keep[np.argsort(dist, kind="stable")[:size // 4]] = True
    return np.flatnonzero(keep)


def _load_assay(root, name, size=None):
    d = Path(root) / name
    m = json.loads((d / "metadata.json").read_text())
    if m["dataset_id"] != name:
        raise ValueError(f"Incorrect dataset manifest for {name}")
    with np.load(d / "arrays.npz", allow_pickle=False) as z:
        xy = np.asarray(z["coordinates"], float)
        names = tuple(z["feature_names"].astype(str).tolist())
    meta = m["metadata"]
    bins = None
    if name.startswith("xenium"):
        if "x_centroid" not in meta["cell_metadata_columns"]:
            raise ValueError("Expected native Xenium centroid coordinates")
        # Xenium centroids are already in µm. 12 is the grid width, not a
        # claim about cell spacing or a replacement for native coordinates.
        pitch = 12.
        xy, which = occupied_grid(xy, pitch)
        ids = regions(xy, size)
        lookup = np.full(len(xy), -1, dtype=np.int64)
        lookup[ids] = np.arange(len(ids))
        mapping = lookup[which]
        rows = np.flatnonzero(mapping >= 0)
        bins = membership(mapping[rows], len(ids))
        xy = xy[ids]
    elif m["platform"] == "Visium HD":
        if meta["bin_size_um"] != 16:
            raise ValueError("Expected 16 µm Visium HD bins")
        pitch = 16.
        xy *= float(meta["scalefactors"]["microns_per_pixel"])
        rows = regions(xy, size)
        xy = xy[rows]
    elif m["platform"] in ("Visium", "CytAssist"):
        # A 55 µm spot has 100 µm center spacing. Calibrate before selection.
        pitch = 100.
        nn = cKDTree(xy).query(xy, k=2, workers=1)[0][:, 1]
        xy *= pitch / np.median(nn)
        rows = slice(None)
    else:
        raise ValueError("Unsupported platform")
    counts = sparse.load_npz(d / "counts.npz")
    if not sparse.isspmatrix_csr(counts):
        raise ValueError("Expected native raw CSR counts")
    if not isinstance(rows, slice):
        counts = counts[rows]
    return Assay(names, counts, xy, bins), pitch


def cross_case(root, slide, *, size=SPOTS):
    source = PAIRS[slide]
    a, pa = _load_assay(root, source)
    b, pb = _load_assay(root, slide, size)
    candidates = eligible(set(a.column) & set(b.column))
    return Case("cross", source, slide, slide.split("_")[-1], a, b, pa, pb, candidates)


def coarsened_case(name, fold, q):
    """Release exact sums over source blocks only, excluding query blocks.

    No query counts contribute to A. The archived E13 gene list for each fold
    was generated on that fold's training rows, independent of held-out RNA.
    """
    if q not in (2, 3, 4) or name not in COARSEN or fold not in range(5):
        raise ValueError("Unsupported coarsening experiment")
    if name == data.MUX:
        z = data.mux_input()
        xy = z["xy"]
        names = tuple(map(str, z["gene_names"]))
        counts = sparse.csr_matrix(z["rna_counts"])
        splits, genes = data.mux_archive(fold)
        index = {tuple(p): i for i, p in enumerate(xy)}
        train, query = [np.asarray([index[tuple(p)] for p in splits[k]])
                        for k in ("train", "validation")]
        candidates = tuple(map(str, genes))
    else:
        d = data.input_dir() / name
        with np.load(d / "metadata.npz", allow_pickle=False) as z:
            xy = z["xy"]
            names = tuple(map(str, z["genes"]))
        counts = sparse.load_npz(d / "rna.npz").tocsr()
        folds, tiles = data.tile_folds(xy)
        query = np.flatnonzero(folds == fold)
        dist = cKDTree(xy[query]).query(xy, p=np.inf, workers=1)[0]
        train = np.flatnonzero(dist > 1.001)
        data.validate_partition(xy, train, query, tiles)
        candidates = eligible(names)
    pitch = data.PITCH[name]
    xy = (xy.astype(float) - .5) * pitch
    centers, blocks = occupied_grid(xy, pitch * q)
    train = train[~np.isin(blocks[train], blocks[query])]
    if (np.intersect1d(blocks[train], blocks[query]).size
            or cKDTree(xy[train]).query(xy[query], p=np.inf, workers=1)[0].min() <= pitch):
        raise ValueError("Guard or spatial block overlap")
    keys, inv = np.unique(blocks[train], return_inverse=True)
    source = Assay(names, counts[train], centers[keys], membership(inv, len(keys)))
    target = Assay(names, counts[query], xy[query])
    return Case("coarsen", f"{name}_q{q}", name, name, source, target,
                q * pitch, pitch, candidates, fold=fold)


def donor_cases():
    """Leave every section of a donor out together. Freeze the original 154-gene draw.

    We intersect it with the common native panel. Unassayed genes are not
    scored as zero. Up to 160 central contiguous spots per source section
    limit the panel control's cost while preserving local graph edges.
    """
    root = data.PATIENT_DIR
    manifest = json.loads((root / "manifest.json").read_text())
    genes = np.asarray(manifest["genes"])
    common = np.ones(len(genes), dtype=bool)
    slides = []
    for s in manifest["sections"]:
        accession = s["sample_accession"]
        with np.load(root / f"{accession}.npz", allow_pickle=False) as z:
            common &= z["observed_mask"].astype(bool)
            xy = z["coords"].astype(float) * np.array([50., 50. * np.sqrt(3.)])
            slides.append((s["donor_group"], accession, xy, z["eval_idx"].copy()))
    held = np.zeros(len(genes), dtype=bool)
    held[np.random.default_rng(20261230).choice(len(genes), size=154, replace=False)] = True
    panel = Panel(tuple(genes[common & ~held].tolist()), tuple(genes[common & held].tolist()))
    names = tuple(genes.tolist())

    def read(accession, rows):
        with np.load(root / f"{accession}.npz", allow_pickle=False) as z:
            return sparse.csr_matrix(z["counts_512"][rows])

    for donor in sorted({s[0] for s in slides}):
        a_xy, matrices, labels, ids = [], [], [], []
        for j, (patient, accession, xy, _) in enumerate(slides):
            if patient == donor:
                continue
            dist = np.sum((xy - np.median(xy, axis=0)) ** 2, axis=1)
            rows = np.sort(np.argsort(dist, kind="stable")[:160])
            matrices.append(read(accession, rows))
            a_xy.append(xy[rows])
            labels.extend([j] * len(rows))
            ids.append(accession)
        a = Assay(names, sparse.vstack(matrices, format="csr"), np.vstack(a_xy))
        for patient, accession, xy, evaluate in slides:
            if patient == donor:
                b = Assay(names, read(accession, slice(None)), xy)
                yield Case("donor", "+".join(ids), accession, donor, a, b, 100., 100.,
                           (), np.asarray(labels), panel, eval_rows=evaluate)
