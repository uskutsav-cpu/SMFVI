"""Frozen comparisons and transport contract, independent of any reference model."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(os.getenv("M2_ROOT", Path(__file__).resolve().parents[3])).resolve()
CACHE = Path(os.getenv("M2_CACHE", ROOT / "archives/m2")).resolve()
RESULTS = Path(os.getenv("M2_RESULTS", ROOT / "results/m2")).resolve()
SEEDS = (7, 17, 29, 43, 59)
PATIENT_SEEDS = (101, 202, 303, 404, 505)
DEV = ("humantonsil", "mousespleen")
CITE = DEV + ("humanspleen", "humanthymus", "humanskin", "humanGBM",
              "mousecolon", "mouseintestine", "mousekidney")
DBIT = ("dbit0702", "dbit0713", "dbit0719", "dbit0725")
MUX = "GSE263333_E13"
PAIRED = CITE + DBIT + (MUX,)
PROTOCOLS = ("contiguous", "tile")
INTEGRATION = ("DBiT", "Osteo", "HumanCITE")
MODELS = ("SpaMosaic", "SpatialGlue", "SpatialGlue_3M", "MISO", "totalVI",
          "MultiVI", "scVI", "MEFISTO")
ENV = dict(zip(MODELS, ("spamosaic", "glue", "glue3", "miso", "scvi", "scvi",
                         "scvi", "mefisto"), strict=True))
# All choices are fixed globally. No candidate search or validation-based stopping.
PARAMS = {
    "SpaMosaic": dict(epochs=100, lr=0.001, temperature=0.1, neighbors=10,
                      mini_batch=256, architecture="wlgcn"),
    "SpatialGlue": dict(epochs=200, dim=16, lr=0.001, spatial_neighbors=3),
    "SpatialGlue_3M": dict(epochs=200, dim=16, lr=0.001, spatial_neighbors=3),
    "MISO": dict(epochs=1000, neighbors=8, sparse=True),
    "totalVI": dict(epochs=80, hidden=48, latent=16, batch_size=256, samples=16),
    "MultiVI": dict(epochs=80, hidden=48, latent=16, batch_size=256, samples=16),
    "scVI": dict(epochs=60, hidden=64, latent=16, batch_size=256, samples=16),
    "MEFISTO": dict(iterations=30, factors=6, inducing_min=100, grid=5,
                    start_opt=10, opt_freq=10, inducing_fraction=0.03),
}
# Common width for fixed out-of-sample readout of integration-only methods.
RIDGE_ALPHA = 10.0


def models_for(key):
    if key == MUX:
        return ("SpaMosaic", "SpatialGlue_3M", "MISO", "MultiVI", "MEFISTO")
    if key in CITE + DBIT + ("DBiT", "HumanCITE"):
        return ("SpaMosaic", "SpatialGlue", "MISO", "totalVI", "MEFISTO")
    if key == "Osteo":
        return ("SpaMosaic", "SpatialGlue", "MISO", "scVI", "MEFISTO")
    if key in PROTOCOLS:
        return ("scVI",)
    raise KeyError(key)


def schedule(name, fold):
    if name in PROTOCOLS:
        return PATIENT_SEEDS
    # Exactly match the 117 + 25 cached reference runs. All 70 folds have seed 17.
    if name in CITE + DBIT and fold != 0:
        return (17,)
    return SEEDS


def official_schedule(name, fold):
    """Five independent rotations for every method. Do not expand the GF reference."""
    return SEEDS if name in PAIRED else schedule(name, fold)


def plan(*, matched_only=False):
    seeds_for = schedule if matched_only else official_schedule
    for name in PAIRED + INTEGRATION + PROTOCOLS:
        for fold in range(5 if name in PAIRED else 1):
            for model in models_for(name):
                for seed in seeds_for(name, fold):
                    yield name, fold, model, seed


def kind(name):
    if name in PAIRED:
        return "paired"
    if name in INTEGRATION:
        return "integration"
    if name in PROTOCOLS:
        return "patient"
    raise KeyError(name)


def unit_path(name, fold, model, seed):
    return CACHE / kind(name) / name / f"fold{fold}" / f"{model}_{seed}.npz"


def digest(arrays):
    h = sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        if a.dtype.hasobject:
            raise TypeError(f"Object arrays not permitted in artifacts ({key})")
        h.update(json.dumps([key, a.dtype.str, a.shape]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Inputs:
    """Rows are always [training, query]. No query or guard RNA field exists.

    RNA counts, libraries and supervised targets have n_train rows. Only coordinates,
    observed companion measurements and section IDs may also contain query rows.
    Integration is a separate fully observed task with no query rows.
    """
    name: str
    fold: int
    train: np.ndarray
    query: np.ndarray
    genes: np.ndarray
    mm: np.ndarray
    batch: np.ndarray
    counts: np.ndarray
    library: np.ndarray
    target: np.ndarray
    views: tuple[np.ndarray, ...]
    raw: tuple[np.ndarray, ...]

    @property
    def n(self):
        return len(self.train)

    @property
    def joint(self):
        return self.name in INTEGRATION

    @property
    def q(self):
        return len(self.query)

    def check(self):
        n, q, g = self.n, self.q, len(self.genes)
        require(n > 20 and g > 0 and (self.joint == (q == 0)), "invalid row count")
        ids = np.concatenate([self.train, self.query])
        require(len(np.unique(ids)) == n + q and np.min(ids) >= 0, "overlap or duplicate row")
        require(self.counts.shape == (n, g) and self.target.shape == (n, 0 if self.name in PROTOCOLS else g), "RNA beyond support")
        require(self.library.shape == (n,), "non-training library information")
        require(self.mm.shape == (n + q, 2) and self.batch.shape == (n + q,), "alignment")
        require((self.counts >= 0).all() and (self.library >= 0).all(), "negative count")
        require(np.all(self.library + 0.5 >= self.counts.sum(1)), "RNA exceeds library")
        require(np.isfinite(self.counts).all() and np.isfinite(self.library).all()
                and np.isfinite(self.mm).all() and np.isfinite(self.target).all(), "nonfinite inputs")
        require(len(self.views) == len(self.raw), "companion view mismatch")
        if self.name in PAIRED:
            require(len(self.views) == (2 if self.name == MUX else 1), "wrong modalities")
        for x in (*self.views, *self.raw):
            require(x.ndim == 2 and len(x) == n + q and np.isfinite(x).all(),
                    "companion corrupted")
        return self

    def pack(self):
        self.check()
        a = {k: np.asarray(v) for k, v in vars(self).items() if k not in ("views", "raw")}
        for i, (view, raw) in enumerate(zip(self.views, self.raw, strict=True)):
            a[f"view{i}"], a[f"raw{i}"] = view, raw
        return a

    @classmethod
    def unpack(cls, arrays):
        d = dict(arrays)
        k = sum(name.startswith("view") for name in d)
        d["views"] = tuple(d.pop(f"view{i}") for i in range(k))
        d["raw"] = tuple(d.pop(f"raw{i}") for i in range(k))
        d["name"], d["fold"] = str(d["name"]), int(d["fold"])
        return cls(**d).check()


def standardize(x, n):
    mu, sd = x[:n].mean(0), np.maximum(x[:n].std(0), 1e-4)
    return ((x - mu) / sd).astype(np.float32), mu, sd


def projection(x, n, d=24):
    v = np.linalg.svd(x[:n], full_matrices=False)[2][:d].T
    return np.asarray(x @ v, dtype=np.float32), v


def counts_with_remainder(data):
    """Keep the trained likelihood's denominator on the full-library scale."""
    remainder = np.maximum(data.library - data.counts.sum(axis=1, dtype=np.float64), 0)
    c = np.column_stack([data.counts, remainder]).astype(np.float32)
    require(np.allclose(c, np.round(c), atol=1e-4, rtol=0), "non-integer sequencing counts")
    return c
