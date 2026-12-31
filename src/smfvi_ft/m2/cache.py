"""Portable, atomic NumPy caches with numeric inference state and no pickle."""
from __future__ import annotations
import json
from pathlib import Path
import os
from hashlib import sha256
import numpy as np

from .protocol import Inputs, MODELS, PARAMS, digest, require, unit_path


def file_sha(path):
    h = sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path, *, verify=True):
    with np.load(path, allow_pickle=False) as z:
        arr = dict(z)
    meta = json.loads(str(arr.pop("metadata")))
    if verify:
        require(digest(arr) == meta["payload_sha256"], f"corrupt cache {path}")
        require(meta["schema"] == 1 and meta["model"] in MODELS, "invalid method")
        require(all(np.isfinite(a).all() for a in arr.values() if a.dtype.kind in "fc"),
                "nonfinite cache entry")
        require(any(k.startswith("state/") for k in arr), "missing inference state")
        n = len(arr["query_id"]) or len(arr["train_id"])
        require(arr["latent"].ndim == 2 and len(arr["latent"]) == n, "latent axis")
        require(arr["coords_mm"].shape == (n, 2), "coordinate axis")
        require(arr["prediction"].shape == (len(arr["query_id"]), len(arr["gene"])),
                "prediction axis")
    return meta, arr


def load(name, fold, model, seed):
    """Load aligned rows and inference state. All identifiers refer to original rows."""
    meta, arr = read(unit_path(name, fold, model, seed))
    require([meta[k] for k in ("name", "fold", "model", "seed")] == [name, fold, model, seed],
            "cache key mismatch")
    require(not meta["smoke"] and meta["parameters"] == PARAMS[model], "configuration mismatch")
    return meta, arr


def save(path: Path, x: Inputs, prediction, latent, state, meta):
    selected = slice(None) if x.joint else slice(x.n, None)
    arr = {
        "train_id": x.train.astype(np.int32), "query_id": x.query.astype(np.int32),
        "batch": x.batch[selected], "gene": x.genes.astype(str), "coords_mm": x.mm[selected],
        "latent": np.asarray(latent, np.float32),
        "prediction": (np.empty((0, len(x.genes)), np.float32) if x.joint
                       else np.asarray(prediction, np.float32)),
    }
    for key, value in state.items():
        a = np.asarray(value)
        require(a.dtype.kind in "bifu", f"unsupported checkpoint type {key}")
        arr["state/" + key] = a
    metadata = dict(meta, schema=1, name=x.name, fold=x.fold, payload_sha256=digest(arr))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    try:
        with tmp.open("xb") as f:
            np.savez_compressed(f, **arr, metadata=json.dumps(metadata, sort_keys=True, allow_nan=False))
            f.flush()
            os.fsync(f.fileno())
        read(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return metadata


def torch_state(arr, prefix="model."):
    """Convert a named checkpoint component into a load_state_dict mapping."""
    import torch
    key = "state/" + prefix
    state = {k[len(key):]: torch.from_numpy(v.copy()) for k, v in arr.items() if k.startswith(key)}
    require(bool(state), f"missing component {prefix}")
    return state


def load_oof(name, model, seed=17):
    """Align all five query partitions to original spot and gene identifiers.

    Missing fold-panel genes are explicit NaNs with a Boolean availability
    matrix. Latents come from independent fits. Keep the fold column when
    interpreting them, since a common latent basis is not assumed.
    """
    from .protocol import PAIRED, SEEDS, models_for
    require(name in PAIRED and model in models_for(name) and seed in SEEDS,
            "invalid rotation")
    folds = [load(name, fold, model, seed)[1] for fold in range(5)]
    rows = np.concatenate([a["query_id"] for a in folds])
    order = np.argsort(rows)
    require(len(np.unique(rows)) == len(rows), "overlapping query folds")
    genes = np.unique(np.concatenate([a["gene"] for a in folds]))
    prediction = np.full((len(rows), len(genes)), np.nan, dtype=np.float32)
    selected = np.empty(len(rows), np.int8)
    at = 0
    for fold, a in enumerate(folds):
        require(len(np.unique(a["gene"])) == len(a["gene"]), "ambiguous panel")
        slc = slice(at, at + len(a["query_id"]))
        prediction[slc, np.searchsorted(genes, a["gene"])] = a["prediction"]
        selected[slc] = fold
        at = slc.stop
    return {"query_id": rows[order], "gene": genes, "prediction": prediction[order],
            "assayed": np.isfinite(prediction[order]), "fold": selected[order],
            "coords_mm": np.vstack([a["coords_mm"] for a in folds])[order],
            "latent": np.vstack([a["latent"] for a in folds])[order]}


def load_patient_gp(protocol, gsm, seed=101):
    """Return support-only MEFISTO interpolation for one assayed section."""
    from .protocol import PROTOCOLS, PATIENT_SEEDS
    from .interpolation import gp_path
    require(protocol in PROTOCOLS and gsm.startswith("GSM") and gsm[3:].isdigit()
            and seed in PATIENT_SEEDS, "invalid patient key")
    m, a = read(gp_path(protocol, gsm, seed))
    require((m["name"], m["gsm"], m["model"], m["variant"], m["seed"], m["smoke"]) ==
            (protocol, gsm, "MEFISTO", "predict_factor", seed, False), "GP key mismatch")
    require(m["parameters"] == PARAMS["MEFISTO"], "different GP parameters")
    return m, a


def load_patients(protocol, model, seed=101):
    """Return query predictions for all 25 accessions, restricted to assayed genes.

    Both routes expose identical rows, genes and coordinates. The pooled scVI
    file is decoded just once. Only the release manifest and split assignments
    are needed alongside the prediction cache, without any raw RNA files.
    """
    from .protocol import PATIENT_SEEDS, PROTOCOLS, RESULTS, ROOT
    require(model in ("MEFISTO", "scVI") and protocol in PROTOCOLS and seed in PATIENT_SEEDS,
            "invalid patient prediction route")
    manifest = json.loads((ROOT / "data/gse293065_compact/manifest.json").read_text())
    panel = np.asarray(manifest["genes"])
    pooled = load(protocol, 0, model, seed)[1] if model == "scVI" else None
    if pooled is not None:
        require(np.array_equal(panel, pooled["gene"]), "different pooled panel")
    result, offset = {}, 0
    with np.load(RESULTS / "patient_assignments.npz", allow_pickle=False) as splits:
        for i, rec in enumerate(manifest["sections"]):
            gsm = rec["sample_accession"]
            key = f"{protocol}__{gsm}__"
            local = splits[key + "query"]
            genes = splits[key + "assayed"]
            xy = splits[key + "mm"][len(splits[key + "train"]):]
            if pooled is None:
                _, a = load_patient_gp(protocol, gsm, seed)
                require(np.all(a["batch"] == i), "incorrect GP section")
                qs, cols = slice(None), slice(None)
            else:
                a = pooled
                qs, cols = pooled["batch"] == i, genes
            require(np.array_equal(a["query_id"][qs], local + offset)
                    and np.array_equal(a["coords_mm"][qs], xy)
                    and np.array_equal(a["gene"][cols], panel[genes]), "misaligned patient cache")
            result[gsm] = dict(local_id=local, query_id=local + offset, donor=rec["donor_group"],
                               gene=panel[genes], coords_mm=xy, latent=a["latent"][qs],
                               prediction=a["prediction"][qs][:, cols])
            offset += int(rec["in_tissue_spots"])
    require(len(result) == 25, "missing patient section")
    return result
