"""Fail closed on provenance, missing cases, shape, alignment and altered data."""
from __future__ import annotations

from importlib import metadata
from pathlib import Path
from hashlib import sha256
import base64
import json
import subprocess
import sys
import numpy as np

from .cache import file_sha, read
from .protocol import (CACHE, ENV, PARAMS, ROOT, kind, plan, require, schedule,
                       unit_path)
from .interpolation import gp_path

IMPLEMENTATION = {
    "SpaMosaic": "spamosaic.framework.SpaMosaic",
    "SpatialGlue": "SpatialGlue.SpatialGlue_pyG.Train_SpatialGlue",
    "SpatialGlue_3M": "SpatialGlue_3M.SpatialGlue_pyG.Train_SpatialGlue",
    "MISO": "miso.model.Miso",
    "totalVI": "scvi.model._totalvi.TOTALVI",
    "MultiVI": "scvi.model._multivi.MULTIVI",
    "scVI": "scvi.model._scvi.SCVI",
    "MEFISTO": "mofapy2.run.entry_point.entry_point",
}
ADAPTER = {"SpaMosaic": "native.py", "SpatialGlue": "embedding.py", "SpatialGlue_3M": "embedding.py",
           "MISO": "embedding.py", "totalVI": "variational.py", "MultiVI": "variational.py",
           "scVI": "variational.py", "MEFISTO": "native.py", "MEFISTO_interpolation": "interpolation.py"}
MODULE = Path(__file__).resolve().parent
ENV_ROOT = ROOT / ".venv/m2"
PY_SITE = f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"


def verify_package(site, distro, version):
    """Compare the installed package's Python modules against its wheel RECORD."""
    d = next(d for d in metadata.distributions(path=[site]) if d.name.lower() == distro)
    require(d.version == version, "installed distribution changed")
    hashes = {}
    for entry in d.files:
        if entry.suffix != ".py" or not entry.hash:
            continue
        path = d.locate_file(entry)
        if str(entry) == "scvi/__init__.py":
            path = path.with_suffix(".py.orig")
        checksum = sha256(path.read_bytes())
        encoded = base64.urlsafe_b64encode(checksum.digest()).decode().rstrip("=")
        require(entry.hash.mode == "sha256" and encoded == entry.hash.value,
                f"installed source no longer matches RECORD: {entry}")
        hashes[str(entry)] = checksum.hexdigest()
    require(len(hashes) > 20, "incomplete package")
    return {"name": distro, "version": d.version, "python_files": len(hashes),
            "aggregate_sha256": sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def installations(sources):
    receipt = json.loads((ENV_ROOT / "source_receipt.json").read_text())
    copies = {}
    for key, (remote, rev, package) in sources.items():
        repo = ROOT / "repos/m2" / remote.split("/")[-1]
        def git(*args, repo=repo):
            return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
        origin = git("remote", "get-url", "origin").removesuffix(".git")
        require(origin == f"https://github.com/{remote}" and git("rev-parse", "HEAD") == rev
                and git("status", "--porcelain") == "", f"modified official checkout {remote}")
        copies[key] = dict(origin=origin, revision=rev, module=package)
    for key, (before, after) in receipt.items():
        env, rel = key.split("/", 1)
        if env == "scvi":
            target = ENV_ROOT / "scvi" / PY_SITE / "scvi" / rel
            src = target.with_suffix(".py.orig")
        else:
            remote, _, package = sources[env]
            src = ROOT / "repos/m2" / remote.split("/")[-1] / package / rel
            if env == "scatter":
                env, package = "spamosaic", "m2_scatter"
            target = ENV_ROOT / env / PY_SITE / package / rel
        require(file_sha(src) == before and file_sha(target) == after,
                f"runtime integrity failure in {key}")
    wheels = [verify_package(ENV_ROOT / env / PY_SITE, distro, version)
              for env, distro, version in (("scvi", "scvi-tools", "1.5.3"),
                                            ("mefisto", "mofapy2", "0.7.5"))]
    site = ENV_ROOT / "spamosaic" / PY_SITE
    annoy = next(d for d in metadata.distributions(path=[site]) if d.name.lower() == "annoy")
    extensions = [f for f in annoy.files if f.suffix in (".so", ".pyd") and f.name.startswith("annoylib.")]
    require(annoy.version == "1.17.3" and len(extensions) == 1, "unverified Annoy installation")
    ext = extensions[0]
    binary = sha256(annoy.locate_file(ext).read_bytes())
    encoded = base64.urlsafe_b64encode(binary.digest()).decode().rstrip("=")
    require(ext.hash.mode == "sha256" and ext.hash.value == encoded, "changed Annoy extension")
    backend = dict(name="annoy", version=annoy.version, binary_sha256=binary.hexdigest(),
                   neighbors=10, queries=25, metrics=["euclidean", "manhattan"])
    return {"checkouts": copies, "distributions": wheels, "original_runtime_sha256": receipt,
            "spamosaic_neighbors": backend}


def verify_threads(m):
    threads = m["threads"]
    require(threads.get("torch") == threads.get("torch_interop") == 1
            and all(n in (1, None) for n in threads.values()), "unlocked worker")


def smoke_receipts():
    result = {}
    for key in ADAPTER:
        model = "MEFISTO" if key == "MEFISTO_interpolation" else key
        m, a = read(CACHE / "smoke" / f"{key}.npz")
        require(m["model"] == model and m["smoke"] and m["seed"] == 17,
                "invalid smoke receipt")
        verify_threads(m)
        require(m["implementation"] == IMPLEMENTATION[model], "unexpected official class")
        cls_path = Path(*m["implementation"].split(".")[:-1]).with_suffix(".py")
        installed = ENV_ROOT / ENV[model] / PY_SITE / cls_path
        require(file_sha(installed) == m["source_sha256"] and
                file_sha(MODULE / ADAPTER[key]) == m["adapter_sha256"] and
                file_sha(ENV_ROOT / "source_receipt.json") == m["runtime_sha256"], "stale smoke receipt")
        require(np.ptp(a["prediction"]) > 0 and np.ptp(a["latent"]) > 0, "empty smoke output")
        if model == "SpaMosaic":
            require(len(m.get("annoy_probe_sha256", "")) == 64 and np.ptp(a["prediction"], axis=0).max() > 0,
                    "missing native neighbor validation or constant SpaMosaic smoke output")
        result[key] = dict(m, latent_shape=list(a["latent"].shape),
                           prediction_shape=list(a["prediction"].shape),
                           state_arrays=sum(k.startswith("state/") for k in a))
    return result


def readout_error(model, a):
    """Numerically reconstruct applicable predictions from the stored state."""
    if not len(a["query_id"]):
        return None
    if model.startswith("SpatialGlue") or model == "MISO":
        scaled = a["latent"].copy()
        scaled -= a["state/probe_mean"].astype(scaled.dtype)
        scaled /= a["state/probe_scale"].astype(scaled.dtype)
        p = scaled @ a["state/probe_weight"].T + a["state/probe_intercept"]
    elif model == "MEFISTO":
        p = (a["latent"] @ a["state/W0"].T) * a["state/rna_sd"] + a["state/rna_mu"]
    else:
        return None
    err = float(np.max(np.abs(p - a["prediction"])))
    require(err < 2e-5, f"stored {model} readout mismatch {err}")
    return err


class Ledger:
    """The scorer will emit no complete manifest until every expected item verifies."""
    def __init__(self):
        self.smoke = smoke_receipts()
        self.rows = []

    def inspect(self, x, model, seed, fingerprint, *, gsm=None):
        task = "patient_gp" if gsm else kind(x.name)
        key = "MEFISTO_interpolation" if gsm else model
        path = gp_path(x.name, gsm, seed) if gsm else unit_path(x.name, x.fold, model, seed)
        m, a = read(path)
        require((m["name"], m["fold"], m["model"], m["seed"], m.get("gsm")) ==
                (x.name, x.fold, model, seed, gsm), f"mislabelled {path}")
        require(not m["smoke"] and m["parameters"] == PARAMS[model], "nonproduction artifact")
        require(m["input_sha256"] == fingerprint, f"stale training input {path}")
        for field in ("implementation", "source_sha256", "adapter_sha256", "runtime_sha256", "versions"):
            require(m[field] == self.smoke[key][field], f"unverified {field} in {path}")
        if model == "SpaMosaic":
            require(m.get("annoy_probe_sha256") == self.smoke[key]["annoy_probe_sha256"],
                    "unverified SpaMosaic native neighbors")
            if not x.joint:
                require(np.ptp(a["prediction"], axis=0).max() > 0, "empty SpaMosaic spatial readout")
        verify_threads(m)
        selected = slice(None) if x.joint else slice(x.n, None)
        for k, v in (("train_id", x.train), ("query_id", x.query), ("gene", x.genes),
                     ("coords_mm", x.mm[selected]), ("batch", x.batch[selected])):
            require(np.array_equal(a[k], v), f"alignment {k} in {path}")
        require(a["latent"].shape[1] > 0, "zero-dimensional latent")
        if model == "scVI" and not x.joint:
            idx, weight = a["state/idw_idx"], a["state/idw_weight"]
            require(idx.shape == weight.shape == (x.q, 8) and (idx >= 0).all() and (idx < x.n).all(),
                    "scVI interpolation outside training support")
            require((x.batch[idx] == x.batch[x.n:, None]).all() and np.allclose(weight.sum(1), 1.),
                    "cross-section interpolation")
        err = readout_error(model, a)
        self.rows.append(dict(task=task, dataset=x.name, fold=x.fold, model=model, seed=seed,
                              section=gsm or "", path="archives/m2/" + path.relative_to(CACHE).as_posix(),
                              matched_reference=seed in schedule(x.name, x.fold),
                              n_train=x.n, n_query=x.q, n_genes=len(x.genes), dim=a["latent"].shape[1],
                              n_state=sum(k.startswith("state/") for k in a), readout_max_error=err,
                              elapsed_s=m["elapsed_s"], threads=1, bytes=path.stat().st_size,
                              annoy_probe_sha256=m.get("annoy_probe_sha256", ""),
                              input_sha256=fingerprint, payload_sha256=m["payload_sha256"],
                              source_sha256=m["source_sha256"], adapter_sha256=m["adapter_sha256"],
                              sha256=file_sha(path)))
        return a

    def check(self, gp_keys):
        expected = {(kind(n), n, f, m, s, "") for n, f, m, s in plan()}
        expected |= {("patient_gp", n, 0, "MEFISTO", s, gsm) for n, gsm, s in gp_keys}
        got = {(r["task"], r["dataset"], r["fold"], r["model"], r["seed"], r["section"])
               for r in self.rows}
        require(got == expected and len(self.rows) == len(expected) == 2085, "incomplete gauntlet")
        require(len({r["path"] for r in self.rows}) == len(expected), "duplicate files")
