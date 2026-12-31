"""Single-thread, CPU-only child interpreter. Receives only serialized model inputs."""
from __future__ import annotations

import os
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS")
for _v in THREADS:
    os.environ[_v] = "1"
os.environ.update(MPLBACKEND="Agg", TQDM_DISABLE="1", CUDA_VISIBLE_DEVICES="",
                  PYTORCH_ENABLE_MPS_FALLBACK="0", TOKENIZERS_PARALLELISM="false")
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)

import contextlib
import gc
import importlib.metadata as meta
import inspect
import json
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .cache import file_sha, save
from .protocol import CACHE, ENV, PARAMS, ROOT, Inputs, digest, models_for, require, unit_path


def resolve(model):
    if model == "MISO":
        from miso.model import Miso
        from .embedding import fit_miso
        return Miso, fit_miso
    if model == "SpatialGlue":
        from SpatialGlue.SpatialGlue_pyG import Train_SpatialGlue
        from .embedding import fit_glue
        return Train_SpatialGlue, fit_glue
    if model == "SpatialGlue_3M":
        from SpatialGlue_3M.SpatialGlue_pyG import Train_SpatialGlue
        from .embedding import fit_glue
        return Train_SpatialGlue, fit_glue
    if model == "SpaMosaic":
        from spamosaic.framework import SpaMosaic
        from .native import fit_mosaic
        return SpaMosaic, fit_mosaic
    if model == "MEFISTO":
        from mofapy2.run.entry_point import entry_point
        from .native import fit_mefisto
        return entry_point, fit_mefisto
    if model in ("totalVI", "MultiVI", "scVI"):
        from scvi.model import TOTALVI, MULTIVI, SCVI
        from .variational import fit_totalvi, fit_multivi, fit_scvi
        return {"totalVI": (TOTALVI, fit_totalvi), "MultiVI": (MULTIVI, fit_multivi),
                "scVI": (SCVI, fit_scvi)}[model]
    raise KeyError(model)


def thread_receipt():
    pools = threadpool_info()
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1, "torch threads")
    require(all(os.environ[v] == "1" for v in THREADS), "thread variable changed")
    require(all(p["num_threads"] in (1, None) for p in pools), f"thread leak {pools}")
    return {p["prefix"]: p["num_threads"] for p in pools} | {"torch": 1, "torch_interop": 1}


def train(x, model, seed, smoke, inputs_sha):
    require(model in models_for(x.name), "method not registered on this task")
    base = ROOT / ".venv/m2" / ENV[model]
    require(Path(sys.prefix).resolve() == base.resolve(), "wrong environment")
    cls, fit = resolve(model)
    src = Path(inspect.getfile(cls)).resolve()
    require(src.is_relative_to(base.resolve()), f"unexpected external package: {src}")
    if model == "SpaMosaic":
        from .neighbors import check_neighbors
        neighbor_check = check_neighbors()
    p = PARAMS[model].copy()
    if smoke:
        if model == "MEFISTO":
            p.update(iterations=8, start_opt=4, opt_freq=4, grid=3)
        elif model != "MISO":
            p["epochs"] = 2
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with threadpool_limits(limits=1):
        thread_receipt()
        start = time.monotonic()
        pred, z, state = fit(x, p, seed)
        elapsed = time.monotonic() - start
        threads = thread_receipt()
    require((pred is None) == x.joint, "missing prediction")
    require(z.shape[1] > 0 and np.isfinite(z).all(), "invalid latent")
    if pred is not None:
        require(pred.shape == (x.q, len(x.genes)) and np.isfinite(pred).all(), "invalid prediction")
    output = (CACHE / "smoke" / f"{model}.npz" if smoke else unit_path(x.name, x.fold, model, seed))
    packages = ["numpy", "torch", "scipy", "scikit-learn", "pandas", "anndata"]
    if ENV[model] == "scvi":
        packages += ["scvi-tools", "lightning", "mudata"]
    if model == "MEFISTO":
        packages += ["mofapy2"]
    if model == "SpaMosaic":
        packages += ["torch-geometric", "annoy"]
    rec = dict(model=model, seed=seed, smoke=smoke, parameters=p, elapsed_s=round(elapsed, 4),
               implementation=cls.__module__ + "." + cls.__name__,
               source_sha256=file_sha(src), adapter_sha256=file_sha(inspect.getfile(fit)),
               runtime_sha256=file_sha(ROOT / ".venv/m2/source_receipt.json"),
               input_sha256=inputs_sha, threads=threads,
               versions={k: meta.version(k) for k in packages})
    if model == "SpaMosaic":
        rec["annoy_probe_sha256"] = neighbor_check
        if not x.joint:
            require(np.ptp(pred, axis=0).max() > 0, "SpaMosaic returned only one spatial profile")
    save(output, x, pred, z, state, rec)
    return {"result": str(output), "seconds": rec["elapsed_s"]}


def run(request):
    with np.load(request["input"], allow_pickle=False) as raw:
        x = Inputs.unpack(raw)
    fingerprint = digest(x.pack())
    require(fingerprint == request["digest"], "changed input")
    for seed in request["seeds"]:
        info = train(x, request["model"], seed, request["smoke"], fingerprint)
        require(digest(x.pack()) == fingerprint, "model changed its input")
        print(json.dumps(info), file=sys.__stdout__, flush=True)
        gc.collect()


if __name__ == "__main__":
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                run(json.loads(line))
            print('{"complete":true}', flush=True)
            gc.collect()
        except BaseException:
            traceback.print_exc(file=sys.stderr)
            print('{"error":true}', flush=True)
            sys.exit(1)
