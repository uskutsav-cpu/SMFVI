#!/usr/bin/env python3
"""Fit full-section, clinical-blind M6 embeddings with the attested M2 adapters."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

os.environ.update(MPLBACKEND="Agg", TQDM_DISABLE="1", CUDA_VISIBLE_DEVICES="",
                  PYTORCH_ENABLE_MPS_FALLBACK="0", TOKENIZERS_PARALLELISM="false")

import argparse
import gc
import inspect
import json
import random
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from smfvi_ft.m2.cache import read, save
from smfvi_ft.m2.protocol import ENV, PARAMS, Inputs, digest
from smfvi_ft.m6.common import CACHE, ROOT, RESULT, SEEDS, OFFICIAL, check, records, sha, threads


def official(name):
    if name == "SpaMosaic":
        from spamosaic.framework import SpaMosaic
        from smfvi_ft.m2.native import fit_mosaic
        return SpaMosaic, fit_mosaic
    if name == "MISO":
        from miso.model import Miso
        from smfvi_ft.m2.embedding import fit_miso
        return Miso, fit_miso
    if name == "scVI":
        from scvi.model import SCVI
        from smfvi_ft.m2.variational import fit_scvi
        return SCVI, fit_scvi
    if name == "MEFISTO":
        from mofapy2.run.entry_point import entry_point
        from smfvi_ft.m2.native import fit_mefisto
        return entry_point, fit_mefisto
    raise ValueError(name)


def verify(name):
    env = (ROOT / ".venv/m2" / ENV[name]).resolve()
    check(Path(sys.prefix).resolve() == env, f"Run in .venv/m2/{ENV[name]}")
    cls, adapter = official(name)
    src = Path(inspect.getfile(cls)).resolve()
    check(src.is_relative_to(env), "unattested package path")
    facts = dict(model=name, implementation=cls.__module__ + "." + cls.__name__,
                 source_sha256=sha(src), adapter_sha256=sha(inspect.getfile(adapter)),
                 runtime_sha256=sha(ROOT / ".venv/m2/source_receipt.json"))
    if name == "SpaMosaic":
        from smfvi_ft.m2.neighbors import check_neighbors
        facts["annoy_probe_sha256"] = check_neighbors()
    ref = json.loads((ROOT / "results/m2/smoke_receipts.json").read_text())[name]
    check(all(ref[k] == v for k, v in facts.items()), f"{name}: official provenance mismatch")
    from importlib.metadata import version
    facts["versions"] = {key: version(key) for key in ref["versions"]}
    check(facts["versions"] == ref["versions"], "package version mismatch")
    return adapter, facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=OFFICIAL)
    parser.add_argument("--gsm")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    name = args.model
    fit, facts = verify(name)
    inputs = records(RESULT / "input_manifest.csv")
    if args.gsm:
        inputs = [r for r in inputs if r["gsm"] == args.gsm]
    check(inputs, "empty request")
    for row in inputs:
        gsm = row["gsm"]
        with np.load(CACHE / "inputs" / f"{gsm}.npz", allow_pickle=False) as raw:
            original = Inputs.unpack(raw)
        check(digest(original.pack()) == row["input_sha256"], "stale or corrupted input")
        x = original
        if name == "MEFISTO":
            # All-zero channels have undefined Gaussian scale in mofapy2.
            keep = x.target.std(0) > 0
            x = replace(x, genes=x.genes[keep], target=x.target[:, keep], counts=x.counts[:, keep]).check()
        for seed in ([args.seed] if args.seed else SEEDS):
            file = CACHE / name / f"{gsm}_{seed}.npz"
            spec = dict(facts, seed=seed, gsm=gsm, parameters=PARAMS[name], smoke=False,
                        input_sha256=row["input_sha256"], adapter_input_sha256=digest(x.pack()),
                        dropped_constants=len(original.genes)-len(x.genes))
            if file.exists():
                meta, _ = read(file)
                check(all(meta[k] == v for k, v in spec.items()), f"stale output {file}")
                continue
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            start = time.monotonic()
            with threadpool_limits(limits=1):
                threads()
                pred, z, state = fit(x, PARAMS[name].copy(), seed)
                pools = threads()
            check(digest(x.pack()) == spec["adapter_input_sha256"], "adapter mutated inputs")
            check(pred is None and z.shape[0] == x.n and np.isfinite(z).all() and
                  np.max(np.std(z, axis=0)) > 1e-8, f"invalid embedding {file}")
            meta = dict(spec, threads=pools, elapsed_s=round(time.monotonic()-start, 4))
            save(file, x, None, z, state, meta)
            print("M6 complete", name, gsm, seed, z.shape, meta["elapsed_s"], flush=True)
            del pred, z, state
            gc.collect()


if __name__ == "__main__":
    main()
