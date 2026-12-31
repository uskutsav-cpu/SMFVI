#!/usr/bin/env python3
"""Fit the prespecified, independent GSE293065 section fields on one CPU thread."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
import gc
import json

import numpy as np
from threadpoolctl import threadpool_limits

from smfvi_ft.m2.protocol import Inputs, digest
from smfvi_ft.m6.common import CACHE, RESULT, SEEDS, check, records, threads
from smfvi_ft.m6.field import PARAMETERS, field_input, source_hashes, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    folder = CACHE / "SMFVI_GF"
    folder.mkdir(exist_ok=True, parents=True)
    sources = source_hashes()
    for row in records(RESULT / "input_manifest.csv"):
        gsm = row["gsm"]
        if args.gsm and gsm != args.gsm:
            continue
        with np.load(CACHE / "inputs" / f"{gsm}.npz", allow_pickle=False) as data:
            x = Inputs.unpack(data)
        check(digest(x.pack()) == row["input_sha256"], "M6 input mismatch")
        inputs = None
        for seed in ([args.seed] if args.seed else SEEDS):
            path = folder / f"{gsm}_{seed}.npz"
            spec = dict(model="SMFVI_GF", gsm=gsm, seed=seed, input_sha256=row["input_sha256"],
                        parameters=PARAMETERS, sources=sources)
            if path.exists():
                with np.load(path, allow_pickle=False) as f:
                    meta = json.loads(str(f["metadata"]))
                    check(all(meta[k] == v for k, v in spec.items()), f"stale field fit {path}")
                    check(meta["payload_sha256"] == digest({k: f[k] for k in f.files if k != "metadata"}),
                          f"corrupt field fit {path}")
                continue
            if inputs is None:
                inputs = field_input(x)
            latent, model, diagnostics = train(inputs, seed)
            arrays = dict(latent=latent, train_id=x.train, coords_mm=x.mm, c1_weights=inputs[4].numpy())
            arrays.update({"state/" + k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
            meta = dict(spec, **diagnostics, threads=threads(), payload_sha256=digest(arrays))
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, metadata=json.dumps(meta, sort_keys=True, allow_nan=False), **arrays)
            temp.replace(path)
            print("M6 complete", gsm, seed, latent.shape, diagnostics, flush=True)
            del latent, model, arrays
            gc.collect()


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
