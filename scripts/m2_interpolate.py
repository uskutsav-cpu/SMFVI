#!/usr/bin/env python3
"""Run the official MEFISTO GP prediction API for each GSE293065 partition."""
from __future__ import annotations
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from smfvi_ft.m2.cache import file_sha, read
from smfvi_ft.m2.data import PATIENT_DIR, patients
from smfvi_ft.m2.interpolation import gp_path, section_support
from smfvi_ft.m2.protocol import (CACHE, PARAMS, PATIENT_SEEDS, PROTOCOLS, ROOT,
                                   digest, require)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=PROTOCOLS)
    parser.add_argument("--sections", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, choices=PATIENT_SEEDS, default=PATIENT_SEEDS)
    parser.add_argument("--min-free-mb", type=int, default=360)
    args = parser.parse_args()
    names = [s["sample_accession"] for s in json.loads((PATIENT_DIR / "manifest.json").read_text())["sections"]]
    require(not args.sections or set(args.sections) <= set(names), "unknown section")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               PYTHONPATH=str(SRC) + os.pathsep + str(ROOT / "src"), M2_ROOT=str(ROOT),
               M2_CACHE=str(CACHE), TQDM_DISABLE="1", MPLBACKEND="Agg")
    for key in ("M2_INPUT", "M2_KIT", "M2_PAIR", "M2_RESULTS"):
        env.pop(key, None)
    out = CACHE / "logs" / ("MEFISTO_GP.smoke.log" if args.smoke else "MEFISTO_GP.log")
    out.parent.mkdir(exist_ok=True, parents=True)
    if not args.smoke:
        sm, _ = read(CACHE / "smoke/MEFISTO_interpolation.npz")
        require(sm["smoke"] and sm["variant"] == "predict_factor" and
                sm["adapter_sha256"] == file_sha(SRC / "smfvi_ft/m2/interpolation.py"),
                "perform a GP smoke test before production")
    for protocol in (["contiguous"] if args.smoke else args.protocols):
        pool = patients(protocol)
        for i, gsm in enumerate(names[:1] if args.smoke else names):
            if not args.smoke and args.sections and gsm not in args.sections:
                continue
            with np.load(PATIENT_DIR / (gsm + ".npz"), allow_pickle=False) as data:
                obs = data["observed_mask"]
            x = section_support(pool, i, obs, smoke=args.smoke)
            h = digest(x.pack())
            seeds = []
            for seed in ([17] if args.smoke else args.seeds):
                path = gp_path(protocol, gsm, seed)
                if path.exists() and not args.smoke:
                    rec, _ = read(path)
                    require([rec[k] for k in ("name", "gsm", "seed", "input_sha256")] ==
                            [protocol, gsm, seed, h] and rec["parameters"] == PARAMS["MEFISTO"]
                            and not rec["smoke"], "stale GP cache")
                    for key in ("source_sha256", "runtime_sha256", "adapter_sha256"):
                        require(sm[key] == rec[key], "GP implementation mismatch")
                else:
                    seeds.append(seed)
            if not seeds:
                continue
            require(shutil.disk_usage(CACHE).free > args.min_free_mb * 2**20, "disk reserve")
            print(protocol, gsm, x.n, x.q, seeds, flush=True)
            with TemporaryDirectory(dir=CACHE, prefix="gp-") as folder, out.open("a") as log:
                env["TMPDIR"] = folder
                target = Path(folder) / "masked.npz"
                np.savez(target, **x.pack())
                req = dict(input=str(target), gsm=gsm, seeds=seeds, smoke=args.smoke, digest=h)
                subprocess.run([str(ROOT / ".venv/m2/mefisto/bin/python"), "-B", "-u", "-m",
                                "smfvi_ft.m2.interpolation"], input=json.dumps(req) + "\n",
                               env=env, cwd=folder, text=True, check=True, stdout=log, stderr=log)
        del pool


if __name__ == "__main__":
    main()
