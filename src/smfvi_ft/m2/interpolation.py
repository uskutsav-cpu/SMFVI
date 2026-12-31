"""MEFISTO support-only spatial interpolation at entirely new coordinates.

The paired assay uses the official conditional missing-view API. Here even
the query locations are excluded from fitting. No RNA or companion is
available for those rows. Run this module only in the mofapy2 environment.
"""
from __future__ import annotations

if __name__ == "__main__":
    from .worker import thread_receipt, torch  # locks threads before numeric imports

import importlib.metadata
import inspect
import json
from pathlib import Path
import random
import sys
import time
import gc
import numpy as np

from .cache import file_sha, save
from .protocol import (CACHE, PARAMS, PATIENT_SEEDS, PROTOCOLS, ROOT, Inputs,
                       digest, require, standardize)


def gp_path(protocol, gsm, seed):
    return CACHE / "patient_gp" / protocol / gsm / f"MEFISTO_{seed}.npz"


def section_support(pool, index, observed, *, smoke=False):
    """Restrict to genes assayed on this section using the platform feature manifest."""
    require(pool.name in PROTOCOLS, "unexpected cohort")
    a = np.flatnonzero(pool.batch[:pool.n] == index)
    b = np.flatnonzero(pool.batch[pool.n:] == index)
    if smoke:
        a, b = a[:180], b[:64]
    c = np.r_[a, b + pool.n]
    return Inputs(pool.name, 0, pool.train[a], pool.query[b], pool.genes[observed],
                  pool.mm[c], pool.batch[c], pool.counts[a][:, observed], pool.library[a],
                  np.empty((len(a), 0), np.float32), (), ()).check()


def fit_gp(x, p, seed):
    from mofapy2.run.entry_point import entry_point

    median = np.median(x.library[x.library > 0])
    v = np.zeros(x.counts.shape, np.float64)
    nz = x.library > 0
    v[nz] = np.log1p(x.counts[nz] * (float(median) / x.library[nz, None].astype(float)))
    y, mu, sd = standardize(v, x.n)
    coords_mm = x.mm[:x.n].astype(np.float64)
    ent = entry_point()
    ent.set_data_options(scale_views=False, center_groups=False, use_float32=False)
    ent.set_data_matrix([[y.astype(np.float64)]], likelihoods=["gaussian"])
    ent.set_covariates(coords_mm, covariates_names=["x_mm", "y_mm"])
    ent.set_model_options(factors=p["factors"], spikeslab_weights=False, ard_weights=True)
    ent.set_train_options(iter=p["iterations"], seed=seed, quiet=True, gpu_mode=False,
                          nostop=True, freqELBO=p["iterations"], startELBO=p["iterations"])
    ent.set_smooth_options(sparseGP=True, frac_inducing=p["inducing_fraction"],
                           start_opt=p["start_opt"], n_grid=p["grid"],
                           opt_freq=p["opt_freq"], model_groups=False, scale_cov=False)
    ent.build()
    ent.run()
    nodes = ent.model.nodes
    require(nodes["Z"].getExpectations()["E"].shape[0] == x.n, "fit included query rows")
    new = x.mm[x.n:].astype(np.float64)
    # mofapy2 sorts and deduplicates requested coordinates. Undo that permutation.
    unique, inverse = np.unique(new, axis=0, return_inverse=True)
    require(len(unique) == x.q, "duplicate query coordinates")
    require(len(np.unique(x.mm, axis=0)) == x.n + x.q, "unseen positions required")
    ent.predict_factor(new_covariates=new, uncertainty=False)
    require(np.array_equal(ent.Zpredictions["values"], unique), "unexpected coordinate order")
    z = ent.Zpredictions["mean"][inverse.reshape(-1)]
    w = nodes["W"].getExpectations()[0]["E"]
    prediction = (z @ w.T) * sd + mu
    gp = nodes["Sigma"].getParameters()
    state = {"rna_mu": mu, "rna_sd": sd, "support_median": median,
             "Z_train": nodes["Z"].getExpectations()["E"], "W0": w,
             "U": nodes["U"].getExpectations()["E"], "mm": coords_mm,
             "inducing": np.asarray(ent.smooth_opts["idx_inducing"]),
             "scale": gp["scale"], "lengthscale": gp["l"]}
    return prediction, z, state


def worker():
    from mofapy2.run.entry_point import entry_point
    from threadpoolctl import threadpool_limits
    base = ROOT / ".venv/m2/mefisto"
    src = Path(inspect.getfile(entry_point)).resolve()
    require(Path(sys.prefix).resolve() == base.resolve() and src.is_relative_to(base.resolve()),
            "MEFISTO environment mismatch")
    req = json.loads(sys.stdin.readline())
    gsm, smoke, fingerprint = req["gsm"], req["smoke"], req["digest"]
    require(gsm.startswith("GSM") and gsm[3:].isdigit(), "bad section")
    with np.load(req["input"], allow_pickle=False) as data:
        x = Inputs.unpack(data)
    require(digest(x.pack()) == fingerprint, "changed input")
    p = PARAMS["MEFISTO"].copy()
    if smoke:
        p.update(iterations=8, start_opt=4, opt_freq=4, grid=3)
    for seed in req["seeds"]:
        require((smoke and seed == 17) or seed in PATIENT_SEEDS, "invalid seed")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        with threadpool_limits(limits=1):
            thread_receipt()
            start = time.monotonic()
            pred, z, state = fit_gp(x, p, seed)
            elapsed = time.monotonic() - start
            threads = thread_receipt()
        require(digest(x.pack()) == fingerprint, "changed input after fit")
        path = (CACHE / "smoke/MEFISTO_interpolation.npz" if smoke else gp_path(x.name, gsm, seed))
        rec = dict(model="MEFISTO", variant="predict_factor", gsm=gsm, seed=seed, smoke=smoke,
                   parameters=p, elapsed_s=round(elapsed, 4), threads=threads,
                   implementation=entry_point.__module__ + ".entry_point",
                   source_sha256=file_sha(src), adapter_sha256=file_sha(__file__),
                   runtime_sha256=file_sha(ROOT / ".venv/m2/source_receipt.json"),
                   input_sha256=fingerprint, versions={m: importlib.metadata.version(m)
                   for m in ("numpy", "torch", "pandas", "scipy", "mofapy2")})
        save(path, x, pred, z, state, rec)
        del pred, z, state
        gc.collect()


if __name__ == "__main__":
    worker()
