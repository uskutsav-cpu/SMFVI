#!/usr/bin/env python3
"""Refit all 142 historical paired GF keys from the pre-M4a Git tree.

Use a fresh process so that no current model is imported. Only the old source
tree and data roots are relocated. The original training, neighbor gather,
preprocessing and score functions run independently of the new paired API.
"""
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
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = "fb74571e3d8b3d868fe1b6e49ca60f981162b3d6"
MODULES = ("__init__", "gauge_theory", "metrics", "model_smfvi_gf", "spatial_topology",
           "baselines", "m2/__init__", "m2/protocol")
RECIPES = ("real_multiomics_benchmark", "gse263333_benchmark", "gse263333_upgrade_gf")
FIELDS = ("tr_idx", "va_idx", "xy_all", "coord_all", "mf_all", "tech_all", "y_tr", "y_mu", "y_sd")
SCORES = ("rmse", "gene_r", "local_within_tile_r", "fine_gene_r", "coarse_gene_r",
          "fine_energy_ratio", "coarse_energy_ratio", "fine_h0_w1", "fine_h1_w1", "fine_ds_mae")


def stage(folder, work):
    """Read only the pinned sources. Redirect the old scripts' absolute paths."""
    paths = {"PROJ_ROOT": folder, "CODEX_WORK": work, "CODEX_GEO": work / "geo",
             "CODEX_ROT": work / "extension/results/rotations"}
    sources = [f"src/smfvi_ft/{name}.py" for name in MODULES]
    sources += [f"scripts/phase4_{name}.py" for name in RECIPES]
    for rel in sources:
        content = subprocess.check_output(
            ["git", "--no-replace-objects", "show", f"{BASE}:{rel}"], cwd=ROOT, text=True)
        if rel.startswith("scripts/"):
            changed = set()
            for var, path in paths.items():
                content, count = re.subn(rf"^{var} = Path\(.*\)$", lambda _: f"{var} = Path({str(path)!r})",
                                         content, flags=re.MULTILINE)
                if count:
                    changed.add(var)
            expected = {"PROJ_ROOT"}
            if "real_multiomics" in rel:
                expected.add("CODEX_WORK")
            elif "gse263333_benchmark" in rel:
                expected.update(("CODEX_GEO", "CODEX_ROT"))
            if changed != expected:
                raise RuntimeError(f"Unexpected root declarations in {rel}")
        target = folder / rel
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(content)


def replay(folder, work):
    stage(folder, work)
    if any(name == "smfvi_ft" or name.startswith("smfvi_ft.") for name in sys.modules):
        raise RuntimeError("Run the reference script in a fresh Python process")
    sys.path[:0] = [str(folder / "src"), str(folder / "scripts")]
    import phase4_real_multiomics_benchmark as protein
    import phase4_gse263333_benchmark as histone
    import phase4_gse263333_upgrade_gf as upgrade
    from smfvi_ft import model_smfvi_gf, spatial_topology
    from smfvi_ft.m2.protocol import MUX, PAIRED, SEEDS, digest, require, schedule
    for mod in (protein, histone, upgrade, model_smfvi_gf, spatial_topology):
        require(Path(mod.__file__).resolve().is_relative_to(folder), "Unexpected reference import")

    # Old constructors rely on the process default. Require invariant checks
    # here just as the new conversion function does explicitly.
    torch.sparse.check_sparse_tensor_invariants.enable()
    source = ROOT / "data/gse263333_compact.npz"
    require(sha256(source.read_bytes()).hexdigest() ==
            "c3235cccfd3ed4063ba356fd97a7331cdf6b3893224ea9b8c58c347a950e63c5",
            "Unexpected E13 archive")
    with np.load(source, allow_pickle=True) as raw:
        mux = dict(raw)
    rows = []
    for tissue in PAIRED:
        section = None if tissue == MUX else protein.Section(work / "input", tissue)
        for fold in range(5):
            if tissue == MUX:
                fd = histone.prepare_mux_fold(mux, fold)
                evaluate = histone.score_mux
            else:
                fd = protein.prepare_section_fold(section, fold)
                evaluate = protein.score_fold_prediction
            # Give the original trainer only its nine required arrays. Keep
            # the old singleton axes during training and normalize them only
            # for comparison with the M2 loader's 1D RNA location and scale.
            inputs = {k: fd[k] for k in FIELDS}
            signature = digest({k: v.ravel() if k in ("y_mu", "y_sd") else v for k, v in inputs.items()})
            for seed in schedule(tissue, fold):
                if tissue == MUX:
                    pred = upgrade.train_upgraded_smfvi_gf_mux(inputs, seed, epochs=110)
                else:
                    pred, _ = protein.train_smfvi_gf_paired(inputs, seed, epochs=90)
                topology = (tissue == MUX or fold == 0) and seed in SEEDS[:3]
                scores = evaluate(fd, pred, compute_ph=topology)
                require(pred.shape == fd["y_va_raw"].shape and np.isfinite(pred).all(),
                        "Invalid historical prediction")
                rows.append(dict(tissue=tissue, fold=fold, seed=seed, revision=BASE,
                                 fold_sha256=signature, prediction_sha256=digest({"pred": pred}),
                                 **{k: scores[k] for k in SCORES}))
            print(f"{tissue} fold {fold}  {len(rows)}/142 historical fits", flush=True)
    require(len(rows) == 142, "Incomplete M4a reference schedule")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/m4a")
    parser.add_argument("--paired-work", type=Path, default=os.getenv("SMFVI_PAIRED_WORK"))
    args = parser.parse_args()
    if args.paired_work is None:
        parser.error("Set SMFVI_PAIRED_WORK or pass --paired-work for the historical loader")
    with TemporaryDirectory(prefix="smfvi-reference-") as tmp:
        rows = replay(Path(tmp).resolve(), args.paired_work.resolve())
    args.output.mkdir(exist_ok=True, parents=True)
    rows.to_csv(args.output / "reference_runs.csv", index=False)


if __name__ == "__main__":
    main()
