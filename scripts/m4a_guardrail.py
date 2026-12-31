#!/usr/bin/env python3
"""Replay M1 integration and score the canonical readout under the original M2 rule."""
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
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft import SMFVI_GF
from smfvi_ft.c1 import support_preserving_readout
from smfvi_ft.m2.data import PATIENT_DIR, input_dir
from smfvi_ft.m2.evaluation import GF, JOINT_GF, guardrail
from smfvi_ft.m2.integration import COHORTS, cohort, measures, zscore
from smfvi_ft.m2.protocol import SEEDS, require, standardize

GLOBAL = "SMFVI_GF_GlobalHSIC_0.35"
LATENT = "M1_C1_latent"
DEFAULT_DIR = ROOT / "results/m4a"


def integration_inputs(name, data, info):
    """Reconstruct M1 native coordinates and support features on verified M2 rows."""
    coordinates = []
    for j, section in enumerate(info["names"]):
        pick = info["ids"][data.batch == j]
        if name == "Osteo":
            with np.load(PATIENT_DIR / (section + ".npz")) as a:
                xy = a["coords"][pick].astype(float)
            xy = (xy - xy.min(0)) / np.maximum(np.ptp(xy, axis=0), 1e-6)
        else:
            with np.load(input_dir() / section / "metadata.npz") as a:
                xy = (a["xy"][pick] - 1) / 49.
        coordinates.append(xy)
    target = standardize(data.target, data.n)[0]
    companion = data.views[0]
    # M1 used the full observed protein panel for overlap before the 24-PC encoder.
    support = companion
    if name == "HumanCITE":
        p = data.raw[0].astype(float)
        support = zscore(np.log1p(p * (1e4 / np.maximum(p.sum(1, keepdims=True), 1.)))).astype(np.float32)
    return np.vstack(coordinates).astype(np.float32), companion, target, np.hstack((support, target))


def run(name):
    data, info = cohort(name, score=True)
    with np.load(ROOT / "results/m2/integration_rows.npz") as ref:
        for key in ("names", "ids", "bio", "aux_names", "batch", "genes"):
            actual = getattr(data, key) if key in ("batch", "genes") else info[key]
            np.testing.assert_array_equal(actual, ref[name + "__" + key])
    _, file = COHORTS[name]
    frozen = pd.read_csv(ROOT / "results/m1" / file).set_index(["model", "seed"])
    coords, companion, target, support = integration_inputs(name, data, info)
    rows, controls = [], []
    if name == "HumanCITE":
        u, s, _ = np.linalg.svd(companion.astype(float) - companion.astype(float).mean(0),
                                full_matrices=False)
        protein_pc = u[:, :16] * s[:16]
    for seed in SEEDS:
        base = measures(data, info, info["reference"], seed)
        legacy = frozen.loc[("Unintegrated_PCA", seed)]
        np.testing.assert_allclose(list(base.values()), legacy[list(base)].astype(float), atol=1e-8, rtol=0)
        for guarded in (True, False):
            torch.manual_seed(seed)
            options = {} if guarded else {"c1_guardrail": False}
            model = SMFVI_GF(companion.shape[1], len(info["names"]), target.shape[1],
                             latent_dim=16, hidden_dim=96, **options)
            fit = model.fit_integration(coords, companion, target, data.batch, seed=seed,
                                        support_features=support)
            variants = [(LATENT, fit.latent), (GF, fit.embedding)] if guarded else [(GLOBAL, fit.embedding)]
            for label, embedding in variants:
                metrics = guardrail(measures(data, info, embedding, seed), base)
                # Distinguish the public alias from the M1 encoder-only score
                # even when a reader opens just the raw M4a CSV.
                historical = {LATENT: JOINT_GF, GLOBAL: GLOBAL}.get(label)
                if historical is not None:
                    archived = frozen.loc[(historical, seed)]
                    require(abs(fit.mean_overlap - archived.mean_c1_overlap_est) < 1e-6, "M1 overlap drift")
                    error = max(abs(float(v) - float(archived[k])) for k, v in metrics.items())
                    require(error < 1e-6, f"{name} {seed} {label} historical replay drift {error}")
                rows.append(dict(dataset=name, model=label, historical_model=historical,
                                 seed=seed, spots=data.n,
                                 width=embedding.shape[1], mean_c1_overlap=fit.mean_overlap,
                                 c1_guardrail=guarded, **metrics))
                print(name, seed, label, "bio", round(metrics["bio_retention"], 5),
                      "marker", round(metrics.get("organ_marker_r2_retention", np.nan), 5),
                      "pass", metrics["guardrail_pass"], flush=True)
        comparisons = []
        if name == "HumanCITE":
            # The last fit is the explicit global-HSIC ablation. Apply exactly
            # the same readout to quantify what it contributes on its own.
            require(not model.c1_guardrail, "Expected global-HSIC control")
            plus = support_preserving_readout(fit.latent, companion, fit.mean_overlap)
            comparisons.extend([("global_plus_readout", plus, fit.mean_overlap),
                                ("companion_pca", protein_pc, np.nan)])
        # Also test each cohort without optional model or fit overrides.
        torch.manual_seed(seed)
        plain = SMFVI_GF(companion.shape[1], len(info["names"]), target.shape[1])
        default = plain.fit_integration(coords, companion, target, data.batch, seed=seed)
        comparisons.append(("api_defaults", default.embedding, default.mean_overlap))
        for label, z, overlap in comparisons:
            scores = guardrail(measures(data, info, z, seed), base)
            controls.append(dict(dataset=name, control=label, seed=seed, spots=len(z),
                                 width=z.shape[1], mean_c1_overlap=overlap, **scores))
    return pd.DataFrame(rows), controls


def summarize(rows):
    keys = ["dataset", "model"]
    metrics = ["mean_c1_overlap", "bio_score", "batch_score", "bio_retention", "ari",
               "nmi", "ilisi", "organ_knn_purity", "organ_marker_r2_retention"]
    summary = rows.groupby(keys)[[k for k in metrics if k in rows]].mean()
    summary["passes"] = rows.groupby(keys).guardrail_pass.sum()
    summary["seeds"] = rows.groupby(keys).seed.nunique()
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    cohorts = [run(n) for n in ("HumanCITE", "DBiT", "Osteo")]
    rows = pd.concat([r for r, _ in cohorts], ignore_index=True)
    controls = pd.DataFrame([r for _, extra in cohorts for r in extra])
    require(len(rows) == 45 and rows.width.eq(16).all(), "unexpected integration coverage")
    require(len(controls) == 25 and controls.width.eq(16).all(), "unexpected control coverage")
    rows.to_csv(args.output / "integration_runs.csv", index=False)
    controls.to_csv(args.output / "integration_controls.csv", index=False)
    summarize(rows).to_csv(args.output / "integration_summary.csv", index=False)


if __name__ == "__main__":
    main()
