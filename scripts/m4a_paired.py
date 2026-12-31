#!/usr/bin/env python3
"""Replay the matched paired experiment with a single fixed Laplacian ablation.

The prediction boundary contains training RNA and observed companion features
only. All comparisons retain the two development sections as a separate stratum.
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
import sys

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.spatial import cKDTree
import sklearn
from sklearn.utils.extmath import randomized_svd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from m4a_reference import BASE
from smfvi_ft.m2.data import log_scaled, mux_fold, mux_input, protein_fold, section
from smfvi_ft.m2.evaluation import (
    EXTERNAL, GF, MAIN, METRICS, holm, paired_basis, paired_stat, score_paired, use_topology,
)
from smfvi_ft.m2.protocol import DEV, MUX, PAIRED, digest, require, schedule, standardize
from smfvi_ft.model_smfvi_gf import coupled_modality_diffusion
from smfvi_ft.paired import PairedFold, train_paired

KEY = ["tissue", "fold", "seed"]
M2 = ROOT / "results/m2"
LAPLACIAN = 0.02
ARMS = {GF: 0., "SMFVI_GF_Laplacian": LAPLACIAN}


def companion_features(a, tr, *, mux):
    """Reproduce Phase 4's full coordinate grid, including companion-only guards."""
    xy = a["xy"].astype(float)
    if mux:
        mods, technical = [], []
        for mark in ("H3K4me3", "H3K27me3"):
            depth = np.maximum(a[mark + "_depth"].astype(np.float32), 1.)
            z = log_scaled(a[mark + "_bins"].astype(np.float32), depth)
            z -= z[tr].mean(0, keepdims=True)
            v = randomized_svd(z[tr], n_components=24, n_iter=4, random_state=29)[2]
            pc = z @ v.T
            mods.append((pc - pc[tr].mean(0)) / np.maximum(pc[tr].std(0), 1e-4))
            d = np.log1p(depth[:, None])
            technical.append((d - d[tr].mean(0)) / np.maximum(d[tr].std(0), 1e-4))
        coord = (xy - xy[tr].min(0)) / np.maximum(np.ptp(xy[tr], axis=0), 1e-6)
        return coord.astype(np.float32), np.hstack(mods), np.hstack(technical)

    # Same QC summaries and training-only protein basis as Phase 4.
    x = a["x"].astype(float)
    iso = np.array(["isotype" in t.lower() for t in a["proteins"]])
    p = x[:, ~iso]
    lp = log_scaled(p, p.sum(1))
    pf = (lp - lp[tr].mean(0)) / np.maximum(lp[tr].std(0), 1e-4)
    v = np.linalg.svd(pf[tr], full_matrices=False)[2][:24].T
    edges = cKDTree(xy).query_pairs(1.001, p=np.inf, output_type="ndarray")
    ring = sparse.csr_matrix((np.ones(len(edges)), edges.T), shape=(len(xy), len(xy)))
    ring = ring + ring.T
    qc = np.c_[p.sum(1), x[:, iso].sum(1), a["unmapped"]]
    d = np.log1p(np.c_[qc, ring @ qc, ring @ np.ones(len(xy))]).astype(np.float32)
    sd = d[tr].std(0)
    tech = (d - d[tr].mean(0)) / np.maximum(sd, 1e-4)
    tech[:, sd < 1e-8] = 0
    return ((xy - 1) / 49.).astype(np.float32), pf @ v, tech


def training_fold(x, a):
    coords, companion, tech = companion_features(a, x.train, mux=x.name == MUX)
    y, mu, sd = standardize(x.target, x.n)
    return PairedFold(x.train, x.query, a["xy"].astype(float), coords, companion, tech, y, mu, sd)


def check_expert(train, sigma):
    """Independent, bounded reference to the historical neighbor gather and einsum."""
    xy, x = train.xy_all, train.mf_all
    require(21 <= len(xy) <= 2500, "Reference gather is limited to Phase 4 grids")
    d, ix = cKDTree(xy).query(xy, k=21, workers=1)
    require(np.array_equal(ix[:, 0], np.arange(len(xy))), "Unexpected duplicated positions")
    dx = ((x[:, None, :] - x[ix]) ** 2).sum(-1)
    scale = max(float(np.median(dx[:, 1:])), 1e-4)
    w = np.exp(-0.5 * (d / sigma) ** 2) * np.exp(-0.5 * dx / scale)
    w[:, 0] = 0.
    mass = w.sum(1, keepdims=True)
    w = np.divide(w, mass, out=np.full_like(w, 1. / 20), where=mass > 1e-8)
    w[:, 0] = 0.
    historical = np.einsum("nk,nkd->nd", w, x[ix]).astype(np.float32)
    current = coupled_modality_diffusion(xy, x, sigma=sigma)
    return float(np.max(np.abs(historical - current)))


def prepare_fold(name, fold, expected):
    """Hash all tensors again after replacing every excluded RNA measurement."""
    mux = name == MUX
    if mux:
        a = mux_input()
        x, score = mux_fold(fold, supplied=a, score=True)
        score["genes"] = x.genes
    else:
        a, rna = section(name)
        x, score = protein_fold(name, fold, supplied=(a, rna), score=True)
    require(digest(x.pack()) == expected, "M2 inputs differ from the frozen partition")
    train = training_fold(x, a)
    excluded = np.setdiff1d(np.arange(len(a["xy"])), x.train)
    if mux:
        a["rna_counts"][excluded] = 1e6
        a["rna_lib"][excluded] = 1.
        altered = mux_fold(fold, supplied=a)
    else:
        for i in excluded:
            rna.data[rna.indptr[i]:rna.indptr[i+1]] = 1_000_000
        altered = protein_fold(name, fold, supplied=(a, rna))
    signature = digest(vars(train))
    require(signature == digest(vars(training_fold(altered, a))), "Excluded RNA reached GF")
    error = check_expert(train, 2. if mux else 2.2)
    require(error < 1e-6, "Sparse companion drift")
    receipt = dict(tissue=name, fold=fold, train=x.n, query=x.q, excluded=len(excluded),
                   one_step_max_abs=error,
                   m2_sha256=expected, fold_sha256=signature, poison_invariant=True)
    return train, score, paired_basis(x), receipt


def check_marker_maps(evaluation, prediction):
    """Compare seed 17 with the archived E13 maps after prediction, never during fit."""
    archive = ROOT / "results/phase4/gse263333/gse263333_marker_maps.npz"
    ids = evaluation["ids"]
    with np.load(archive, allow_pickle=False) as saved:
        require(np.array_equal(saved["xy_ok"][ids], evaluation["xy"]), "E13 marker coordinates")
        names = [k.removesuffix("__SMFVI_GF") for k in saved.files if k.endswith("__SMFVI_GF")]
        require(set(names) == {"Ttn", "Myh3", "Map2", "Nes"}, "E13 marker set")
        columns = list(evaluation["genes"])
        diffs, correlations = [], []
        for gene in names:
            j = columns.index(gene)
            require(np.array_equal(saved[gene + "__truth"][ids], evaluation["truth"][:, j]),
                    "E13 observed marker values")
            original = saved[gene + "__SMFVI_GF"][ids].astype(float)
            current = prediction[:, j].astype(float)
            require(np.isfinite(original).all() and np.isfinite(current).all(), "E13 marker coverage")
            diffs.append(np.abs(current - original))
            correlations.append(np.corrcoef(current, original)[0, 1])
    return dict(marker_seed=17, marker_values=int(np.size(diffs)),
                marker_differences=int(np.count_nonzero(diffs)),
                marker_max_abs=float(np.max(diffs)), marker_min_r=float(min(correlations)))


def compare_external(runs, frozen):
    """Same paired keys, missingness and 20-test Holm family as M2."""
    external = frozen[frozen.family.isin(EXTERNAL)]
    default = runs[runs.model == GF].set_index(KEY)
    tests = []
    for metric in MAIN:
        for family in EXTERNAL:
            ref = external[external.family == family].set_index(KEY)
            common = pd.concat([default[metric], ref[metric]], axis=1, keys=["gf", "external"])
            common = common[~common.index.get_level_values(0).isin(DEV)]
            require(len(common) == 124, "Invalid confirmation schedule")
            defined = common.dropna()
            by_section = defined.groupby(level=0).mean()
            require(len(by_section) == 12, "Missing confirmation section")
            tests.append(dict(metric=metric, family=family, paired_runs=len(defined),
                              gf_mean=by_section.gf.mean(), external_mean=by_section.external.mean(),
                              **paired_stat(by_section.gf - by_section.external, lower=metric == "rmse")))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_flip)
    return tests


def paired_outputs(runs, checks, folder, reference):
    frozen = pd.read_csv(M2 / "paired_runs.csv", float_precision="round_trip")
    ref = frozen[frozen.model == GF].set_index(KEY).sort_index()
    base = runs[runs.model == GF].set_index(KEY).sort_index()
    other = runs[runs.model != GF].set_index(KEY).sort_index()
    old = pd.read_csv(reference, float_precision="round_trip").set_index(KEY).sort_index()
    require(old.revision.eq(BASE).all() and old.index.equals(base.index)
            and ref.index.equals(base.index) and base.index.equals(other.index)
            and len(base) == 142 and ref.index.is_unique, "Mismatched paired observations")
    signatures = pd.DataFrame(checks).set_index(KEY[:2]).fold_sha256
    require(old.fold_sha256.eq(signatures.reindex(old.index.droplevel("seed")).values).all(),
            "Historical and current training arrays differ")
    require(old.prediction_sha256.equals(base.prediction_sha256), "Historical prediction hash mismatch")
    for data in (old, base, other):
        require(data[METRICS].isna().equals(ref[METRICS].isna()), "Topology mask drift")
        require(np.isfinite(data[METRICS].fillna(0)).all().all(), "Invalid paired metric")
    # Distinguish historical CSV reproducibility from the effect of this code
    # change. Compare independently refitted predictions and all ten endpoints.
    errors = (base[METRICS] - ref[METRICS]).abs()
    rerun = (base[METRICS] - old[METRICS]).abs()
    require(rerun.max().max() < 1e-10, "Independent historical refit drift")
    differences = (base[MAIN] - ref[MAIN]).groupby(level=0).mean()
    for sections in (DEV, PAIRED[2:]):
        require(differences.loc[list(sections)].mean().abs().max() < 1e-7,
                "Historical group-level primary metric drift")
    report = pd.DataFrame(dict(archive_max_abs=errors.max(), refit_max_abs=rerun.max(),
                               archive_over_1e_7=(errors > 1e-7).sum(), defined=errors.count()))
    report.rename_axis("metric").to_csv(folder / "replay_errors.csv")
    tests = compare_external(runs, frozen)
    tests.to_csv(folder / "paired_tests.csv", index=False)
    runs.to_csv(folder / "paired_runs.csv", index=False)
    sections = runs.groupby(["set", "tissue", "model"], as_index=False)[METRICS].mean()
    sections.to_csv(folder / "paired_sections.csv", index=False)
    summary = sections.groupby(["set", "model"], as_index=False)[METRICS].mean()
    summary.to_csv(folder / "paired_summary.csv", index=False)
    contrasts = []
    for subset, names in (("development", DEV), ("untouched", PAIRED[2:])):
        for metric in MAIN + ["fine_h1_w1", "fine_energy_ratio"]:
            delta = (other[metric] - base[metric]).dropna()
            delta = delta[delta.index.get_level_values(0).isin(names)]
            unit = delta.groupby(level=0).mean()
            draws = np.random.default_rng(2026).choice(unit.to_numpy(), size=(10000, len(unit))).mean(1)
            lo, hi = np.quantile(draws, [.025, .975])
            contrasts.append(dict(set=subset, metric=metric, paired_runs=len(delta), sections=len(unit),
                                  laplacian_minus_default=unit.mean(), ci95_low=lo, ci95_high=hi,
                                  higher=int((unit > 0).sum()), lower=int((unit < 0).sum())))
    pd.DataFrame(contrasts).to_csv(folder / "laplacian_contrasts.csv", index=False)
    require(len(tests) == 20 and tests.gf_wins.eq(12).all() and tests.p_holm.eq(0.009765625).all(),
            "The M2 primary comparisons did not replicate")
    print(summary.to_string(index=False), flush=True)
    print("142/142 prediction hashes match the independent historical refit", flush=True)
    print(report.to_string(), flush=True)


def fingerprint():
    h = sha256()
    for file in ("paired.py", "model_smfvi_gf.py", "sparse_diffusion.py", "spatial_topology.py",
                 "baselines.py", "m2/data.py", "m2/protocol.py", "m2/evaluation.py"):
        h.update((ROOT / "src/smfvi_ft" / file).read_bytes())
    h.update(Path(__file__).read_bytes())
    h.update(str((np.__version__, torch.__version__, scipy.__version__, sklearn.__version__)).encode())
    return h.hexdigest()


def prediction(cache, key, fit):
    """Atomically store a private prediction. Check its key and data on reuse."""
    if cache is None:
        return fit()
    path = cache / f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            pred = saved["pred"]
            require(saved["key"].item() == key and saved["checksum"].item() == digest({"pred": pred}),
                    "Prediction cache integrity failure")
        return pred
    pred = fit()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, pred=pred, key=key, checksum=digest({"pred": pred}))
    tmp.replace(path)
    return pred


def run(cache, folder, reference):
    """Optional private, content-addressed resume files hold predictions only."""
    rows, checks = [], []
    splits = pd.read_csv(M2 / "paired_splits.csv").set_index(KEY[:2])
    source = fingerprint()
    for name in PAIRED:
        for fold in range(5):
            x, evaluation, basis, check = prepare_fold(name, fold, splits.loc[(name, fold), "input_sha256"])
            checks.append(check)
            for seed in schedule(name, fold):
                ph = use_topology(name, fold, seed)
                for model, weight in ARMS.items():
                    identity = f"{source}|{check['fold_sha256']}|{name}|{fold}|{seed}|{weight}"
                    key = sha256(identity.encode()).hexdigest()
                    pred = prediction(cache, key, lambda: train_paired(
                        x, seed=seed, mux=name == MUX, laplacian_weight=weight)[0])
                    scores = score_paired(evaluation, pred, basis, mux=name == MUX, topology=ph)
                    if name == MUX and seed == 17 and model == GF:
                        check.update(check_marker_maps(evaluation, pred))
                    rows.append(dict(tissue=name, fold=fold, seed=seed, model=model, weight=weight,
                                     set="development" if name in DEV else "untouched",
                                     prediction_sha256=digest({"pred": pred}),
                                     **{k: scores[k] for k in METRICS}))
            print(f"{len(checks)}/70  {name}  fold {fold}  {len(rows)}/284 fits", flush=True)
    require(len(checks) == 70 and sum(c["query"] for c in checks) == 25807, "OOF coverage")
    pd.DataFrame(checks).to_csv(folder / "paired_folds.csv", index=False)
    paired_outputs(pd.DataFrame(rows), checks, folder, reference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Private prediction directory outside tracked outputs")
    parser.add_argument("--output", type=Path, default=ROOT / "results/m4a")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/m4a/reference_runs.csv",
                        help="Independent pre-M4a prediction hashes and metrics")
    args = parser.parse_args()
    if not args.reference.is_file():
        parser.error("Missing reference_runs.csv. Run m4a_reference.py or supply --reference.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    run(args.cache, args.output, args.reference)


if __name__ == "__main__":
    main()
