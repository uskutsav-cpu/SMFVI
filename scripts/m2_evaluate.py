#!/usr/bin/env python3
"""Score all frozen official results against the unmodified M1 and Phase 4 rows."""
from __future__ import annotations
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from m2_bootstrap import SOURCES
from smfvi_ft.m2.audit import Ledger, installations
from smfvi_ft.m2.cache import file_sha
from smfvi_ft.m2.data import PATIENT_DIR, input_dir, prepare
from smfvi_ft.m2.evaluation import (FAMILIES, GF, JOINT_GF, M1, METRICS, MUX, ORIGINAL, PHASE4, check_reconstruction, guardrail,
                                     joint_summary, marker_stats, paired_basis, paired_references,
                                     paired_summaries, panel_calibration, patient_references, patient_summaries,
                                     score_paired, score_patient, use_topology)
from smfvi_ft.m2.integration import COHORTS, measures
from smfvi_ft.m2.interpolation import section_support
from smfvi_ft.m2.protocol import (DEV, INTEGRATION, PAIRED, PROTOCOLS, RESULTS, ROOT, SEEDS, digest,
                                   models_for, require, schedule)


def output(df, folder, name):
    df.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def marker_reference(name):
    mux = name == MUX
    path = PHASE4 / ("gse263333/gse263333_marker_maps.npz" if mux else
                     "real_multiomics/biological_marker_maps.npz")
    prefix = "" if mux else f"{name}__"
    with np.load(path, allow_pickle=False) as z:
        xy = z["xy_ok" if mux else f"{prefix}xy"]
        genes = [k[len(prefix):-len("__truth")] for k in z.files
                 if k.startswith(prefix) and k.endswith("__truth")]
        arrays = {g: {m: z[f"{prefix}{g}__{m}"] for m in ("truth", GF, ORIGINAL)} for g in genes}
        for g in genes:
            for m in models_for(name):
                arrays[g][m] = np.full(len(xy), np.nan, dtype=np.float32)
    return xy, arrays


def collect_paired(ledger, folder):
    refs = paired_references()
    study = refs.set_index("tissue").study.to_dict()
    old = pd.read_csv(RESULTS / "paired_splits.csv").set_index(["tissue", "fold"])
    rows, markers, saved = [], [], {}
    for name in PAIRED:
        xy, arrays = marker_reference(name) if name in DEV + (MUX,) else (None, {})
        seen = []
        for fold in range(5):
            x, e = prepare(name, fold, score=True)
            h = digest(x.pack())
            require(h == old.loc[(name, fold), "input_sha256"], "unverified partition")
            basis = paired_basis(x)
            ids = e["ids"]
            seen.extend(ids)
            gi = {gene: i for i, gene in enumerate(x.genes)}
            for gene in arrays:
                require(gene in gi, "marker is absent from this training panel")
                require(np.array_equal(xy[ids], e["xy"]) and np.array_equal(
                    arrays[gene]["truth"][ids], e["truth"][:, gi[gene]]), "archived marker misalignment")
            for model in models_for(name):
                for seed in SEEDS:
                    a = ledger.inspect(x, model, seed, h)
                    pred = a["prediction"]
                    if model in ("totalVI", "MultiVI"):
                        require((pred >= 0).all() and (np.expm1(pred.astype(float)).sum(1) <= 10000.05).all(),
                                f"invalid count-model expression scale: {model}")
                    scores = score_paired(e, pred, basis, mux=name == MUX,
                                          topology=use_topology(name, fold, seed))
                    rows.append(dict(study=study[name], tissue=name, fold=fold, model=model, seed=seed,
                                     source="M2 official", **scores))
                    if seed == 17:
                        for gene in arrays:
                            arrays[gene][model][ids] = pred[:, gi[gene]]
        require(sorted(seen) == list(range(e["total"])), "incomplete spatial rotation")
        if arrays:
            saved[name + "__xy"] = xy
        for gene, values in arrays.items():
            for m, array in values.items():
                saved[f"{name}__{gene}__{m}"] = array
            truth = values.pop("truth")
            markers.extend(marker_stats(name, gene, xy, truth, values))
        print("verified", name, len(seen), flush=True)
    require(len(rows) == 1750, "missing paired scores")
    balanced = pd.DataFrame(rows)
    balanced["matched_reference"] = [r.seed in schedule(r.tissue, r.fold) for r in balanced.itertuples()]
    balanced["family"] = balanced.model.replace(FAMILIES)
    keys = ["study", "tissue", "model", "family"]
    require(balanced.groupby(keys).size().eq(25).all() and
            balanced.groupby(keys + ["seed"]).fold.nunique().eq(5).all(), "incomplete OOF rotation")
    check_reconstruction(balanced)
    output(balanced, folder, "official_runs")
    output(panel_calibration(balanced), folder, "paired_calibration")
    by_seed = balanced.groupby(keys + ["seed"], as_index=False)[METRICS[:-3]].mean()
    by_seed = by_seed.merge(balanced.groupby(keys + ["seed"], as_index=False).agg(
        n_folds=("fold", "size"), n_folds_r=("gene_r", "count")), on=keys + ["seed"], validate="one_to_one")
    require(by_seed.n_folds_r.gt(0).all(), "rotation without defined correlations")
    output(by_seed, folder, "official_oof_by_seed")
    output(by_seed.groupby(keys, as_index=False)[METRICS[:-3]].mean(), folder, "official_sections")
    matched = balanced[balanced.matched_reference].drop(columns=["matched_reference", "family"])
    require(len(matched) == 710, "GF key match")
    raw = pd.concat([refs, matched], ignore_index=True)
    for name, data in zip(("paired_runs", "paired_sections", "paired_summary", "paired_tests",
                           "paired_contrast_sections"),
                          paired_summaries(raw), strict=True):
        output(data, folder, name)
    marker_df = pd.DataFrame(markers)
    check = marker_df[(marker_df.gene == "Myh3") & (marker_df.model == GF)]
    require(len(marker_df) == 70 and abs(check.r.item() - .598791074116585) < 1e-9,
            "marker alignment")
    output(marker_df, folder, "markers")
    np.savez_compressed(folder / "marker_maps.npz", **saved)


def overlap_policy():
    """Report both endpoints of M1's moderate range. Never optimize on new scores."""
    rows = []
    for group, (_, file) in COHORTS.items():
        data = pd.read_csv(M1 / file)
        overlap = data.mean_c1_overlap_est.unique()
        require(len(overlap) == 1, "inconsistent M1 support overlap")
        c1 = float(overlap[0])
        if c1 < .25:
            chosen = ["SMFVI_GF_GlobalHSIC_0"]
        elif c1 < .50:
            chosen = [JOINT_GF]
        else:
            chosen = ["SMFVI_GF_GlobalHSIC_0.015", "SMFVI_GF_GlobalHSIC_0.04"]
        for model in chosen:
            v = data[data.model == model]
            require(len(v) == len(SEEDS) and set(v.seed) == set(SEEDS), "missing M1 operating point")
            setting = "C1" if model == JOINT_GF else "λ = " + model.split("_")[-1]
            rows.append(dict(dataset=group, overlap=c1, model=model, setting=setting,
                             bio_score=v.bio_score.mean(), batch_score=v.batch_score.mean(),
                             bio_retention=v.bio_retention.mean(),
                             organ_marker_r2_retention=(v.organ_marker_r2_retention.mean()
                                                        if group == "HumanCITE" else np.nan),
                             guardrail_passes=int(v.guardrail_pass.sum()), seeds=len(v)))
    return pd.DataFrame(rows)


def collect_joint(ledger, folder):
    rows, controls, inputs = [], [], {}
    for name in INTEGRATION:
        x, info = prepare(name, score=True)
        h = digest(x.pack())
        label, file = COHORTS[name]
        cached = pd.read_csv(M1 / file)
        cached = cached[cached.model.isin(["Unintegrated_PCA", ORIGINAL, JOINT_GF])].copy()
        require(cached.cohort.eq(label).all() and len(cached) == 15, "wrong joint cohort")
        controls.append(cached.assign(dataset=name, source="M1 cache"))
        for key in ("names", "ids", "bio", "aux_names"):
            inputs[f"{name}__{key}"] = np.asarray(info[key])
        inputs[f"{name}__batch"] = x.batch
        inputs[f"{name}__genes"] = x.genes
        for seed in SEEDS:
            baseline = cached[(cached.model == "Unintegrated_PCA") & (cached.seed == seed)].iloc[0]
            fresh = measures(x, info, info["reference"], seed)
            for key, value in fresh.items():
                require(np.isclose(baseline[key], value, atol=1e-8, rtol=0),
                        f"M1 integration reference drift {name} {seed} {key}")
            for model in models_for(name):
                a = ledger.inspect(x, model, seed, h)
                metrics = guardrail(measures(x, info, a["latent"], seed), fresh)
                rows.append(dict(dataset=name, cohort=label, c1_regime=baseline.c1_regime,
                                 model=model, seed=seed, source="M2 official", **metrics))
        print("verified", name, x.n, flush=True)
    df = pd.concat([*controls, pd.DataFrame(rows)], ignore_index=True)
    df = df.drop(columns=["lambda_hsic", "mean_c1_overlap_est"])
    output(df, folder, "integration_runs")
    output(joint_summary(df), folder, "integration_summary")
    output(overlap_policy(), folder, "integration_m1_policy")
    np.savez_compressed(folder / "integration_rows.npz", **inputs)


def collect_patients(ledger, folder):
    prior = patient_references()
    verified = pd.read_csv(RESULTS / "patient_splits.csv")
    rows, gp_keys = [], []
    for protocol in PROTOCOLS:
        name = "contiguous" if protocol == "contiguous" else "tile_holdout"
        x, sections = prepare(protocol, score=True)
        h = digest(x.pack())
        require(set(verified[verified.protocol == name].input_sha256) == {h},
                "patient input drift")
        for seed in schedule(protocol, 0):
            fitted = ledger.inspect(x, "scVI", seed, h)
            for i, s in enumerate(sections):
                q = np.flatnonzero(x.batch[x.n:] == i)
                support = section_support(x, i, s["observed"])
                gp = ledger.inspect(support, "MEFISTO", seed, digest(support.pack()), gsm=s["gsm"])
                require(np.array_equal(gp["query_id"], fitted["query_id"][q]),
                        "GP and scVI are not aligned")
                gp_keys.append((protocol, s["gsm"], seed))
                for method, pred in (("scVI_IDW8", fitted["prediction"][q][:, s["observed"]]),
                                     ("MEFISTO_GP", gp["prediction"])):
                    scores = score_patient(s, pred)
                    rows.append(dict(protocol=name, sample_accession=s["gsm"], donor_group=s["donor"],
                                     model=method, seed=seed, source="M2 official", **scores))
            del fitted
        print("verified", name, x.q, flush=True)
        del x, sections
    df = pd.concat([prior, pd.DataFrame(rows)], ignore_index=True)
    output(df, folder, "patient_runs")
    for name, frame in zip(("patient_sections", "patient_donors", "patient_summary",
                            "patient_tests", "patient_paired_donors"),
                           patient_summaries(df), strict=True):
        output(frame, folder, name)
    return gp_keys


def references():
    paths = [PHASE4 / rel for rel in (
        "real_multiomics/real_13sections_all_runs.csv", "real_multiomics/biological_marker_maps.npz",
        "gse263333/gse263333_all_runs.csv", "gse263333/gse263333_marker_maps.npz",
        "patient_scaling/gse293065_matched_epoch_scaling.csv",
        "patient_scaling/gse293065_scaling_section_results.csv",
        "patient_scaling/gsm8875083_example_maps.npz")]
    paths += [PATIENT_DIR / "manifest.json"]
    paths += [M1 / f for _, f in COHORTS.values()] + [M1 / "untouched_12tissue_summary.csv",
                                                     M1 / "baseline_provenance_audit.json"]
    return {p.relative_to(ROOT).as_posix(): file_sha(p) for p in paths}


def verify_measurements():
    checks = json.loads((RESULTS / "measurement_hashes.json").read_text())
    paired = Path("data/m2_input")
    expected = {str(paired / name / part) for name in PAIRED if name != MUX
                for part in ("metadata.npz", "rna.npz")}
    expected.add("data/gse263333_compact.npz")
    expected.update(p.relative_to(ROOT).as_posix() for p in PATIENT_DIR.glob("GSM*.npz"))
    require(expected == set(checks) and len(checks) == 52, "incomplete source data")
    for name, expected_hash in checks.items():
        path = Path(name)
        resolved = input_dir() / path.relative_to(paired) if path.is_relative_to(paired) else ROOT / path
        require(file_sha(resolved) == expected_hash, f"altered measurement file {path}")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    verify_measurements()
    with TemporaryDirectory(dir=RESULTS) as tmp:
        folder = Path(tmp)
        ledger = Ledger()
        hashes = references()
        save_json(folder / "reference_hashes.json", hashes)
        save_json(folder / "smoke_receipts.json", ledger.smoke)
        save_json(folder / "installations.json", installations(SOURCES))
        collect_paired(ledger, folder)
        collect_joint(ledger, folder)
        keys = collect_patients(ledger, folder)
        ledger.check(keys)
        require(hashes == references(), "reference files changed while scoring")
        verify_measurements()
        output(pd.DataFrame(ledger.rows), folder, "artifact_index")
        for path in sorted(folder.iterdir()):
            path.replace(RESULTS / path.name)
        print(f"Verified {len(ledger.rows)} fits and {len(ledger.smoke)} smoke tests")


if __name__ == "__main__":
    main()
