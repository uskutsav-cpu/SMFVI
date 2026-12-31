#!/usr/bin/env python3
"""Build the results narrative, anchored manuscript section and figure captions from scored rows."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
from pathlib import Path
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smfvi_ft.m2.cache import file_sha
from smfvi_ft.m2.evaluation import EXTERNAL, GF, JOINT_GF, MAIN, ORIGINAL, PATIENT_GF, RIDGE
from smfvi_ft.m2.protocol import DEV, MUX, RESULTS, ROOT, models_for, require

LABELS = {
    GF: "SMFVI-GF", JOINT_GF: "SMFVI-GF (C1)", PATIENT_GF: "SMFVI-GF (48 slides)",
    ORIGINAL: "Original SMFVI (local)", RIDGE: "Spatial ridge", "SpatialGlue_3M": "SpatialGlue 3M",
    "scVI_IDW8": "scVI + IDW8", "MEFISTO_GP": "MEFISTO GP", "Unintegrated_PCA": "PCA",
    "Support_Spatial_IDW8": "Support IDW8", "Support_Gene_Mean": "Support mean",
    "Support_Spatial_Ridge": "Support ridge", "contiguous": "Contiguous", "tile_holdout": "Tile",
    "DBiT": "DBiT", "Osteo": "Serial osteosarcoma", "HumanCITE": "Human organs",
    "rmse": "RMSE ↓", "gene_r": "Spatial r ↑", "local_within_tile_r": "Within-tile r ↑",
    "fine_gene_r": "Fine r ↑", "gene_pearson_macro": "Spatial r ↑",
}
ORDER = [GF, *EXTERNAL, ORIGINAL, RIDGE]
PATIENT_ORDER = [PATIENT_GF, "scVI_IDW8", "MEFISTO_GP", "Support_Spatial_IDW8",
                 "Support_Spatial_Ridge", "Support_Gene_Mean"]


def label(key):
    return LABELS.get(key, key)


def read(stem):
    return pd.read_csv(RESULTS / f"{stem}.csv")


def val(x, digits=4):
    return "—" if pd.isna(x) else f"{x:.{digits}f}"


def change(row):
    return f"{row.gf_minus_method:+.4f} [{row.ci95_low:+.4f}, {row.ci95_high:+.4f}]"


def table(headers, rows, left=1):
    def line(cells):
        cells = list(cells)
        require(len(cells) == len(headers), "missing report field")
        return "| " + " | ".join(map(str, cells)) + " |"
    align = ["---"] * left + ["---:"] * (len(headers) - left)
    return "\n".join([line(headers), line(align), *(line(row) for row in rows)])


def paired_table(frame, order=ORDER):
    return table(["Method", *map(label, MAIN)],
                 [[label(m), *[val(frame.at[m, k]) for k in MAIN]] for m in order])


def guard_table(joint):
    data = []
    for group in ("DBiT", "Osteo", "HumanCITE"):
        s = joint[joint.dataset == group].set_index("model")
        for m in (JOINT_GF, *models_for(group), "Unintegrated_PCA", ORIGINAL):
            r = s.loc[m]
            marker = val(r.organ_marker_r2_retention, 3) if group == "HumanCITE" else "—"
            data.append([label(group), label(m), val(r.bio_score, 3), val(r.batch_score, 3),
                         val(r.bio_retention, 3), marker, f"{int(r.guardrail_passes)}/5"])
    return table(["Cohort", "Method", "Biology", "Batch", "Bio / PCA", "Marker R² / PCA", "Passes"],
                 data, left=2)


def patient_table(summary):
    by_method = [summary[summary.protocol == k].set_index("model") for k in ("contiguous", "tile_holdout")]
    rows = []
    for method in PATIENT_ORDER:
        row = [label(method)]
        for part in by_method:
            r = part.loc[method]
            row += [val(r.rmse), val(r.gene_pearson_macro), int(r.n_donors_r)]
        rows.append(row)
    return table(["Method", "Contiguous RMSE", "Spatial r", "n for r", "Tile RMSE", "Spatial r", "n for r"], rows)


def patient_tests(tests):
    rows = [[label(r.protocol), label(r.model), label(r.metric), r.paired_runs, change(r),
             f"{r.gf_wins}/{r.n}", f"{r.p_holm:.3g}"] for r in tests.itertuples()]
    return table(["Holdout", "External fit", "Metric", "Matched runs", "GF minus fit [95% CI]", "GF wins", "Holm p"],
                 rows, left=3)


def paired_subset(summary, group="untouched_12_all", weights="matched"):
    return summary.loc[(summary.cohort == group) & (summary.weighting == weights)].set_index("family")


def contrasts(frame, tests):
    rows, best = [], {}
    for metric in MAIN:
        s = frame.loc[list(EXTERNAL), metric]
        m = s.idxmin() if metric == "rmse" else s.idxmax()
        best[metric] = m
        row = tests.loc[(metric, m)]
        rows.append([label(metric), label(m), val(row.gf_mean), val(row.external_mean),
                     change(row), f"{int(row.gf_wins)}/{int(row.n)}", f"{row.p_holm:.3g}"])
    return best, table(["Metric", "Best external mean", "GF", "External", "GF minus external [95% CI]",
                        "GF wins", "Holm p"], rows, left=2)


def marker_table():
    markers = read("markers")
    v = markers[(markers.gene == "Myh3") & (markers.tissue == MUX)].set_index("model")
    sec = read("paired_sections")
    s = sec[sec.tissue == MUX].set_index("model")
    methods = [GF, *models_for(MUX), ORIGINAL]
    rows = [[label(m), val(v.at[m, "r"], 3), val(v.at[m, "rmse"], 3), val(s.at[m, "fine_energy_ratio"], 3),
             val(s.at[m, "fine_h1_w1"], 2)] for m in methods]
    return table(["Method", "Myh3 r ↑", "Myh3 RMSE ↓", "Fine energy ratio", "Coupled H₁ W₁ ↓"], rows)


def figure_text():
    return [
        ("M2A", "reconstruction", "RNA reconstruction in the 12 untouched sections",
         "Rows show matched section averages. Positive differences favor GF. The RMSE axis uses an inverse hyperbolic sine scale to show small and large differences together. Filled dots pass Holm correction across 20 tests."),
        ("M2B", "marker_maps", "Out-of-fold RNA in the E13 embryo",
         "Each gene shares a color scale across measurements and five external fits plus GF. Correlations use all 2,133 seed-17 query spots, before any display clipping."),
        ("M2C", "integration", "Biological retention and batch mixing",
         "Each point summarizes five independent fits. Biology and batch scores are shown separately. The cross-organ guard also requires marker retention."),
        ("M2D", "patients", "Within-patient spatial holdouts",
         "Rows summarize 18 donors. Points show each donor’s error difference. The reference uses 48 additional slides, scVI pools section support, and MEFISTO fits each section separately."),
    ]


def captions(base):
    return "\n\n".join(f"**[Figure {code}]({base}/m2_{stem}.svg) · {title}.** {body}"
                       for code, stem, title, body in figure_text())


def insert(text, key, content, anchor=None):
    start, end = f"<!-- M2 {key} -->", f"<!-- /M2 {key} -->"
    block = f"{start}\n{content.strip()}\n{end}"
    if start in text:
        require(text.count(start) == text.count(end) == 1, f"duplicate M2 block {key}")
        return text.split(start)[0] + block + text.split(end)[1]
    if anchor is None:
        return text.rstrip() + "\n\n" + block + "\n"
    require(text.count(anchor) == 1, f"missing manuscript anchor {anchor}")
    return text.replace(anchor, block + "\n\n" + anchor)


def material():
    registry = json.loads((ROOT / "baselines_registry.json").read_text())
    require(file_sha(RESULTS / "artifact_index.csv") == registry["artifact_index_sha256"], "stale registry")
    ledger, replay = read("artifact_index"), read("checkpoint_replay")
    net = ledger[ledger.model != "MEFISTO"]
    joined = net.merge(replay, on=["dataset", "fold", "model", "seed", "payload_sha256"],
                       how="inner", validate="one_to_one")
    require(len(joined) == len(net) == len(replay) == 1470, "incomplete replay")
    require(joined.latent_max_error.lt(2e-5).all() and (joined.latent_columns == joined.dim).all(),
            "failed replay")
    summary = read("paired_summary")
    tests = read("paired_tests").set_index(["metric", "family"])
    pr = paired_subset(summary)
    full = paired_subset(summary, "full_14_all")
    dev = paired_subset(summary, "touched_2_dev")
    single = paired_subset(summary, weights="seed17")
    off = read("official_sections")
    rotation = off[~off.tissue.isin(DEV)].groupby("family")[MAIN].mean()
    joint = read("integration_summary")
    bias = read("paired_calibration")
    calibration = table(["Assay", "Method", "Mean measured", "Mean predicted", "Gene bias MSE",
                         "Centered MSE", "Bias share"],
                        [[r.assay, label(r.model), val(r.observed_mean, 3), val(r.predicted_mean, 3),
                          val(r.gene_bias_mse, 3), val(r.centered_mse, 3), f"{r.bias_share:.1%}"]
                         for r in bias.itertuples()], left=2)
    patient = read("patient_summary")
    ptests = read("patient_tests")
    refs = patient[patient.model == PATIENT_GF].set_index("protocol")
    best, contrast = contrasts(pr, tests)
    rm, cor = best["rmse"], best["gene_r"]
    text = (f"In the 12 sections excluded from model development, SMFVI-GF had a mean RMSE of "
            f"**{pr.at[GF, 'rmse']:.4f}** and a mean gene-wise spatial correlation of "
            f"**{pr.at[GF, 'gene_r']:.4f}**. ")
    if rm == cor:
        text += (f"{label(rm)} had the lowest external RMSE (**{pr.at[rm, 'rmse']:.4f}**) and the highest "
                 f"external spatial correlation (**{pr.at[cor, 'gene_r']:.4f}**).")
    else:
        text += (f"{label(rm)} had the lowest external RMSE (**{pr.at[rm, 'rmse']:.4f}**). "
                 f"{label(cor)} had the highest external spatial correlation (**{pr.at[cor, 'gene_r']:.4f}**).")
    policy = read("integration_m1_policy")
    rule_table = table(["Cohort", "Overlap", "M1 setting", "Biology", "Batch", "Bio / PCA", "Marker R² / PCA", "Passes"],
                       [[label(r.dataset), val(r.overlap, 3), r.setting, val(r.bio_score, 3),
                         val(r.batch_score, 3), val(r.bio_retention, 3), val(r.organ_marker_r2_retention, 3),
                         f"{r.guardrail_passes}/{r.seeds}"] for r in policy.itertuples()], left=3)
    pass_summary = []
    for cohort in ("DBiT", "Osteo", "HumanCITE"):
        keep = joint[(joint.dataset == cohort) & (joint.guardrail_passes == 5)]
        winners = [label(k) for k in keep.model if k in models_for(cohort)]
        pass_summary.append(f"**{label(cohort)}** " + (", ".join(winners) if winners else "none"))
    baseline = joint[joint.model == JOINT_GF].set_index("dataset")
    passes = baseline.guardrail_passes.astype(int)
    retention = baseline.loc["HumanCITE"]
    guard = (f"The C1 version of SMFVI-GF passed on {passes.DBiT}/5 DBiT seeds, "
             f"{passes.Osteo}/5 serial osteosarcoma seeds and {passes.HumanCITE}/5 cross-organ seeds. "
             f"Across organs it retained {retention.bio_retention:.1%} of PCA biology but only "
             f"{retention.organ_marker_r2_retention:.1%} of marker R².\n\n"
             "External methods passing on all five seeds by cohort\n\n" +
             "\n".join("- " + item for item in pass_summary))
    anchor = policy[policy.dataset == "HumanCITE"].iloc[0]
    serial = policy[policy.dataset == "Osteo"]
    sensitivity = (f"M1 also varied the regularization setting with estimated support overlap. "
                   f"Both moderate settings on serial osteosarcoma passed all five seeds, with biology "
                   f"retention between {serial.bio_retention.min():.1%} and {serial.bio_retention.max():.1%}. "
                   f"The zero-penalty cross-organ setting retained {anchor.organ_marker_r2_retention:.1%} of marker R², "
                   f"but retained {anchor.bio_retention:.1%} of biology and passed on {anchor.guardrail_passes}/5 seeds. "
                   "These are historical sensitivity results. The main comparison uses the same C1 variant throughout.")
    pg = []
    for protocol in ("contiguous", "tile_holdout"):
        s = patient[(patient.protocol == protocol) & patient.model.isin(["scVI_IDW8", "MEFISTO_GP"])]
        top = s.loc[s.rmse.idxmin()]
        test = ptests[(ptests.protocol == protocol) & (ptests.model == top.model) &
                      (ptests.metric == "rmse")].iloc[0]
        pg.append(f"{label(protocol)} RMSE was {refs.at[protocol, 'rmse']:.4f} for GF "
                  f"and {top.rmse:.4f} for {label(top.model)}, the best external method on RMSE "
                  f"(GF lower in {int(test.gf_wins)}/{int(test.n)} donors, Holm-adjusted p = {test.p_holm:.3g}).")
    patients = " ".join(pg)
    contiguous_r, tile_r = (refs.at[k, "gene_pearson_macro"] for k in ("contiguous", "tile_holdout"))
    history = (f"The frozen GF spatial correlations were {contiguous_r:.5f} and {tile_r:.5f}. "
               f"Relative to the original manuscript’s common reference r = 0.00436, these are "
               f"{contiguous_r/.00436:.1f}× and {tile_r/.00436:.1f}×. That historical denominator is "
               "shared across protocols. The paired tests below use the protocol-specific external results.")
    gp = patient[patient.model == "MEFISTO_GP"].set_index("protocol")
    missing = gp.n_runs - gp.n_runs_r
    constant = (f"MEFISTO produced spatially constant predictions in {missing.contiguous} of 125 contiguous "
                f"and {missing.tile_holdout} of 125 tile runs. RMSE includes all of them. Their within-gene "
                "correlations are undefined. The descriptive means use all defined values. Each correlation "
                "contrast restricts both methods to the same section and seed pairs before averaging by donor.")
    runs = read("official_runs")
    invariant = runs[runs.n_varying_genes == 0]
    n_const = len(invariant)
    overlap = tests.loc[("gene_r", "MEFISTO")]
    const_rna = (f"MEFISTO produced a spatially constant profile in {n_const} of 350 paired fits at the saved "
                 f"precision, all on human spleen. One of these has a matching GF score. All fits count toward RMSE. "
                 f"Descriptive correlation means use available values. Paired correlation tests against MEFISTO "
                 f"use the same {int(overlap.paired_runs)} runs on both sides, compared with "
                 f"{int(overlap.paired_runs + overlap.omitted_runs)} for RMSE. "
                 "We retained the correlations for one more human spleen fit at seed 17, even though "
                 "its predicted expression varied by less than one millionth of a log unit across spots.")
    selected = tests.loc[("rmse", rm)]
    sign = "lower" if selected.gf_minus_method < 0 else "higher"
    comparison = (f"GF’s mean RMSE was {abs(selected.gf_minus_method):.4f} {sign} than {label(rm)}’s "
                  f"(95% interval for GF minus {label(rm)} [{selected.ci95_low:+.4f}, "
                  f"{selected.ci95_high:+.4f}], Holm-adjusted p = {selected.p_holm:.3g}).")
    if len(tests) == 20 and tests.n.eq(12).all() and tests.gf_wins.eq(12).all():
        comparison += (" In each of the 12 sections, GF had lower RMSE and higher spatial, within-tile "
                       "and fine-scale correlations than each of the five external methods under these protocols.")
    marker = read("markers")
    myh3 = marker[(marker.gene == "Myh3") & (marker.tissue == MUX)].set_index("model")
    sec = read("paired_sections")
    e13 = sec[sec.tissue == MUX].set_index("model")
    distance = sec[sec["set"] == "untouched"].pivot(index="tissue", columns="family", values="fine_h1_w1")
    runs_h1 = read("paired_runs")
    counts_h1 = runs_h1.loc[runs_h1["set"] == "untouched"].groupby("family").fine_h1_w1.count()
    require(len(distance) == 12 and counts_h1.eq(48).all(), "unexpected matched H1 subset")
    h1 = (f"SpaMosaic had a lower coupled H₁ Wasserstein distance than GF in "
          f"{int((distance.SpaMosaic < distance[GF]).sum())} of the 12 untouched sections "
          f"(mean {distance.SpaMosaic.mean():.2f} versus {distance[GF].mean():.2f}). "
          f"The two methods retained {pr.at['SpaMosaic', 'fine_energy_ratio']:.1%} and "
          f"{pr.at[GF, 'fine_energy_ratio']:.1%} of the measured fine-scale energy, respectively.")
    structure = (f"GF had a higher Myh3 correlation than SpaMosaic ({myh3.at[GF, 'r']:.3f} versus "
                 f"{myh3.at['SpaMosaic', 'r']:.3f}). Across the gene panels, SpaMosaic recovered more of "
                 f"the measured fine-scale energy ({e13.at['SpaMosaic', 'fine_energy_ratio']:.1%} versus "
                 f"{e13.at[GF, 'fine_energy_ratio']:.1%}) and had a lower coupled H₁ distance "
                 f"({e13.at['SpaMosaic', 'fine_h1_w1']:.2f} versus {e13.at[GF, 'fine_h1_w1']:.2f}).")
    shares = bias.set_index("model").bias_share
    bias_note = (f"Differences in gene means accounted for {shares.MultiVI:.1%} of MultiVI’s mean squared "
                 f"error on the histone section and {shares.totalVI:.1%} of totalVI’s on protein sections.")
    grid = table(["Comparison", *map(label, MAIN)],
                 [[name, *[val(frame.at[GF, k]) for k in MAIN]] for name, frame in
                  (("12 untouched sections", pr), ("2 development sections", dev),
                   ("14 sections, descriptive", full), ("12 untouched, seed 17", single))])
    splits = read("paired_splits")
    nquery = splits.validation.sum()
    overview = f"""# SMFVI-GF and five official multi-omics method families

[Interactive explorer](Explorer.html) · [Protocol](../../M2_PROTOCOL.md) · [Registry](../../baselines_registry.json) · [Verified artifacts](artifact_index.csv)

{text} {comparison}

The comparison uses the archived GF run scores and the same spatial partitions. Each section has equal weight. We report reconstruction, integration and interpolation separately because they give the models different information.

## 1. Predicting RNA from measured companion assays

{paired_table(pr)}

The five external rows use official implementations. SpatialGlue and MISO require a training-only ridge readout. SpaMosaic uses native missing-view transfer and MEFISTO uses masked conditional imputation. For the embryo, SpatialGlue uses three views and MultiVI uses the two histone assays as binary regions. For protein sections, the totalVI row tests the reverse of its documented missing-protein setting. Original SMFVI and spatial ridge are historical controls.

{const_rna} See the [pairwise section estimates](paired_contrast_sections.csv).

### Differences from the strongest external mean on each endpoint

{contrast}

Positive differences favor GF for correlation, and negative differences favor GF for error. Intervals resample sections 10,000 times. The best external mean is selected after scoring. The [full analysis](paired_tests.csv) uses exact two-sided sign flips and adjusts all 20 comparisons together. The intervals are pointwise. Shared study origins and the small number of sections limit population inference.

### What changes with section and seed selection?

{grid}

The matched analysis reproduces M1 weighting. Each protein section contributes five seeds on fold 0 and seed 17 on the other folds. The embryo contributes all 25 keys. A [second analysis](paired_summary.csv) uses seed 17 with equal fold weights. Human tonsil and mouse spleen are the two development sections.

**All five rotations on the 12 untouched sections**

{paired_table(rotation, EXTERNAL)}

The [complete external runs](official_runs.csv) cover five seeds and five folds on all 14 sections. Each seed traverses {nquery:,} distinct paired spots per method family. Of 1,750 external fits, 710 have matching GF results. The additional fits describe seed sensitivity. They do not create new GF observations. See [matched runs](paired_runs.csv), [section means](paired_sections.csv) and [external scores by seed](official_oof_by_seed.csv).

### How much error comes from expression scale?

{bias_note}

{calibration}

For each gene we split the residual into its mean across held-out spots and the remaining spatial deviations. The two mean squared terms sum to that fit’s squared RMSE. The [calibration table](paired_calibration.csv) averages these terms over all 25 external runs within each section, then gives each section equal weight. The protein rows cover 13 sections and the histone rows cover one embryo. Bias share is the fraction of this average squared error attributable to differences in gene means. We applied no correction to the predictions. These figures describe the tested protocols, including the reverse-direction totalVI query and the histone adaptation of MultiVI.

## 2. Spatial structure

{h1} The distance compares the loop structure of predicted and measured data. It uses the 48 matched runs per method scheduled for this endpoint, three in each of 11 protein sections and 15 in the embryo. Energy uses all 124 matched runs. These [section results](paired_sections.csv) are descriptive and fall outside the 20 primary tests. Greater energy by itself does not establish that variation is in the correct locations.

### E13 embryo

{structure}

{marker_table()}

The Myh3 columns combine all held-out spots at seed 17. The final two columns use the full training-selected gene panels. Fine energy compares predicted with measured energy, with 1 indicating equal amplitude. The distance uses the fixed Phase 4 endpoint on 15 matched keys. These are descriptive results from one embryo. See [ten marker maps](marker_maps.npz) and [marker-level scores](markers.csv).

## 3. Biological retention in fully observed samples

{guard}

{guard_table(joint)}

Each pass requires at least 90% of PCA biology and, across human organs, at least 85% of PCA marker R². Higher batch mixing can coexist with failure of that test. Biology is a surrogate-label score. The serial osteosarcoma experiment splits one RNA assay into two panels for two-view methods. These fits use separate fully observed inputs. [All seed-level scores](integration_runs.csv) retain the individual scIB-style components.

### What changes under the M1 overlap rule?

{sensitivity}

{rule_table}

The [archived operating points](integration_m1_policy.csv) follow the cutoffs in the M1 manuscript. Both endpoints of the moderate penalty range are shown to avoid choosing a setting by its M2 performance.

## 4. Spatial interpolation in 25 osteosarcoma sections

{patients}

{patient_table(patient)}

{history}

{constant}

{patient_tests(ptests)}

The study averages five seeds within each section, then sections within each of 18 donors. The two protocols test missing locations in known tissues. The GF reference had additional training slides. scVI uses section-specific inverse-square interpolation from eight neighbors after fitting pooled support. MEFISTO uses native GP factor interpolation in each section. Support IDW8 reports what the same neighbor rule achieves directly on the observed support values. [Patient contrasts](patient_tests.csv) have their own Holm correction. See the [paired donor values](patient_paired_donors.csv), [unrestricted donor means](patient_donors.csv) and [section scores](patient_sections.csv).

## 5. Reproducibility

- [70 paired partitions](paired_splits.csv) and [50 patient partitions](patient_splits.csv) passed independent checks. Replacing excluded RNA and associated library totals left the model input hashes unchanged. The largest paired target discrepancy against the archive was {splits.max_target_error.max():.2g}.
- [Nine smoke tests](smoke_receipts.json) cover eight official model classes and the separate GP prediction path. A [fresh second installation](smoke_repeat.csv) reproduced all nine numeric payloads byte for byte. The ledger contains {len(ledger):,} fitted artifacts. All {len(replay):,} neural checkpoints were restored. The largest absolute difference in latent coordinates was {replay.latent_max_error.max():.2g}. The scoring audit checks deterministic expression readouts and preserves the saved Monte Carlo predictions.
- The first Annoy build on Apple Silicon returned only one neighbor for requests of ten. That invalidated both graph construction and imputation in SpaMosaic. We excluded those files, rebuilt Annoy from its official source with conservative compiler settings and reran all 365 SpaMosaic fits. The final runs passed ten-neighbor retrieval and distance checks. Every paired SpaMosaic prediction varies by location.
- [Reference hashes](reference_hashes.json) identify the frozen scores and available maps. Full-panel GF predictions for arbitrary genes were unavailable. The external cache retains query IDs, panel names, millimeter coordinates, predictions, latent vectors and numeric inference parameters.

## Figures

{captions("../figures")}
"""
    block = f"""### Official model comparison · Milestone 2

{text} {comparison}

{contrast}

Each comparison averages matched runs within section before giving each section equal weight. The table selects the best external mean separately for each metric. Two-sided sign-flip tests use the full set of 20 method-by-endpoint comparisons for Holm correction. Intervals resample sections and are pointwise. The matched reference covers 142 keys per method family across the full 14 sections. The five complete external rotations are available separately. The [results report](results/m2/REPORT.md) includes the two development sections, the balanced seed-17 analysis and all external scores.

{const_rna}

**Information available to the methods.** SpaMosaic imputes missing views. MEFISTO conditions on observed assays. SpatialGlue and MISO use a fixed ridge readout from measured branches. SpatialGlue uses its three-view implementation on the embryo. The scvi-tools route combines a reverse-direction totalVI stress test and a MultiVI adaptation for histone marks. The [protocol](M2_PROTOCOL.md) and [registry](baselines_registry.json) document each readout.

**Spatial structure.** {h1} The distance uses the 48 matched runs scheduled for this endpoint. These descriptive results fall outside the family of 20 reconstruction tests.

**E13 embryo.** {structure} The marker result uses the complete seed-17 rotation. The distance uses the 15 Phase 4 keys with the coupled endpoint. Both describe one embryo.

**Biology and batch mixing.** The three fully observed integration cohorts use matched M1 controls. A seed must retain at least 90% of unintegrated PCA biology and, on the four-organ cohort, 85% of marker R².

{guard}

{sensitivity}

**Within-patient prediction.** {patients} Each of 18 donors carries equal weight. scVI uses an external eight-neighbor spatial readout. MEFISTO uses native GP interpolation. The frozen GF reference also had access to 48 additional slides. These protocols measure within-patient prediction under different training resources.

{constant}
"""
    abstract = (text + f" SpaMosaic had a lower mean coupled H₁ distance than GF "
                f"({distance.SpaMosaic.mean():.2f} versus {distance[GF].mean():.2f}). "
                f"In 18 donors, contiguous RMSE favored GF "
                f"({refs.at['contiguous', 'rmse']:.4f} versus {gp.at['contiguous', 'rmse']:.4f} for MEFISTO), "
                f"while tile RMSE favored MEFISTO ({gp.at['tile_holdout', 'rmse']:.4f} versus "
                f"{refs.at['tile_holdout', 'rmse']:.4f} for GF). The fixed C1 variant passed "
                f"{passes.HumanCITE} of five cross-organ preservation checks.")
    return overview, abstract, block


def main():
    report, abstract, block = material()
    path = ROOT / "PAPER_BLUEPRINT.md"
    draft = insert(path.read_text(), "abstract", abstract +
                   " The official-model comparisons below distinguish native imputation from adapted readouts.",
                   "---\n\n## 1. Introduction")
    draft = insert(draft, "results", block, "---\n\n## 7. Publication-Grade")
    draft = insert(draft, "figures", captions("results/figures"), "---\n\n## 8. Reproducibility")
    draft = insert(draft, "checks", "For Milestone 2, follow the [reproduction commands](M2_PROTOCOL.md#commands). "
                   "The [artifact ledger](results/m2/artifact_index.csv) covers all 2,085 fits. "
                   "The [replay ledger](results/m2/checkpoint_replay.csv) covers all 1,470 neural states. "
                   "Use `M2_REQUIRE_CACHE=1 python -m pytest -q` for the full local verification.")
    (RESULTS / "REPORT.md").write_text(report)
    path.write_text(draft)


if __name__ == "__main__":
    main()
