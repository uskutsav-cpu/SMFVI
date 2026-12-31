#!/usr/bin/env python3
"""Render the M4a results from matched rows and measured scaling runs."""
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/m4a"
GF = "SMFVI_GF"
LAP = "SMFVI_GF_Laplacian"
LATENT = "M1_C1_latent"
GLOBAL = "SMFVI_GF_GlobalHSIC_0.35"
TILE_GF = "SMFVI_GF_Expanded_MultiPlat_48"
MAIN = ("rmse", "gene_r", "local_within_tile_r", "fine_gene_r")
METRICS = (*MAIN, "fine_h1_w1", "fine_energy_ratio")
NAMES = ("RMSE ↓", "Spatial r ↑", "Within-tile r ↑", "Fine r ↑", "H₁ distance ↓", "Fine energy ratio")
MIB = 1024**2


def load(name, version="m4a"):
    return pd.read_csv(ROOT / "results" / version / (name + ".csv"), float_precision="round_trip")


def table(columns, rows):
    def row(seq):
        return "| " + " | ".join(map(str, seq)) + " |"
    return "\n".join([row(columns), row(["---"] + ["---:"] * (len(columns) - 1)), *map(row, rows)])


def integration():
    summary = load("integration_summary")
    human = summary[summary.dataset == "HumanCITE"].set_index("model")
    all_controls = load("integration_controls")
    checks = all_controls[all_controls.dataset == "HumanCITE"]
    default = summary[summary.model == GF].set_index("dataset")
    controls = checks.groupby("control").mean(numeric_only=True)
    controls["passes"] = checks.groupby("control").guardrail_pass.sum()

    def summary_row(label, r):
        return [label, f"{r.bio_retention:.2%}", f"{r.organ_marker_r2_retention:.2%}",
                f"{int(r.passes)}/5", f"{r.batch_score:.3f}", f"{r.ilisi:.3f}", f"{r.ari:.3f}", f"{r.nmi:.3f}"]

    header = ["16-dimensional embedding", "Biology", "Marker R²", "Pass", "Batch", "iLISI", "ARI", "NMI"]
    main_table = table(header, [summary_row(label, human.loc[model]) for model, label in (
        (GF, "**Canonical GF**"), (LATENT, "M1 C1 latent"), (GLOBAL, "Global HSIC 0.35"))])
    extras = table(header, [summary_row(label, controls.loc[name]) for name, label in (
        ("api_defaults", "Public API defaults"), ("global_plus_readout", "Global HSIC + readout"),
        ("companion_pca", "Protein PCA alone"))])
    dbit, osteo = default.loc["DBiT"], default.loc["Osteo"]
    same_tissue = []
    for name, label, matched in (("DBiT", "DBiT embryo", dbit), ("Osteo", "Serial osteosarcoma", osteo)):
        plain = all_controls[(all_controls.dataset == name) & (all_controls.control == "api_defaults")]
        same_tissue.append([label, f"{matched.bio_retention:.2%}", f"{int(matched.passes)}/5",
                            f"{plain.bio_retention.mean():.2%}", f"{plain.guardrail_pass.sum()}/5"])
    other_cohorts = table(["Cohort", "M1 settings · biology", "Passes", "API defaults · biology", "Passes"],
                          same_tissue)
    runs = load("integration_runs")
    miss = runs[(runs.model == GF) & (runs.dataset == "Osteo") & ~runs.guardrail_pass].iloc[0]
    return f"""## Four-organ preservation

**The archived C1 latent passed 0/5 joint checks. The new canonical readout passed 5/5.** The original latent exceeded the shared biology threshold but lost too much marker information. On the same 1,400 spots from tonsil, spleen, thymus and skin, each seed had to retain at least 90% of the unintegrated PCA biology score and 85% of its organ marker R².

{main_table}

The first two rows use the **same fitted encoder** with the M1 hidden width of 96 and the original protein panel for estimating overlap. At mean overlap {human.loc[GF, 'mean_c1_overlap']:.3f}, the new readout combines its latent with centered, variance-matched measured protein PCs, scales that block by the unsupported fraction and projects back to 16 dimensions. It uses neither marker identities nor the six-cluster evaluation labels. The raw output remains available as `.latent`. Global batch HSIC requires `c1_guardrail=False`.

**Preservation came with less mixing.** Organ-neighbor purity reached {human.loc[GF, 'organ_knn_purity']:.2%}. iLISI fell to zero, and ARI and NMI both fell relative to the original latent. The old latent's high ARI and NMI belong to that historical representation.

### Does the readout alone explain the result?

{extras}

The public constructor uses the compressed protein view for its support estimate and a hidden width of 64. The same readout on the global-HSIC latent restored marker retention but missed the biology threshold. Simple protein PCA also passed both thresholds. The readout was designed after observing the marker failure on these data. This comparison measures preservation on a known cohort with RNA observed during fitting. It cannot establish a unique advantage, cell-type accuracy or transfer to new organs.

### Same-tissue preservation

Both settings enable C1. The two replicate cohorts use only the 90% biology requirement. The first pair of columns keeps the M1 settings. The last pair uses the public constructor without optional overrides.

{other_cohorts}

With the M1 settings, seed {int(miss.seed)} on the serial sections retained {miss.bio_retention:.2%}, below the 90% requirement.

[Per-seed scores](integration_runs.csv) · [Cohort means](integration_summary.csv) · [Three controls](integration_controls.csv) · [Original four-organ scores](../m1/scib_cross_organ_guardrail.csv)"""


def paired():
    summary = load("paired_summary")
    means = summary[summary["set"] == "untouched"].set_index("model")
    tests = load("paired_tests")
    raw = load("paired_runs")
    contrasts = load("laplacian_contrasts")
    effects = contrasts[contrasts["set"] == "untouched"].set_index("metric")
    values = []
    for key, title in zip(METRICS, NAMES, strict=True):
        e = effects.loc[key]
        values.append([title, f"{means.loc[GF,key]:.6f}", f"{means.loc[LAP,key]:.6f}",
                       f"{e.laplacian_minus_default:+.6f}", f"[{e.ci95_low:+.6f}, {e.ci95_high:+.6f}]",
                       int(e.paired_runs)])
    results = table(["Endpoint", "Default", "+ Laplacian", "Change", "95% interval", "Keys"], values)
    primary = []
    for key, title in zip(MAIN, NAMES[:4], strict=True):
        t = tests[tests.metric == key].sort_values("external_mean", ascending=key == "rmse").iloc[0]
        primary.append([title, f"{t.gf_mean:.4f}", t.family, f"{t.external_mean:.4f}", f"{t.gf_wins}/12"])
    comparisons = table(["Primary endpoint", "GF", "Best external family", "External", "GF section wins"],
                        primary)
    subset = raw[(raw["set"] == "untouched") & raw.fine_h1_w1.notna()]
    triad = subset.groupby(["model", "tissue"])[["rmse", "fine_gene_r"]].mean().groupby(level=0).mean()
    change = triad.loc[LAP] - triad.loc[GF]
    original = load("paired_sections", "m2")
    spa = original[(original["set"] == "untouched") & (original.family == "SpaMosaic")]
    patient = load("patient_summary", "m2").set_index(["protocol", "model"])
    tile = patient.loc["tile_holdout"].rmse
    contiguous = patient.loc["contiguous"].rmse
    h1 = effects.loc["fine_h1_w1"]
    rmse = effects.loc["rmse"].laplacian_minus_default
    fine = effects.loc["fine_gene_r"].laplacian_minus_default
    if h1.laplacian_minus_default < 0 and rmse > 0 and fine >= 0:
        verdict = "The penalty improved H₁ distance and slightly increased fine r, but worsened RMSE."
    elif h1.laplacian_minus_default < 0 and rmse <= 0 and fine >= 0:
        verdict = "All three point estimates moved in the desired direction."
    else:
        verdict = "The penalty missed at least one of the three reconstruction and topology objectives."
    replay = load("replay_errors").set_index("metric")
    archived = replay.archive_max_abs
    checks = load("paired_folds")
    markers = checks[checks.marker_seed == 17]
    historical = load("reference_runs")
    key = ["tissue", "fold", "seed"]
    prediction = raw[raw.model == GF].set_index(key).prediction_sha256
    matches = prediction.eq(historical.set_index(key).prediction_sha256).sum()
    return f"""## Untouched 12-section reconstruction

The single-section recipe has no batch alignment pairs. Its directed one-step expert now uses CSR. **{matches}/142** prediction arrays matched an independent refit of the pre-M4a Git revision byte for byte. The maximum score difference between these two implementations was {replay.refit_max_abs.max():.3g} across all ten endpoints. Excluded-RNA replacement left the training tensors unchanged on 70/70 folds covering 25,807 out-of-fold spots.

**Historical CSV discrepancy.** Both implementations differ from the archived scores on E13 fold 3 across five seeds. The largest absolute difference was {archived[list(MAIN)].max():.3g} on a primary endpoint and {archived.max():.3g} across all ten endpoints. The archived metadata does not establish the cause. All five keys remain in the analysis. Every primary mean on the 12-section split is within 10⁻⁷ of the archive. The historical files are unchanged.

The [archived seed 17 marker maps](../phase4/gse263333/gse263333_marker_maps.npz) also permit a spotwise comparison. All {int(markers['query'].sum()):,} coordinates and {int(markers.marker_values.sum()):,} observed values for Ttn, Myh3, Map2 and Nes matched. Of the corresponding predictions, {int(markers.marker_differences.sum()):,} differed, all in fold 3. The largest absolute change was {markers.marker_max_abs.max():.3g}. The lowest correlation between the old and new predictions within a gene and fold was {markers.marker_min_r.min():.8f}.

{comparisons}

**{int((tests.p_holm < .05).sum())}/20** primary comparisons favored GF at Holm-adjusted **p = {tests.p_holm.max():.9f}**. Each test uses 12 equally weighted sections, with folds and seeds averaged within section. The five external families come from the frozen M2 fits. Correlation contrasts with MEFISTO use 123 defined pairs, all other primary contrasts 124. These are replays of the same section split.

### Fixed Laplacian ablation

**{verdict}** The default weight remains zero. The other 142 fits changed only the training loss by adding 0.02 times a sparse Laplacian amplitude penalty. Changes below are intervention minus default. Intervals are descriptive percentiles from 10,000 section bootstrap resamples. The two development sections are excluded.

{results}

H₁ distance decreased on {int(h1.lower)}/12 sections. RMSE worsened on {int(effects.loc['rmse', 'higher'])}/12, and the interval for fine r includes zero. Restricting reconstruction to the **same 48 keys** scored for H₁ gave an RMSE change of {change.rmse:+.6f} and a fine-r change of {change.fine_gene_r:+.6f}. The original H₁ mask uses at most 180 spots per evaluation. This loss targets high-frequency amplitude and provides no guarantee about loop structure.

**Two M2 counterresults remain.** SpaMosaic had smaller coupled H₁ distance on all 12 sections ({spa.fine_h1_w1.mean():.2f} versus {means.loc[GF,'fine_h1_w1']:.2f} for default GF). For within-slide patient tile interpolation, MEFISTO achieved RMSE {tile['MEFISTO_GP']:.4f} versus {tile[TILE_GF]:.4f} for GF. Contiguous holdouts favored GF ({contiguous[TILE_GF]:.4f} versus {contiguous['MEFISTO_GP']:.4f}). The patient results use the original M2 comparison across 18 donor groups and a separate atlas model.

[Fold checks](paired_folds.csv) · [Historical refits](reference_runs.csv) · [Fit scores](paired_runs.csv) · [Section means](paired_sections.csv) · [Cohort means](paired_summary.csv) · [Replay errors](replay_errors.csv) · [20 paired tests](paired_tests.csv) · [Ablation contrasts](laplacian_contrasts.csv) · [Patient results](../m2/patient_summary.csv)"""


def scaling():
    env = json.loads((DEST / "environment.json").read_text())
    data = load("scaling_summary")
    grid = data[data.k == 20].sort_values("spots")
    final = grid.iloc[-1]
    fits = load("scaling_fits").set_index(["axis", "metric"])
    runs = load("scaling_runs")
    rows = []
    for r in grid.itertuples():
        rows.append([f"{r.spots:,}", f"{int(r.nnz):,}", f"{r.graph_bytes/MIB:.2f}",
                     f"{r.heat_wall_s:.4f}", f"{r.core_wall_s:.4f}",
                     f"{r.core_wall_s_p25:.4f}–{r.core_wall_s_p75:.4f}",
                     f"{r.total_wall_s:.3f}", f"{r.peak_rss_mib:.1f}"])
    measured = table(["Spots", "Entries", "Graph MiB", "Heat s", "Build + heat s", "Build + heat Q1–Q3 s",
                      "Five stages s", "Peak MiB"], rows)
    widths = table(["Neighbors", "Entries", "Graph MiB", "Heat s", "Build + heat s", "Five stages s"],
                   [[r.k, f"{int(r.nnz):,}", f"{r.graph_bytes/MIB:.2f}", f"{r.heat_wall_s:.4f}",
                     f"{r.core_wall_s:.4f}", f"{r.total_wall_s:.3f}"]
                    for r in data[data.spots == 25000].sort_values("k").itertuples()])
    slopes = []
    for label, key in (("Graph bytes", "graph_bytes"), ("Heat wall time", "heat_wall_s"),
                       ("Heat CPU time", "heat_cpu_s"),
                       ("Build + heat wall time", "core_wall_s"), ("Build + heat CPU time", "core_cpu_s"),
                       ("Five-stage wall time", "total_wall_s")):
        a, b = fits.loc[("spots", key)], fits.loc[("k", key)]
        individual = [np.polyfit(np.log(group.spots), np.log(group[key]), 1)[0]
                      for _, group in runs[runs.k == 20].groupby("seed")]
        slopes.append([label, f"{a.exponent:.3f}", f"{min(individual):.3f}–{max(individual):.3f}",
                       f"{a.linear_r2:.4f}", f"{b.exponent:.3f}", f"{b.linear_r2:.4f}"])
    regressions = table(["Response", "N exponent", "Range by seed", "Linear R² vs N",
                         "k exponent", "Linear R² vs k"], slopes)
    errors = runs[runs.spots == 100000]
    return f"""## Sparse diffusion through 100,000 spots

**{final.core_wall_s:.3f} s** for graph construction plus heat at 100,000 spots, including **{final.heat_wall_s:.3f} s** for heat alone. The median normalized graph and degrees occupied **{final.graph_bytes/MIB:.2f} MiB**. The five-stage process used **{final.peak_rss_mib:.1f} MiB** peak RSS, including Python, Torch and inputs. Each median uses five fresh single-thread processes on {env['cpu']}.

{measured}

These eight sizes use 20 neighbors on fixed-density synthetic grids. At 100,000 spots the middle half of peak RSS measurements spanned {final.peak_rss_mib_p25:.1f}–{final.peak_rss_mib_p75:.1f} MiB. The median process peak after warm-up and input generation was {final.baseline_hwm_mib:.1f} MiB. Each column summarizes the same five runs separately. RSS depends on host load and memory compression. The graph column counts allocated CSR and degree buffers directly.

### Varying the neighborhood at 25,000 spots

{widths}

The 20-neighbor row is shared with the first table. The two sweeps cover 11 distinct settings and 55 fresh processes. Every operation uses all spots.

### How close is scaling to linear?

{regressions}

The polynomial uses one sparse multiplication per degree. For fixed channel count and degree the filter work and graph storage scale as O(Nk). The exponents are log–log slopes fitted to the medians. The range shows the smallest and largest N exponent from five separate fits, one per seed. Each linear R² comes from a separate regression with an intercept using all eight size medians or all four neighborhood medians. A high linear R² alone cannot establish an asymptotic runtime bound. Spatial tree construction, cache effects and shared-host load also affect observed time.

The five stages cover neighbor search and graph construction, degree-24 heat on 24 channels at time 2, a fixed-weight GF forward pass on every row, a nine-time trace estimate and a four-channel gradient check. This measures the spatial operator and inference. Training, exact multi-batch support search and persistent homology lie outside these timings.

The separate `expm_multiply` check covered all {len(runs)} runs. At 100,000 spots the largest absolute error against the independent matrix exponential was **{errors.oracle_max_abs.max():.3g}** and the largest relative Frobenius error was **{errors.oracle_relative_fro.max():.3g}**. The largest signal-adjoint error was {errors.gradient_max_abs.max():.3g}. Validation follows the five-stage memory and time measurements.

[Run log](scaling_runs.csv) · [Medians and quartiles](scaling_summary.csv) · [All regressions](scaling_fits.csv) · [Return estimates](scaling_returns.csv) · [Environment](environment.json)"""


def accuracy():
    eq = load("equivalence")
    full = load("full_heat")
    spectral = load("spectral_accuracy")
    rows = []
    for rho, frame in spectral.groupby("rho"):
        rows.append([rho, f"{frame.recurrence_abs.max():.3g}",
                     f"{(frame.polynomial_return-frame.exact_return).abs().max():.3g}",
                     f"{(frame.polynomial_ds-frame.exact_ds).abs().max():.3g}",
                     f"{(frame.estimated_ds-frame.exact_ds).abs().max():.3g}"])
    results = table(["ρ", "Trace recurrence", "Polynomial return", "Polynomial Dₛ", "32-probe Dₛ"], rows)
    return f"""## Numerical agreement and its limits

Five small graphs at six diffusion times provided {len(eq)} independent dense comparisons, including real E13 histone features. The worst degree-32 float64 absolute heat error was **{eq.heat_max_abs.max():.3g}** and the largest relative Frobenius error was **{eq.heat_relative_fro.max():.3g}**. The maximum random-walk heat error was {eq.walk_max_abs.max():.3g}, the signal gradient error {eq.gradient_max_abs.max():.3g} and the directed one-step error {eq.one_step_max_abs.max():.3g}. The largest float32 decoder discrepancy was {eq.decoder_max_abs.max():.3g}.

**An independent walk at 100,000 spots** rebuilt the weights and normalized the graph by row. Across the same six times on the seed 7 grid, the largest degree-32 heat difference from its matrix exponential was {full.walk_max_abs.max():.3g}. The degree-weighted channel means changed by at most {full.stationary_mean_max_abs.max():.3g}. The public float32 expert differed from the float64 reference by at most {full.api_max_abs.max():.3g}. This check used all 24 channels outside the timing sweep.

**Spectral dimension is an estimate on large graphs.** The table reports maximum absolute differences across the five graphs and nine times. The first column of errors checks the recurrence against direct evaluation of the same polynomial. The other errors compare with the original dense eigenscores.

{results}

With ρ = 0.5, the integer powers are polynomials. With ρ = 0.8, clipping adds truncation error. The 32-probe calculation introduces sampling noise, particularly for small graphs. The exact small-graph path preserves the earlier scores. The strict heat tolerance does not apply to stochastic trace estimates.

[Dense comparisons](equivalence.csv) · [100,000-spot walk](full_heat.csv) · [Convergence by degree](convergence.csv) · [Spectral decomposition of error](spectral_accuracy.csv)"""


def material():
    intro = """# M4a · Coupled diffusion, C1 preservation and reconstruction

[Protocol and API](../../M4A_PROTOCOL.md) · [Offline explorer](../SMFVI_GF_Explorer.html#tabM4a) · [Figure 10 PDF](../figures/fig10_m4a_sparse_scaling.pdf) · [Vector SVG](../figures/fig10_m4a_sparse_scaling.svg)

![Figure 10. Scaling, dense accuracy and cross-organ preservation](../figures/fig10_m4a_sparse_scaling.png)"""
    lineage = """## Release lineage

The unified base `fb74571` already contains M1, M2 (`c394c91`) and M3 (`077c38e`). The supplied M2 patch applied to its M1 base reconstructed the exact M2 tree. The [198-file manifest](frozen.sha256) preserves the earlier results, all earlier figures, data, tests, adapters and the Lean file. M2 contributes the [2,085 official fits](../m2/artifact_index.csv), 70 paired and 50 patient input checks. The original [M3 Figure 7](../figures/fig7_m3_field_blind_spot_audit.pdf) and Nicheformer records remain unchanged."""
    return "\n\n".join([intro, scaling(), accuracy(), integration(), paired(), lineage]) + "\n"


if __name__ == "__main__":
    (DEST / "REPORT.md").write_text(material())
