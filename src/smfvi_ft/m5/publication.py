"""Render the M5 findings from the distributed tables, without computational caches."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohorts import HELD_OUT_FINE, MARKERS, WIDTHS
from .fit import DEPTH, GF, MEAN, MOSAIC, NO_GRAPH, RIDGE, SHUFFLED, TSVD

DATA = Path(__file__).resolve().parents[3] / "results/m5"
NAMES = {GF: "SMFVI-GF", RIDGE: "Panel ridge", MOSAIC: "SpaMosaic", TSVD: "Truncated SVD",
         NO_GRAPH: "GF without graph", DEPTH: "Overlap depth", SHUFFLED: "Shuffled source",
         MEAN: "Constant mean"}
SCORES = dict(r="Raw", partial_r="Partial", within_r="Within block", fine_r="Fine")
LABELS = {"GSE263333_E13": "E13 embryo", "humanspleen": "Spleen", "humantonsil": "Tonsil"}


def table(head, rows):
    def wrap(row):
        if len(row) != len(head):
            raise ValueError("Table width mismatch")
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([wrap(head), wrap(["---"] * len(head)), *map(wrap, rows)])


def fmt(x):
    return f"{x:.3f}" if abs(x) >= .0005 else "0.000"


def interval(lo, hi):
    return "[" + fmt(lo) + ", " + fmt(hi) + "]"


def phase_report(data, read):
    info = json.loads((data / "phase_summary.json").read_text())
    phase = read("phase_diagram.csv.gz")
    rows = []
    for family, m in (("independent", 14), ("independent", 15), ("duplicated", 15),
                      ("duplicated", 29), ("attenuated", 15), ("blind", 64)):
        group = phase[(phase.factor == 4) & (phase.noise == .05) & (phase.family == family)
                      & (phase.overlap == m)]
        first = group.iloc[0]
        rows.append([family.capitalize(), m, first["rank"], fmt(first.noise_gain), fmt(first["bound"]), fmt(first.minimax_error),
                     fmt(np.sqrt((group.rms_error**2).mean()))])
    blocks = table(["Pattern", "Extra rows", "Rank / 16", "Gain", "Inverse bound", "Minimax", "RMS error"], rows)
    physical = read("physical_sweep.csv.gz")
    x = physical[(physical.method == GF) & physical.pitch.isin([12, 16])]
    group = x.groupby(["overlap", "condition"])[["r", "fine_r"]].mean()
    rows = [[width, *(fmt(group.at[(width, case), score]) for score in ("r", "fine_r")
                      for case in ("shared", "blind"))] for width in (4, 8, 16, 32, 64)]
    twins = table(["Shared genes", "All programs r", "Four invisible r", "All fine r", "Four invisible fine r"],
                  rows)
    return f"""## 1. A sharp boundary requires independent information

The [21 Lean theorems](../../formal/IdentifiabilityResolution.lean) separate the general result from the dimension count. A requested output T is identifiable exactly when equal observations imply equal outputs. For linear maps this requires and suffices that ker A ⊆ ker T. A graph built only from A cannot recover information already absent from A. In an unrestricted per-site model a fixed spatial filter that detects a pulse at one site inherits the same obstruction.

For nested measurements and a fixed request, any finite resolving budget defines a unique first successful budget. If the coarse observation reveals c independent modes and the overlap adds the next m, the threshold is **max(0, r − c)** for the first r modes. The proof also rules out fewer than r arbitrary scalar linear measurements for r independently variable target coordinates.

In a 4 × 4 block with one mean, the fifteenth independent contrast is decisive. Duplicating each contrast moves the first identifying width to 29. Attenuating the last contrast preserves exact rank while increasing the noise gain. These examples have noise norm 0.05 and coefficient radius 1.

{blocks}

The minimax column gives the best worst-case error over **all** decoders on the unit ball. If the smallest stretch is s > 0, it equals the smaller of 1 and noise divided by s. A null direction forces it to 1. The zero decoder and least squares supply upper bounds. Two opposite fields on the weakest direction can cancel to the same zero observation, proving the matching lower bound. This result applies to full-block recovery under bounded noise.

Across {info["cells"]:,} settings and {info["fields"]:,} field evaluations, {info["identifiable"]:,} settings were identifiable and {info["certified"]:,} met the error tolerance of 0.25. The best achievable count was {info["attainable"]:,} under the same assumptions. There were **{info["bound_violations"]} bound violations** at numerical slack 10⁻¹⁰. The largest noiseless reconstruction error among identifiable settings was {info["worst_identified_clean_error"]:.3g}. The largest observation norm of a computed unit null witness was {info["worst_kernel_residual"]:.3g}.

### Physical apertures and counts

The second simulation uses a 55 µm disk, square target bins, Poisson draws and the same sparse learning pipeline as the tissue experiments. Reversing four invisible programs leaves every B overlap rate unchanged. The table averages the 12 and 16 µm grids across two exposures and five seeds. A correlation can survive on the visible programs while little high-frequency detail is recovered.

{twins}

[Block grid](phase_diagram.csv.gz) · [Phase totals](phase_summary.json) · [All 400 physical conditions and seven methods](physical_sweep.csv.gz)"""


def certificates(read, designs):
    program = read("program_summary.csv")
    thresholds = read("program_thresholds.csv")
    scores = read("program_scores.csv.gz")
    rows = []
    for rank, group in thresholds.groupby("programs"):
        end = program[(program.programs == rank) & (program.width == 256)].iloc[0]
        low, high = group.first_identifiable_width.min(), group.first_identifiable_width.max()
        rows.append([rank, str(low) if low == high else f"{low}–{high}", f"{end.operator_pass}/75",
                     f"{end.both}/75", fmt(end.r), fmt(end.fine_r)])
    real_grid = table(["Programs", "First exact width", "Operator pass", "Both checks", "Inverse r", "Fine r"], rows)
    y = designs[designs.study == "cross"]
    rows = []
    for width, group in y.groupby("width"):
        rows.append([width, f"{group.identifiable.sum()}/75", f"{group.certified.sum()}/75",
                     fmt(group.error_bound.median()), fmt(group.min_source_noise.min()),
                     f"{group.n_source_feasible.sum():,}/{group.hidden.sum():,}",
                     f"{group.n_operator_and_source.sum():,}", fmt(group.best_compatible_bound.min())])
    audit = table(["Genes", "Identifiable", "Operator pass", "Median bound", "Lowest A residual",
                   "A compatible", "Both checks", "Lowest compatible bound"], rows)
    both = int((scores.operator_pass & scores.feasible).sum())
    return f"""## 2. What can be certified before training?

The [numerical implementation](../../src/smfvi_ft/transferability.py) checks a specified linear readout. Its error bound adds **defect × coefficient radius**, **gain × measurement noise**, and **target drift**. We distinguish an operator passing this inequality from data that can actually satisfy the assumed noise budget. The two checks use no hidden B counts. Target drift remains unverified even when both pass.

### Fixed gene programs on real slides

A secondary analysis fits gene loadings on 304 coarse genes and tests every overlap prefix from 1 to 256. Each assay–seed combination shares the same loadings across all widths. The first exact width is reported across 75 draws. All other columns describe width 256. The operator test assumes RMS noise 0.05, zero drift, radius √304 and tolerance 0.25. A separate constrained least-squares check uses the measured B overlap to test that noise assumption.

{real_grid}

The first exact width equals the assumed rank in these dictionaries. This is a property of these loadings, with no universal cutoff for a raw gene count. Across the 1,500 scored rank–panel combinations, **{both:,} passed both checks**. Scores are for the minimum-norm inverse, with no choice of a preferred rank from held-out performance.

### Shared linear readout on the sparse graph

The primary diagnostic maps A overlap scores and local heat features to their B counterparts. It uses a 2.5% singular-value cutoff and a unit coefficient radius. For each width, 75 designs give 3,600 gene–design checks. We compute the smallest possible standardized residual on A for each gene over the entire coefficient ball, before considering target drift. An operator pass alone would overstate what the observations support.

{audit}

The operator alone passed for **{y.certified.sum()} of {len(y)} designs**. The smallest source residual was {fmt(y.min_source_noise.min())}, above the assumed 0.05. The last column minimizes the upper bound over all A-compatible noise budgets and all genes at that width. Even with a separate noise budget for each gene, **{y.n_compatible_at_any_noise.sum():,} of {y.hidden.sum():,}** gene–design checks pass at tolerance 0.25. The smallest compatible upper bound is {fmt(y.best_compatible_bound.min())}. That value limits what the certificate can establish. It gives no lower bound on actual prediction errors.

The fixed scenario uses noise 0.05, zero drift and tolerance 0.25. It supplies **no unconditional accuracy guarantee** for any neural prediction. A failed check cannot exclude useful predictive correlation.

[All 76,800 program prefixes](program_frontier.csv.gz) · [First identifying widths](program_thresholds.csv) · [Scored programs](program_scores.csv.gz) · [Program summary](program_summary.csv) · [Graph certificates](designs.csv) · [Gene-level source residuals](source_noise.csv.gz)"""


def real_report(summary, tests, assays, designs):
    main = summary[(summary.study == "cross") & (summary.width == 256)].set_index("method")
    rows = []
    for name in (GF, RIDGE, MOSAIC, TSVD, NO_GRAPH, DEPTH, SHUFFLED, MEAN):
        r = main.loc[name]
        rows.append([NAMES[name], fmt(r.r), interval(r.r_lo, r.r_hi),
                     *(fmt(r[k]) for k in ("partial_r", "within_r", "fine_r", "coarse_r", "rmse_z",
                                           "fine_amplitude"))])
    methods = table(["Method", "Raw r", "95% interval", "Partial", "Within 55 µm", "Fine",
                     "Coarse", "z RMSE", "Fine amplitude"], rows)
    comparisons = table(["Baseline", "Endpoint", "GF wins", "GF − baseline", "95% interval",
                         "Exact p", "Holm p"],
                        [[NAMES[t.baseline], SCORES[t.endpoint], f"{t.wins}/6", fmt(t.difference),
                          interval(t.ci_low, t.ci_high), f"{t.p_exact:.5f}", f"{t.p_holm:.5f}"]
                         for t in tests.itertuples()])
    rows = []
    for width in WIDTHS:
        d = summary[(summary.study == "cross") & (summary.width == width)].set_index("method")
        rows.append([width, *(fmt(d.at[k, "r"]) for k in (GF, NO_GRAPH, RIDGE, DEPTH, SHUFFLED)),
                     fmt(d.at[GF, "partial_r"]), fmt(d.at[GF, "fine_r"])])
    sweep = table(["Shared genes", "GF r", "GF without graph", "Ridge r", "Depth r", "Shuffled r", "GF partial", "GF fine"], rows)
    rows = []
    subset = designs[(designs.study == "cross") & (designs.width == 256)]
    selected = assays[(assays.study == "cross") & (assays.width == 256)]
    for slide, group in subset.groupby("slide"):
        on = selected[selected.slide == slide].set_index("method")
        rows.append([group.source.iloc[0], slide, int(group.pitch_b.iloc[0]),
                     f"{100*group.empty_b.sum()/group.n_b.sum():.1f}%",
                     *(fmt(on.at[k, "r"]) for k in (GF, RIDGE, MOSAIC)),
                     fmt(on.at[GF, "fine_r"])])
    specimen_r = selected.groupby(["unit", "method"]).r.mean().unstack()
    ridge_wins = int((specimen_r[RIDGE] > specimen_r[GF]).sum())
    ablation_wins = int((specimen_r[NO_GRAPH] > specimen_r[GF]).sum())
    cases = table(["Coarse source", "Fine assay", "µm", "No overlap counts", "GF r", "Ridge r",
                   "SpaMosaic r", "GF fine"], rows)
    return f"""## 3. Can the field predict genes omitted from a finer assay?

The 15 assay outputs cover six tissue specimens. Each uses 4,096 target sites in four coordinate-selected neighborhoods. We transfer 48 genes from 55 µm Visium-family capture spots to 16 µm HD bins or occupied 12 µm Xenium bins. The two assays are unregistered. This evaluates cross-assay prediction within specimens. It cannot establish recovery of the same subspot molecules or generalization to new patients.

### Varying the measured panel

One seed fixes the A-selected hidden genes and the order of the shared genes. We vary the prefix while keeping B positions and scoring truth fixed. We average the five seeds within each assay, then assay outputs within each specimen and finally the six specimen means.

{sweep}

### Primary comparison at 256 shared genes

Raw r is gene-wise spatial Pearson correlation against log1p counts. Partial r removes overlap depth. The within-block score removes means in 55 µm squares. Fine and coarse scores use the same coordinate-only graph for every method. Lower standardized RMSE is better. The amplitude ratio compares predicted and observed high-pass norms. A ratio of one alone says nothing about localization.

{methods}

Panel ridge exceeded the full neural field on raw r in **{ridge_wins} of 6 specimens**. Repeating focal PCs in all three streams instead of supplying graph context also gave a higher mean in **{ablation_wins} of 6**. The mean difference between the full field and this ablation was {main.at[GF, "r"] - main.at[NO_GRAPH, "r"]:+.3f} for raw r and {main.at[GF, "fine_r"] - main.at[NO_GRAPH, "fine_r"]:+.3f} for fine r. These descriptive comparisons give no evidence that the additional spatial context improved transfer at this width.

Overlap depth alone reached r = {fmt(main.at[DEPTH, "r"])}. Shuffling source labels reduced panel ridge to r = {fmt(main.at[SHUFFLED, "r"])}. Depth correction and high-pass filtering still leave possible assay-specific effects.

### Paired uncertainty

Each difference is SMFVI-GF minus the baseline, paired by specimen. The percentile intervals use 20,000 specimen resamples. Signs are exchangeable under the sign-flip null. The smallest attainable two-sided p with six units is 2/64. The Holm adjustment covers all eight comparisons. **{int((tests.p_holm < .05).sum())} of eight comparisons pass 0.05 after adjustment.** With so few specimens, a non-significant result does not demonstrate equivalence.

{comparisons}

### All assay outputs

The fraction with no overlap counts includes all five seeds at width 256. These locations remain in the scored set. Alternative segmentations and assays from the same specimen are repeated measurements.

{cases}

[Run scores](scores.csv.gz) · [Per-gene scores and validity masks](gene_scores.csv.gz) · [Assay means](assays.csv) · [Specimen and donor means](units.csv) · [Summary](summary.csv) · [Paired tests](paired_tests.csv)"""


def controls(read, summary, assays, designs):
    full = designs[designs.study == "whole"]
    whole = full.drop_duplicates("slide").set_index("slide")
    entries = full.groupby("slide").b_edges.max()
    rows = []
    for slide in HELD_OUT_FINE:
        d = assays[(assays.slide == slide) & (assays.width == 256) & (assays.method == GF)].set_index("study")
        w = whole.loc[slide]
        rows.append([slide, f"{w.native_b:,}", f"{w.n_b:,}", f"{entries.at[slide]:,}",
                     *(fmt(d.at[k, m]) for m in ("r", "fine_r") for k in ("cross", "whole"))])
    ext = table(["Assay", "Native rows", "Occupied sites", "B graph entries", "Region r", "Whole r",
                 "Region fine", "Whole fine"], rows)
    rows = []
    for q in (2, 3, 4):
        c = summary[(summary.study == "coarsen") & (summary.factor == q)].set_index("method")
        rows.append([f"{q} × {q}", *(fmt(c.at[GF, k]) for k in SCORES),
                     fmt(c.at[RIDGE, "r"]), fmt(c.at[DEPTH, "r"])])
    sums = table(["Source block", "GF r", "GF partial", "GF within", "GF fine", "Ridge r", "Depth r"], rows)
    genes = read("gene_scores.csv.gz")
    annotations = designs[(designs.study == "coarsen") & (designs.factor == 2)][["run", "slide"]]
    coarsened = genes[genes.variable].merge(annotations, on="run", validate="m:1")
    rows = []
    for slide, markers in MARKERS.items():
        for name in markers:
            rows.append([LABELS[slide], name])
            block = coarsened[(coarsened.slide == slide) & (coarsened.gene == name)]
            by_method = block.groupby("method")[["r", "within_r", "fine_r"]].mean()
            rows[-1].extend([fmt(by_method.at[GF, k]) for k in ("r", "within_r", "fine_r")])
            rows[-1].extend([fmt(by_method.at[k, "r"]) for k in (RIDGE, DEPTH)])
    targets = table(["Tissue", "Marker", "GF r", "GF within", "GF fine", "Ridge r", "Depth r"], rows)
    donor = summary[summary.study == "donor"].set_index("method")
    same = table(["Method", "Raw r", "Partial", "Within 200 µm", "Fine", "z RMSE"],
                 [[NAMES[name], *(fmt(donor.at[name, k]) for k in (*SCORES, "rmse_z"))]
                  for name in (GF, RIDGE, TSVD, NO_GRAPH, DEPTH, SHUFFLED, MEAN)])
    return f"""## 4. Sensitivity and controls

### Whole fine sections

The three fine MultiPlat holdouts reuse the width-256 source panels and fitted neural weights. SMFVI-GF recomputes overlap scaling and the full-section sparse graph. The regional and whole-section scores share positions and are not independent.

{ext}

The full sections contain **{int(whole.n_b.sum()):,} occupied target sites** before seed repetition. For HD the native rows are square bins. For Xenium they are cells, aggregated by centroid after the column mask. The entry count is the largest number of stored coefficients in the symmetric B graph across the five seeds. For 12 neighbors per site the construction stores at most 25 entries per site on average, including isolated rows. The official comparator runs only on the regional subsets.

### Exact coarsening with a spatial guard

A training label is the exact sum over available training rows in its block. Every block that intersects a query is removed from A. A guard also separates nearest neighbors. The evaluation holds out 48 genes with 128 measured genes across five spatial folds per tissue. We average folds first, then give the three tissues equal weight.

{sums}

Selected RNA markers at 2× coarsening, averaged over folds with variable truth, show how the aggregate relates to named genes.

{targets}

### Leave one donor out

The GSE293065 control excludes every section of the target donor. Of 501 genes observed in all sections, 350 are visible and 151 are hidden across the entire B section. We score the archived evaluation rows in all 25 sections and give each of the 18 donor groups equal weight. This is a same-pitch expression task.

{same}

[Marker maps](marker_maps.json.gz) · [Frozen panel names](panels.json.gz)"""


def material(data=DATA):
    def read(name):
        return pd.read_csv(data / name, float_precision="round_trip")

    summary = read("summary.csv")
    assays = read("assays.csv")
    designs = read("designs.csv")
    tests = read("paired_tests.csv")
    main = summary[(summary.study == "cross") & (summary.width == 256)].set_index("method")
    audit = json.loads((data / "baseline_provenance_audit.json").read_text())
    intro = f"""# M5 · Identifiability and fine-scale gene transfer

[Protocol and commands](../../M5_PROTOCOL.md) · [Offline explorer](../SMFVI_GF_Explorer.html#tabM5) · [Figure 8 PDF](../figures/fig8_m5_identifiability_resolution.pdf) · [Vector SVG](../figures/fig8_m5_identifiability_resolution.svg)

**Independent measurements set a sharp limit for a specified field class.** A model can cross that boundary and still amplify noise, or fail to represent the observed tissue. Both failures matter when deciding whether a measurement panel supports finer predictions.

Across six specimens at 256 shared genes, SMFVI-GF reached **r = {main.at[GF, "r"]:.3f}** against hidden fine-slide counts. Panel ridge reached **{main.at[RIDGE, "r"]:.3f}** and official SpaMosaic **{main.at[MOSAIC, "r"]:.3f}**. SMFVI-GF reached {main.at[GF, "partial_r"]:.3f} after removing the linear effect of observed depth and {main.at[GF, "within_r"]:.3f} within 55 µm squares. Panel ridge had the strongest raw correlation at this width and exceeded SMFVI-GF in all six specimens. No primary comparison met the Holm-adjusted 0.05 cutoff.

![Figure 8. Phase boundaries, observed gene programs, fine-scale prediction, guarded controls and measured and predicted spatial maps](../figures/fig8_m5_identifiability_resolution.png)

**Figure 8 (M5).** A compares independent and duplicated contrasts. B shows the fraction of 75 assay–seed draws that identify all requested gene outputs under 32 fixed source programs, meet the noise bound, or also satisfy an overlap-only residual check. C compares paired simulations with one standard error across seeds. D shows the shared-panel sweep and the GF ablation without graph context. E shows 95% specimen bootstrap intervals. D and E use equal specimen weights. F averages tissues after averaging folds. G and H show the 1,024 sites nearest the lower coordinate quartiles on two assays, with seed 101 at width 256. I combines the five held-out folds. Color limits are shared and values outside ±1.5 are clipped for display only."""
    provenance = f"""## 5. Blinding and provenance

The target reader releases the positive overlap list before any bin aggregation or normalization. B has no target view in the official worker. The estimation path has no access to a full B library, hidden expression or other modalities. The evaluation opens the target genes only after the predictions are frozen. The original platform-provided tissue masks, cell segmentations and assay vocabularies are taken as given.

The [poison checks](canaries.json) replace the hidden B entries, including structural zeros, with nonfinite or extreme values. All 85 real and 16 physical simulation replays matched the original graph, fitted weights and predictions bit for bit. All 300 additional gene-program predictions at seed 101 also matched. The [official implementation]({audit["official"]["upstream"]}/tree/{audit["official"]["git_sha"]}) completed {audit["fits"]} primary fits plus {audit["additional_poison_replays"]} poisoned refits with matching input, state and prediction hashes. **Maximum absolute prediction change was 0.0.**

We reused the existing M2 environment and compatibility edits, verified source hashes, and tested neighbor retrieval before training. The pinned dependencies emitted deprecation notices about TorchScript and Python typing. The [provenance audit](baseline_provenance_audit.json) retains the messages, versions, settings and hashes. The external comparison is limited to the 4,096-site regional task.

[Input manifest](input_manifest.json) · [Runtime settings](protocol.json) · [Operator code](../../src/smfvi_ft/transferability.py) · [Evidence tests](../../tests/test_m5_results.py)"""
    return "\n\n".join((intro, phase_report(data, read), certificates(read, designs),
                        real_report(summary, tests, assays, designs),
                        controls(read, summary, assays, designs), provenance)) + "\n"
