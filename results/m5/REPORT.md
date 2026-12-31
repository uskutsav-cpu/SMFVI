# M5 · Identifiability and fine-scale gene transfer

[Protocol and commands](../../M5_PROTOCOL.md) · [Offline explorer](../SMFVI_GF_Explorer.html#tabM5) · [Figure 8 PDF](../figures/fig8_m5_identifiability_resolution.pdf) · [Vector SVG](../figures/fig8_m5_identifiability_resolution.svg)

**Independent measurements set a sharp limit for a specified field class.** A model can cross that boundary and still amplify noise, or fail to represent the observed tissue. Both failures matter when deciding whether a measurement panel supports finer predictions.

Across six specimens at 256 shared genes, SMFVI-GF reached **r = 0.252** against hidden fine-slide counts. Panel ridge reached **0.330** and official SpaMosaic **0.250**. SMFVI-GF reached 0.184 after removing the linear effect of observed depth and 0.161 within 55 µm squares. Panel ridge had the strongest raw correlation at this width and exceeded SMFVI-GF in all six specimens. No primary comparison met the Holm-adjusted 0.05 cutoff.

![Figure 8. Phase boundaries, observed gene programs, fine-scale prediction, guarded controls and measured and predicted spatial maps](../figures/fig8_m5_identifiability_resolution.png)

**Figure 8 (M5).** A compares independent and duplicated contrasts. B shows the fraction of 75 assay–seed draws that identify all requested gene outputs under 32 fixed source programs, meet the noise bound, or also satisfy an overlap-only residual check. C compares paired simulations with one standard error across seeds. D shows the shared-panel sweep and the GF ablation without graph context. E shows 95% specimen bootstrap intervals. D and E use equal specimen weights. F averages tissues after averaging folds. G and H show the 1,024 sites nearest the lower coordinate quartiles on two assays, with seed 101 at width 256. I combines the five held-out folds. Color limits are shared and values outside ±1.5 are clipped for display only.

## 1. A sharp boundary requires independent information

The [21 Lean theorems](../../formal/IdentifiabilityResolution.lean) separate the general result from the dimension count. A requested output T is identifiable exactly when equal observations imply equal outputs. For linear maps this requires and suffices that ker A ⊆ ker T. A graph built only from A cannot recover information already absent from A. In an unrestricted per-site model a fixed spatial filter that detects a pulse at one site inherits the same obstruction.

For nested measurements and a fixed request, any finite resolving budget defines a unique first successful budget. If the coarse observation reveals c independent modes and the overlap adds the next m, the threshold is **max(0, r − c)** for the first r modes. The proof also rules out fewer than r arbitrary scalar linear measurements for r independently variable target coordinates.

In a 4 × 4 block with one mean, the fifteenth independent contrast is decisive. Duplicating each contrast moves the first identifying width to 29. Attenuating the last contrast preserves exact rank while increasing the noise gain. These examples have noise norm 0.05 and coefficient radius 1.

| Pattern | Extra rows | Rank / 16 | Gain | Inverse bound | Minimax | RMS error |
| --- | --- | --- | --- | --- | --- | --- |
| Independent | 14 | 15 | 1.000 | 1.050 | 1.000 | 0.200 |
| Independent | 15 | 16 | 1.000 | 0.050 | 0.050 | 0.050 |
| Duplicated | 15 | 9 | 1.000 | 1.050 | 1.000 | 0.551 |
| Duplicated | 29 | 16 | 1.000 | 0.050 | 0.050 | 0.027 |
| Attenuated | 15 | 16 | 50.000 | 2.500 | 1.000 | 0.974 |
| Blind | 64 | 15 | 1.000 | 1.050 | 1.000 | 0.194 |

The minimax column gives the best worst-case error over **all** decoders on the unit ball. If the smallest stretch is s > 0, it equals the smaller of 1 and noise divided by s. A null direction forces it to 1. The zero decoder and least squares supply upper bounds. Two opposite fields on the weakest direction can cancel to the same zero observation, proving the matching lower bound. This result applies to full-block recovery under bounded noise.

Across 41,600 settings and 1,331,200 field evaluations, 18,840 settings were identifiable and 14,955 met the error tolerance of 0.25. The best achievable count was 14,955 under the same assumptions. There were **0 bound violations** at numerical slack 10⁻¹⁰. The largest noiseless reconstruction error among identifiable settings was 5.64e-14. The largest observation norm of a computed unit null witness was 1.15e-14.

### Physical apertures and counts

The second simulation uses a 55 µm disk, square target bins, Poisson draws and the same sparse learning pipeline as the tissue experiments. Reversing four invisible programs leaves every B overlap rate unchanged. The table averages the 12 and 16 µm grids across two exposures and five seeds. A correlation can survive on the visible programs while little high-frequency detail is recovered.

| Shared genes | All programs r | Four invisible r | All fine r | Four invisible fine r |
| --- | --- | --- | --- | --- |
| 4 | 0.290 | 0.299 | 0.024 | 0.001 |
| 8 | 0.427 | 0.373 | 0.050 | 0.003 |
| 16 | 0.480 | 0.397 | 0.068 | 0.003 |
| 32 | 0.494 | 0.378 | 0.076 | 0.003 |
| 64 | 0.533 | 0.395 | 0.100 | 0.001 |

[Block grid](phase_diagram.csv.gz) · [Phase totals](phase_summary.json) · [All 400 physical conditions and seven methods](physical_sweep.csv.gz)

## 2. What can be certified before training?

The [numerical implementation](../../src/smfvi_ft/transferability.py) checks a specified linear readout. Its error bound adds **defect × coefficient radius**, **gain × measurement noise**, and **target drift**. We distinguish an operator passing this inequality from data that can actually satisfy the assumed noise budget. The two checks use no hidden B counts. Target drift remains unverified even when both pass.

### Fixed gene programs on real slides

A secondary analysis fits gene loadings on 304 coarse genes and tests every overlap prefix from 1 to 256. Each assay–seed combination shares the same loadings across all widths. The first exact width is reported across 75 draws. All other columns describe width 256. The operator test assumes RMS noise 0.05, zero drift, radius √304 and tolerance 0.25. A separate constrained least-squares check uses the measured B overlap to test that noise assumption.

| Programs | First exact width | Operator pass | Both checks | Inverse r | Fine r |
| --- | --- | --- | --- | --- | --- |
| 8 | 8 | 75.0/75 | 0.0/75 | 0.352 | 0.258 |
| 16 | 16 | 75.0/75 | 0.0/75 | 0.350 | 0.254 |
| 32 | 32 | 71.0/75 | 0.0/75 | 0.333 | 0.236 |
| 64 | 64 | 66.0/75 | 0.0/75 | 0.303 | 0.210 |

The first exact width equals the assumed rank in these dictionaries. This is a property of these loadings, with no universal cutoff for a raw gene count. Across the 1,500 scored rank–panel combinations, **0 passed both checks**. Scores are for the minimum-norm inverse, with no choice of a preferred rank from held-out performance.

### Shared linear readout on the sparse graph

The primary diagnostic maps A overlap scores and local heat features to their B counterparts. It uses a 2.5% singular-value cutoff and a unit coefficient radius. For each width, 75 designs give 3,600 gene–design checks. We compute the smallest possible standardized residual on A for each gene over the entire coefficient ball, before considering target drift. An operator pass alone would overstate what the observations support.

| Genes | Identifiable | Operator pass | Median bound | Lowest A residual | A compatible | Both checks | Lowest compatible bound |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 74/75 | 69/75 | 0.120 | 0.170 | 0/3,600 | 0 | 0.454 |
| 32 | 75/75 | 68/75 | 0.154 | 0.169 | 0/3,600 | 0 | 0.660 |
| 64 | 75/75 | 74/75 | 0.133 | 0.169 | 0/3,600 | 0 | 0.511 |
| 128 | 75/75 | 75/75 | 0.135 | 0.168 | 0/3,600 | 0 | 0.515 |
| 256 | 75/75 | 75/75 | 0.134 | 0.167 | 0/3,600 | 0 | 0.460 |

The operator alone passed for **361 of 375 designs**. The smallest source residual was 0.167, above the assumed 0.05. The last column minimizes the upper bound over all A-compatible noise budgets and all genes at that width. Even with a separate noise budget for each gene, **0 of 18,000** gene–design checks pass at tolerance 0.25. The smallest compatible upper bound is 0.454. That value limits what the certificate can establish. It gives no lower bound on actual prediction errors.

The fixed scenario uses noise 0.05, zero drift and tolerance 0.25. It supplies **no unconditional accuracy guarantee** for any neural prediction. A failed check cannot exclude useful predictive correlation.

[All 76,800 program prefixes](program_frontier.csv.gz) · [First identifying widths](program_thresholds.csv) · [Scored programs](program_scores.csv.gz) · [Program summary](program_summary.csv) · [Graph certificates](designs.csv) · [Gene-level source residuals](source_noise.csv.gz)

## 3. Can the field predict genes omitted from a finer assay?

The 15 assay outputs cover six tissue specimens. Each uses 4,096 target sites in four coordinate-selected neighborhoods. We transfer 48 genes from 55 µm Visium-family capture spots to 16 µm HD bins or occupied 12 µm Xenium bins. The two assays are unregistered. This evaluates cross-assay prediction within specimens. It cannot establish recovery of the same subspot molecules or generalization to new patients.

### Varying the measured panel

One seed fixes the A-selected hidden genes and the order of the shared genes. We vary the prefix while keeping B positions and scoring truth fixed. We average the five seeds within each assay, then assay outputs within each specimen and finally the six specimen means.

| Shared genes | GF r | GF without graph | Ridge r | Depth r | Shuffled r | GF partial | GF fine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 0.184 | 0.173 | 0.202 | 0.157 | -0.009 | 0.119 | 0.069 |
| 32 | 0.200 | 0.199 | 0.242 | 0.168 | -0.003 | 0.141 | 0.084 |
| 64 | 0.218 | 0.233 | 0.273 | 0.180 | -0.003 | 0.157 | 0.103 |
| 128 | 0.237 | 0.263 | 0.304 | 0.184 | -0.002 | 0.170 | 0.125 |
| 256 | 0.252 | 0.281 | 0.330 | 0.185 | 0.002 | 0.184 | 0.144 |

### Primary comparison at 256 shared genes

Raw r is gene-wise spatial Pearson correlation against log1p counts. Partial r removes overlap depth. The within-block score removes means in 55 µm squares. Fine and coarse scores use the same coordinate-only graph for every method. Lower standardized RMSE is better. The amplitude ratio compares predicted and observed high-pass norms. A ratio of one alone says nothing about localization.

| Method | Raw r | 95% interval | Partial | Within 55 µm | Fine | Coarse | z RMSE | Fine amplitude |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SMFVI-GF | 0.252 | [0.213, 0.303] | 0.184 | 0.161 | 0.144 | 0.493 | 0.967 | 0.142 |
| Panel ridge | 0.330 | [0.303, 0.370] | 0.252 | 0.244 | 0.226 | 0.588 | 0.921 | 0.277 |
| SpaMosaic | 0.250 | [0.229, 0.272] | 0.185 | 0.158 | 0.135 | 0.523 | 1.001 | 0.418 |
| Truncated SVD | 0.325 | [0.298, 0.365] | 0.251 | 0.241 | 0.225 | 0.575 | 0.923 | 0.231 |
| GF without graph | 0.281 | [0.251, 0.321] | 0.200 | 0.206 | 0.191 | 0.503 | 0.961 | 0.275 |
| Overlap depth | 0.185 | [0.138, 0.247] | 0.000 | 0.145 | 0.143 | 0.265 | 0.983 | 0.248 |
| Shuffled source | 0.002 | [-0.004, 0.009] | 0.000 | -0.002 | -0.002 | 0.011 | 1.003 | 0.076 |
| Constant mean | 0.000 | [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

Panel ridge exceeded the full neural field on raw r in **6 of 6 specimens**. Repeating focal PCs in all three streams instead of supplying graph context also gave a higher mean in **6 of 6**. The mean difference between the full field and this ablation was -0.030 for raw r and -0.047 for fine r. These descriptive comparisons give no evidence that the additional spatial context improved transfer at this width.

Overlap depth alone reached r = 0.185. Shuffling source labels reduced panel ridge to r = 0.002. Depth correction and high-pass filtering still leave possible assay-specific effects.

### Paired uncertainty

Each difference is SMFVI-GF minus the baseline, paired by specimen. The percentile intervals use 20,000 specimen resamples. Signs are exchangeable under the sign-flip null. The smallest attainable two-sided p with six units is 2/64. The Holm adjustment covers all eight comparisons. **0 of eight comparisons pass 0.05 after adjustment.** With so few specimens, a non-significant result does not demonstrate equivalence.

| Baseline | Endpoint | GF wins | GF − baseline | 95% interval | Exact p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Panel ridge | Raw | 0/6 | -0.078 | [-0.097, -0.058] | 0.03125 | 0.25000 |
| SpaMosaic | Raw | 2/6 | 0.002 | [-0.017, 0.031] | 0.96875 | 1.00000 |
| Panel ridge | Partial | 0/6 | -0.069 | [-0.082, -0.056] | 0.03125 | 0.25000 |
| SpaMosaic | Partial | 2/6 | -0.001 | [-0.013, 0.014] | 0.96875 | 1.00000 |
| Panel ridge | Within block | 0/6 | -0.083 | [-0.098, -0.067] | 0.03125 | 0.25000 |
| SpaMosaic | Within block | 3/6 | 0.004 | [-0.009, 0.018] | 0.68750 | 1.00000 |
| Panel ridge | Fine | 0/6 | -0.082 | [-0.096, -0.066] | 0.03125 | 0.25000 |
| SpaMosaic | Fine | 4/6 | 0.009 | [-0.001, 0.019] | 0.18750 | 0.75000 |

### All assay outputs

The fraction with no overlap counts includes all five seeds at width 256. These locations remain in the scored set. Alternative segmentations and assays from the same specimen are repeated measurements.

| Coarse source | Fine assay | µm | No overlap counts | GF r | Ridge r | SpaMosaic r | GF fine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cytassist_bladder | visiumhd_bladder | 16 | 0.0% | 0.558 | 0.600 | 0.409 | 0.104 |
| cytassist_lung | visiumhd_lung | 16 | 0.2% | 0.047 | 0.188 | 0.047 | 0.001 |
| visium_breast | xenium5K_breast | 12 | 0.3% | 0.268 | 0.393 | 0.320 | 0.193 |
| visium_lung | xenium5K_lung | 12 | 0.2% | 0.294 | 0.429 | 0.317 | 0.194 |
| visium_breast | xeniumMT_breast | 12 | 0.6% | 0.189 | 0.270 | 0.197 | 0.133 |
| cytassist_colorectal | xeniumMT_colorectal | 12 | 0.1% | 0.246 | 0.292 | 0.244 | 0.165 |
| cytassist_lung | xeniumMT_lung | 12 | 0.1% | 0.239 | 0.333 | 0.265 | 0.178 |
| cytassist_lymphoma | xeniumMT_lymphoma | 12 | 0.0% | 0.207 | 0.291 | 0.220 | 0.165 |
| cytassist_ovarian | xeniumMT_ovarian | 12 | 0.0% | 0.243 | 0.322 | 0.258 | 0.177 |
| cytassist_bladder | xenium_bladder | 12 | 0.0% | 0.178 | 0.251 | 0.184 | 0.095 |
| visium_breast | xenium_breast | 12 | 0.0% | 0.216 | 0.287 | 0.216 | 0.120 |
| visium_colorectal | xenium_colorectal | 12 | 0.0% | 0.275 | 0.316 | 0.268 | 0.171 |
| visium_lung | xenium_lung | 12 | 0.0% | 0.219 | 0.314 | 0.227 | 0.125 |
| visium_lymphoma | xenium_lymphoma | 12 | 0.0% | 0.198 | 0.291 | 0.224 | 0.154 |
| cytassist_ovarian | xenium_ovarian | 12 | 0.0% | 0.265 | 0.326 | 0.273 | 0.156 |

[Run scores](scores.csv.gz) · [Per-gene scores and validity masks](gene_scores.csv.gz) · [Assay means](assays.csv) · [Specimen and donor means](units.csv) · [Summary](summary.csv) · [Paired tests](paired_tests.csv)

## 4. Sensitivity and controls

### Whole fine sections

The three fine MultiPlat holdouts reuse the width-256 source panels and fitted neural weights. SMFVI-GF recomputes overlap scaling and the full-section sparse graph. The regional and whole-section scores share positions and are not independent.

| Assay | Native rows | Occupied sites | B graph entries | Region r | Whole r | Region fine | Whole fine |
| --- | --- | --- | --- | --- | --- | --- | --- |
| visiumhd_lung | 158,361 | 158,361 | 1,916,986 | 0.047 | 0.055 | 0.001 | 0.000 |
| xenium_colorectal | 264,691 | 167,326 | 2,205,204 | 0.275 | 0.302 | 0.171 | 0.169 |
| xeniumMT_ovarian | 220,684 | 142,463 | 1,889,404 | 0.243 | 0.306 | 0.177 | 0.181 |

The full sections contain **468,150 occupied target sites** before seed repetition. For HD the native rows are square bins. For Xenium they are cells, aggregated by centroid after the column mask. The entry count is the largest number of stored coefficients in the symmetric B graph across the five seeds. For 12 neighbors per site the construction stores at most 25 entries per site on average, including isolated rows. The official comparator runs only on the regional subsets.

### Exact coarsening with a spatial guard

A training label is the exact sum over available training rows in its block. Every block that intersects a query is removed from A. A guard also separates nearest neighbors. The evaluation holds out 48 genes with 128 measured genes across five spatial folds per tissue. We average folds first, then give the three tissues equal weight.

| Source block | GF r | GF partial | GF within | GF fine | Ridge r | Depth r |
| --- | --- | --- | --- | --- | --- | --- |
| 2 × 2 | 0.418 | 0.109 | 0.268 | 0.287 | 0.407 | 0.469 |
| 3 × 3 | 0.355 | 0.065 | 0.239 | 0.233 | 0.307 | 0.469 |
| 4 × 4 | 0.336 | 0.034 | 0.228 | 0.216 | 0.280 | 0.472 |

Selected RNA markers at 2× coarsening, averaged over folds with variable truth, show how the aggregate relates to named genes.

| Tissue | Marker | GF r | GF within | GF fine | Ridge r | Depth r |
| --- | --- | --- | --- | --- | --- | --- |
| E13 embryo | Myh3 | 0.567 | 0.253 | 0.263 | 0.553 | 0.475 |
| Tonsil | IGKC | 0.730 | 0.608 | 0.624 | 0.734 | 0.938 |
| Tonsil | IGHG1 | 0.635 | 0.533 | 0.538 | 0.671 | 0.857 |
| Tonsil | CD74 | 0.662 | 0.470 | 0.499 | 0.673 | 0.831 |
| Spleen | CD74 | 0.260 | 0.177 | 0.194 | 0.234 | 0.262 |

### Leave one donor out

The GSE293065 control excludes every section of the target donor. Of 501 genes observed in all sections, 350 are visible and 151 are hidden across the entire B section. We score the archived evaluation rows in all 25 sections and give each of the 18 donor groups equal weight. This is a same-pitch expression task.

| Method | Raw r | Partial | Within 200 µm | Fine | z RMSE |
| --- | --- | --- | --- | --- | --- |
| SMFVI-GF | 0.273 | 0.083 | 0.176 | 0.176 | 0.973 |
| Panel ridge | 0.283 | 0.106 | 0.179 | 0.179 | 0.963 |
| Truncated SVD | 0.277 | 0.111 | 0.178 | 0.178 | 0.973 |
| GF without graph | 0.274 | 0.081 | 0.177 | 0.178 | 0.965 |
| Overlap depth | 0.271 | 0.000 | 0.179 | 0.178 | 0.961 |
| Shuffled source | 0.004 | -0.003 | -0.001 | -0.001 | 1.002 |
| Constant mean | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 |

[Marker maps](marker_maps.json.gz) · [Frozen panel names](panels.json.gz)

## 5. Blinding and provenance

The target reader releases the positive overlap list before any bin aggregation or normalization. B has no target view in the official worker. The estimation path has no access to a full B library, hidden expression or other modalities. The evaluation opens the target genes only after the predictions are frozen. The original platform-provided tissue masks, cell segmentations and assay vocabularies are taken as given.

The [poison checks](canaries.json) replace the hidden B entries, including structural zeros, with nonfinite or extreme values. All 85 real and 16 physical simulation replays matched the original graph, fitted weights and predictions bit for bit. All 300 additional gene-program predictions at seed 101 also matched. The [official implementation](https://github.com/JinmiaoChenLab/SpaMosaic/tree/cc1336755de8d1ddd1337b3cd67c9d41a61c2cb4) completed 75 primary fits plus 15 poisoned refits with matching input, state and prediction hashes. **Maximum absolute prediction change was 0.0.**

We reused the existing M2 environment and compatibility edits, verified source hashes, and tested neighbor retrieval before training. The pinned dependencies emitted deprecation notices about TorchScript and Python typing. The [provenance audit](baseline_provenance_audit.json) retains the messages, versions, settings and hashes. The external comparison is limited to the 4,096-site regional task.

[Input manifest](input_manifest.json) · [Runtime settings](protocol.json) · [Operator code](../../src/smfvi_ft/transferability.py) · [Evidence tests](../../tests/test_m5_results.py)
