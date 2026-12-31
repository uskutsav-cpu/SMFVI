# Phase 0 Forensic Audit: Root-Cause Diagnosis of the 0.004–0.013 Patient Spatial Correlation

**Target Cohort:** GSE293065 Osteosarcoma Visium FFPE Atlas (25 eligible sections, 18 patient groups, frozen 512-gene vocabulary `SHA256=88d2576a...6394d4`, contiguous 70/15/15 x-coordinate split) + 5 locally verified fixed development validation slides (`cytassist_ovarian`, `visium_lymphoma`, `visiumhd_lung`, `xenium_colorectal`, `xeniumMT_ovarian`).  
**Audited Checkpoints:** Frozen `MODEL_CURATED_68` (`seed_101`, `seed_202`, `seed_303`), verified against official confirmatory tables (`CONFIRMATORY_PATIENT.csv`, `CONFIRMATORY_MODELS.csv`, `CONFIRMATORY_SECTION.csv`) for `MODEL_CURATED_68`, `NAIVE_POOL_258_STANDARD`, and `PLATFORM_BALANCED_258`.  
**Reproducibility Script:** [`scripts/phase0_forensic_audit.py`](scripts/phase0_forensic_audit.py) | **Compact Cache:** [`data/gse293065_compact/manifest.json`](data/gse293065_compact/manifest.json) | **Figures:** [`results/phase0/fig_phase0_forensic_decomposition.png`](results/phase0/fig_phase0_forensic_decomposition.png), [`results/phase0/fig_phase0_spatial_heatmaps.png`](results/phase0/fig_phase0_spatial_heatmaps.png).

---

## Executive Diagnosis

The near-zero within-gene spatial correlation (`0.00436` curated, `0.00778` naive-258, `0.01379` balanced-258) is **not** a minor optimization shortcoming—it is a **total, 20,000× within-section spatial variance collapse** caused by four coupled structural and mathematical defects in `FullSMFVI30` and its evaluation pipeline:

1. **Complete Collapse of the Neural Spatial Coordinate Field (20,000× Variance Collapse):** Across all 25 osteosarcoma sections, frozen `MODEL_CURATED_68` outputs a within-section spatial variance of **`5.55 × 10⁻⁶`** versus true variance **`0.11253`** (**`0.0049%`** of ground-truth spatial variance; median gene-wise variance ratio = **`2.22 × 10⁻⁵`**). On the 5 development validation slides, the variance ratio is likewise **`6 × 10⁻⁶` to `9 × 10⁻⁴`**. Replacing every section's spatial prediction by a flat per-gene constant changes RMSE by `< 0.00003` (`0.460799 -> 0.460821`).
2. **99.7% of Remaining Microscopic Spatial Variation Originates from the Technical Nuisance Branch, NOT the Spatial Field:** Freezing all `(x, y)` coordinates to a constant point (`coords_frozen_nuisance_only`) preserves **`99.7%`** of predicted spatial variance (`5.54 × 10⁻⁶`), yields an identical 18-patient RMSE (`0.460799` to 6 decimal places), and reproduces the exact `r = 0.0036` and `Moran I = 0.923`. Conversely, holding nuisance constant (`nuisance_const_support`) collapses predicted variance by another **1,300×** to **`4.3 × 10⁻⁹`** (`0.1%` of predicted variance) while *improving* RMSE (`0.4608 -> 0.4580`). The neural field `InductiveContextField(coords, context)`—which drops Fourier positional encoding whenever `context_dim > 0` and trains across 62–258 rotationally unaligned slides without support expression conditioning (`zero_shot_target_expression_support = 0`, `unknown_slide = 0`)—converges to a spatially flat mean. The tiny smooth coordinate wave seen when zooming 50× (`Moran I ≈ 0.92–0.97`) is almost entirely an artifact of the 4-frequency Fourier Ridge library-size nuisance predictor (`_fit_nuisance_predictor`).
3. **Unanchored Continuous Gauge Drift Explains the `0.461 -> 0.770 -> 0.567` Heterogeneous Scaling Paradox:** Because all three arms (`curated`, `naive`, `balanced`) suffer complete spatial collapse (`gene_pearson ≈ 0.004–0.014`, `Moran |diff| ≈ 0.760` identically across all three!), **none of the `+0.30920` RMSE degradation under naive expansion or `-0.20276` partial recovery under platform balancing comes from spatial localization**. Instead, orthogonal three-way MSE decomposition proves that **48.7% of total MSE (`0.1163 / 0.2387`)** is pure gene-mean offset error (`23.8%` global gene-mean bias + `25.0%` per-section mean shift), while `51.3%` (`0.1224`) is 100% unexplained within-section spatial variance. Because `FullSMFVI30` lacks a zero-mean gauge anchor separating slide/platform embeddings from the biological decoder intercept (`unknown_slide` maps to an unanchored zero vector), flooding minibatches with 196 non-Visium profiles drifts the shared decoder intercept (`MAE: 0.280 -> 0.528`, `RMSE: 0.461 -> 0.770`) and creates massive seed-to-seed gauge instability (`PLATFORM_BALANCED_258` jumps from `0.453` on seed 101 to `0.785` on seed 303 with identical `r = 0.018`).
4. **Pipeline Coordinate-Normalization Extrapolation Bug:** During training (`prepare_full30_data`), coordinates are min-max normalized using the *whole slide* (`x ∈ [0, 1]`, with evaluation `x ∈ [0.81, 1.00]`). During confirmatory evaluation (`generate_gse293065_confirmatory_predictions.py`), coordinates are normalized using *support spots only* (`x < 70th` percentile), pushing evaluation `x` out-of-distribution to **`[1.208, 1.509]`**. Fixing this alone (`whole_slide_coord_norm`) restores in-distribution coordinates, increases predicted variance `2.5×`, and slightly lowers RMSE (`0.4608 -> 0.4602`), confirming it is a real pipeline defect—though secondary to the zero-shot spatial collapse and unanchored mean gauge.

---

## 1. Exact Reproduction Verification (GSE293065, 25 Sections / 18 Patients)

Running the frozen `MODEL_CURATED_68` checkpoints (seeds 101, 202, 303) through our compact 512-gene GSE293065 cache (`57/62` locally available training slides for the Ridge nuisance fit; exact `split_hash = f136787a...15a76`):

| Metric (18-Patient Macro Mean, 3 Seeds) | Recomputed (`phase0_forensic_audit.py`) | Official `CONFIRMATORY_MODELS.csv` | Discrepancy |
|---|---:|---:|---:|
| Patient-macro RMSE | `0.460799` | `0.461031` | `-0.000232` |
| Flattened Pearson $r$ (gene means + space) | `0.504306` | `0.503939` | `+0.000367` |
| Within-gene spatial Pearson $r$ | `0.003760` | `0.004361` | `-0.000601` |
| Top-32 HVG Moran's $I$ Abs Error | `0.752139` | `0.760245` | `-0.008106` |
| Spatial preservation (corr of Moran's $I$) | `-0.012326` | `-0.020767` | `+0.008441` |

*Note:* The tiny `~0.0002` difference arises solely because 5 of 62 curated training slides (`cytassist_breast`, `visiumhd_{colorectal,lymphoma,ovarian}`, `xenium5K_colorectal`) had their `counts.npz` on the detached external SSD while retaining `arrays.npz` + `metadata.json` locally; all model weights, `context_mean/std`, splits, and all 25 GSE293065 patient sections are 100% exact.

---

## 2. Three-Way Orthogonal MSE Decomposition

For the 501 genes observed across all 25 GSE293065 sections, the Pythagorean decomposition of total squared error is exact (`< 1e-10` residual):
$$\mathrm{MSE}_{\text{total}} = \underbrace{\frac{1}{G}\sum_g (\hat{\bar{\mu}}_g - \bar{\mu}_g)^2}_{\text{Global Gene-Mean Bias}} + \underbrace{\frac{1}{KG}\sum_{k,g}\!\big[(\hat{\mu}_{kg} - \hat{\bar{\mu}}_g) - (\mu_{kg} - \bar{\mu}_g)\big]^2}_{\text{Per-Section Mean Shift}} + \underbrace{\frac{1}{NKG}\sum_{k,i,g}\!\big[(\hat{x}_{kig} - \hat{\mu}_{kg}) - (x_{kig} - \mu_{kg})\big]^2}_{\text{Within-Section Spatial Pattern}}.$$

| Seed | Global Gene Bias | Per-Section Mean Shift | Within-Section Spatial | Total MSE | Global % | Section Shift % | Spatial % |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | `0.056615` | `0.057326` | `0.122444` | `0.236385` | `23.95%` | `24.25%` | `51.80%` |
| 202 | `0.048279` | `0.058019` | `0.122503` | `0.228801` | `21.10%` | `25.36%` | `53.54%` |
| 303 | `0.065274` | `0.063375` | `0.122360` | `0.251009` | `26.00%` | `25.25%` | `48.75%` |
| **Mean** | **`0.056723`** | **`0.059573`** | **`0.122436`** | **`0.238732`** | **`23.76%`** | **`24.95%`** | **`51.29%`** |

Because `flattened_pearson` pools across all genes and spots, capturing the between-gene abundance hierarchy (`gene_mean_pearson ≈ 0.72` across genes) yields a misleadingly comfortable `flattened_pearson = 0.504` even while **within-gene spatial pattern error equals 100.0% of the true within-section variance**.

---

## 3. Zero-Retraining Causal Diagnostic Ablations (18-Patient Macro Means)

| Condition | Hypothesis Tested | RMSE | Flat-Pred RMSE | Mean Var Ratio $\frac{\mathrm{Var}(\hat{x})}{\mathrm{Var}(x)}$ | Median Var Ratio | Within-Gene $r$ | $I_{\text{true}}$ | $I_{\text{pred}}$ | $|I_{\text{pred}} - I_{\text{true}}|$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_exact` | Official confirmatory baseline | `0.4608` | `0.4608` | `4.94 × 10⁻⁵` | `2.22 × 10⁻⁵` | `+0.0038` | `0.171` | `0.923` | `0.752` |
| `whole_slide_coord_norm` | (b) Fix `[1.21, 1.51]` coord extrap bug | `0.4602` | `0.4602` | `1.25 × 10⁻⁴` | `5.88 × 10⁻⁵` | `+0.0047` | `0.171` | `0.941` | `0.770` |
| `coords_frozen_nuisance_only` | (d) Freeze coords, keep Ridge nuisance | `0.4608` | `0.4608` | `4.92 × 10⁻⁵` | `2.22 × 10⁻⁵` | `+0.0036` | `0.171` | `0.923` | `0.752` |
| `nuisance_const_support` | (c) Coords only, freeze nuisance | `0.4580` | `0.4580` | `3.86 × 10⁻⁸` | `2.74 × 10⁻⁸` | `+0.0049` | `0.171` | `0.963` | `0.793` |
| `nuisance_none` | Neutral zero nuisance override | `0.4729` | `0.4729` | `7.23 × 10⁻⁸` | `5.74 × 10⁻⁸` | `+0.0029` | `0.171` | `0.961` | `0.791` |
| `nuisance_oracle_lib` | Upper bound: true eval library size | `0.4557` | `0.4576` | `4.74 × 10⁻³` | `2.56 × 10⁻³` | `+0.0520` | `0.171` | `0.500` | `0.372` |
| `both_frozen_constant` | Pure constant baseline | `0.4580` | `0.4580` | `5.58 × 10⁻¹⁷` | `2.24 × 10⁻¹⁷` | `-0.0016` | `0.171` | NaN | NaN |
| `ref_support_gene_mean` | Legitimate 70% support mean (no leak) | **`0.3356`** | `0.3356` | `0` | `0` | NaN | `0.171` | NaN | NaN |
| `ref_support_spatial_idw8` | Legitimate 70% support IDW-8 (no leak) | `0.3469` | `0.3371` | `1.20 × 10⁻¹` | `6.22 × 10⁻²` | `+0.0349` | `0.171` | `0.825` | `0.656` |

### Key Causal Takeaways Guiding Phases 1–4
1. **Why `FullSMFVI30` fails spatially:** Zero-shot coordinate prediction across unaligned tissues with no support molecular context forces the spatial prior to collapse to a spatially constant mean (`VarRatio = 3.86 × 10⁻⁸`), while the unanchored slide/platform intercept drifts catastrophically when heterogeneous platforms are added (`0.461 -> 0.770 -> 0.567`).
2. **Why `nuisance_none` degrades RMSE (`0.4580 -> 0.4729`):** Setting the technical pathway to zero without a zero-mean gauge anchor incurs an immediate `+0.0149` intercept-shift penalty—precisely the continuous gauge non-identifiability mechanism formalized in Phase 1.
3. **Why contiguous 70/15/15 x-extrapolation vs. in-tissue spatial imputation must be analyzed together:** On the official contiguous 70/15/15 x-strip holdout, an unobserved 15%-wide vertical gap separates support from evaluation, capping pure spatial IDW-8 extrapolation at `r = +0.035` (`RMSE = 0.347`) while support anchoring cuts RMSE from `0.461` to `0.336`. In Phase 4, `SMFVI-GF` will be rigorously evaluated on **both** (i) the exact official 18-patient / 25-section contiguous split (inverting negative scaling into positive multi-platform scaling while lifting spatial recovery) and (ii) within-tissue held-out tile benchmarks (GSE293065 tiles, GSE263333 Spatial-Mux-seq, and all 13 paired Spatial-CITE-seq / DBiT-seq sections).
