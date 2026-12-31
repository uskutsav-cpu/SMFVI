# M5b · Predicting hidden genes on registered tissue grids

[Figure 8b](results/figures/fig8b_m5b_registered_superres.pdf) · [Offline explorer](results/SMFVI_GF_Explorer.html#tabM5b) · [720 scores](results/m5b_registered_superres_runs.csv) · [Paired statistics](results/m5b_registered_superres_stats.json) · [Certificate comparison](results/m5b_registered_vs_unregistered_certificate.csv)

**Question.** When the full panel is available in coarse training regions, how much native-scale variation can a partial panel locate elsewhere on the same tissue? We know the native RNA at every scored position. Only the scoring function uses the hidden values. Both platforms share an exact coordinate system. Capture shifts on the coarse side are simulated.

**Answer.** The bridge improved both overall and fine-band correlation over spatial interpolation on all six tissue and bin combinations. It exceeded ridge on E13 embryo and tonsil, and trailed ridge on spleen. Original SMFVI gave the best spatial r, fine r and RMSE in all six. GF gave the lowest H₁ distance in five. No comparison reached a Holm-adjusted 0.05 threshold. The M5 certificate passed both required checks for **0 of 25,200** registered gene–design pairs.

## 1. What the comparison identifies

M5 tested unregistered assays. M5b holds the tissue grid fixed, designates disjoint regions for training and evaluation, and changes the observation scale. No coarse bin contains a test position. This excludes direct access to the hidden sum over a query bin. The task therefore measures transfer to held-out tiles. It cannot identify the causal effect of registration, establish performance between independent platforms or validate anatomical boundaries without annotation.

| Study | GF r | Ridge r | GF − ridge | Operator pass | Both checks | Median bound | Median inverse RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M5 unregistered | 0.252 | 0.330 | −0.078 | 361/375 | 0/18,000 | 0.135 | 0.980 |
| M5b registered 2×2 | 0.413 | 0.370 | +0.043 | 50/90 | 0/12,600 | 0.243 | 1.059 |
| M5b registered 3×3 | 0.394 | 0.280 | +0.114 | 0/90 | 0/12,600 | 0.520 | 1.314 |

The [M5 release](results/m5/REPORT.md) reports spatial r over six specimens using 256 shared genes (official SpaMosaic 0.250). Its 375 designs span five widths. The [contrast CSV](results/m5b_registered_vs_unregistered_certificate.csv) also isolates the 256-gene designs, with 75/75 operator passes and 0/3,600 joint passes. M5b uses equal weights across three tissues and both panel widths. It introduces a different neural readout, gene universe and simulated acquisition process. A positive change relative to ridge in a pooled mean does not establish a phase transition.

### Before training

We apply [M5's count-level certificate](src/smfvi_ft/m5/certificate.py) unmodified. All 180 records are written to [pretraining.json.gz](results/m5b/pretraining.json.gz) before the first training job is submitted. Each record contains the split and count digests, visible and hidden gene IDs, permitted input hash, operator diagnostics and per-gene checks on A. No gate selects training examples, hyperparameters or reported results.

The M5 basis consists of a constant, up to 32 A-derived overlap PCs and their local heat features. It uses log CP10K computed solely on the overlap, separate standardization of A and B, the original graph and a truncated inverse with relative cutoff 0.025. The radius is 1, noise budget 0.05, assumed drift 0 and error tolerance 0.25. For source operator $S$, target operator $T$ and fixed inverse $D$, the conditional bound is

$$
B = \lVert T-TDS\rVert_2 R+\lVert TD\rVert_2 \epsilon + d.
$$

An operator passes when $B\leq0.25$. Independently, the smallest source residual over coefficients of norm at most 1 must be at most 0.05 for each hidden gene. A joint pass would still depend on the assumed target drift. The gene count is $3\times5\times3\times(160+120)=12{,}600$ per factor.

| Study | Minimum source residual | Smallest compatible bound | Median bound / error ratio¹ | Inverse RMSE ≤ 0.25 |
|---|---:|---:|---:|---:|
| M5 unregistered | 0.167 | 0.454 | 0.144 | 0/18,000 |
| M5b 2×2 | 0.366 | 1.116 | 0.215 | 0/12,600 |
| M5b 3×3 | 0.294 | 1.895 | 0.392 | 0/12,600 |

¹ The first table reports one bound per design and one empirical inverse RMSE per gene–design pair. The second table takes the median of their paired ratios. The error is measured **only for the specified M5 linear inverse** after all predictions are frozen. The neural models have no such guarantee. Every source fails the assumed noise budget. These ratios therefore diagnose a mismatch of assumptions. They cannot measure tightness under valid assumptions. Substituting each gene's minimum feasible source noise still yields upper bounds above tolerance in every case. These upper bounds imply no lower bound on observed error.

## 2. Registration and masking

| Section | Native sites | Native pitch | 2×2 / 3×3 pitch | Always hidden |
|---|---:|---:|---:|---|
| GSE263333 Spatial-Mux-seq E13 embryo | 2,133 | 50 µm | 100 / 150 µm | Myh3, Ttn, Col3a1, Col1a2, Col1a1 |
| Spatial-CITE-seq human tonsil | 2,492 | 25 µm | 50 / 75 µm | IGKC, IGHG1, CD74 |
| Spatial-CITE-seq human spleen | 2,494 | 25 µm | 50 / 75 µm | CD74, MS4A1, C1QA, HBA1 |

The [measurement reader](src/smfvi_ft/m5b/data.py) verifies the compact archives against the [M5 input manifest](results/m5/input_manifest.json). It uses only raw RNA, gene IDs and array geometry. The E13 on-tissue selection and [five archived validation splits](results/m2/mux_splits.npz) are unchanged. The two human sections use M2's greedy assignment of 10×10 tiles, with seed 557108. Each spot is a query once per factor, panel and seed. Subtract one from the one-based human indices. All centers are $(i+0.5,j+0.5)\sigma_B$ in micrometres.

1. **Split before aggregation.** Retain source positions more than one native pitch from the query in Chebyshev distance. Remove every coarse cell touching the query. The square bins are half-open and share a physical origin at zero. Sum raw counts in each occupied training bin, retain partial boundary bins and verify exact conservation of each gene's counts.
2. **Fix a source-only panel.** Rank eligible genes by total raw counts on the intersection of training rows admitted at both factors. For E13 restrict to the archived candidate list for that fold. Reserve the named markers first and fill the remaining slots up to 200. Permute the non-marker genes with seeds 101, 202 and 303. The first 40 or 80 constitute the visible overlap. The 160 or 120 remaining genes include every marker. The 120 genes hidden at both widths provide an additional fixed-target comparison.
3. **Check marker choices on A.** Alongside Myh3 use the top four by count among Ttn, Map2, Nes, Col1a1, Col1a2 and Col3a1. For spleen use the top two from each of two candidate sets, CD74/MS4A1/CD79A/IGHM and C1QA/C1QB/HBA1/HBA2. The reader verifies these selections separately on every training split. The sets represent developmental and compartment-associated signals. Their expression alone cannot label germinal centers or red and white pulp boundaries.
4. **Simulate acquisition on A.** For bin $i$ and gene $g$, thin the exact aggregate with a binomial draw of probability $\mathrm{clip}(0.72\,u_g v_i,0.30,0.98)$. Independent log efficiencies and log exposures have mean zero and standard deviations 0.12 and 0.18. Both widths share the same shifted A counts. Gene efficiencies are shared across factors. These are controlled perturbations without platform-specific calibration.
5. **Release only permitted B columns.** The first feature operation is a positive CSR slice of the overlap. The estimator receives coordinates, pitches, A overlap, A responses and B overlap. Any B depth, scaling, graph or projection is computed from those allowed columns. Visible B features may use the whole query fold, making the prediction transductive. The original hidden matrix remains with the evaluator.

**Poisoned refits.** For every design a second raw target replaces every hidden entry, including structural zeros, with $10^6$. We repeat the release, certificate, graphical preprocessing, inverse, all four predictors and neural fitting from the same seed. We require equal fingerprints for the design, sparse graphs, parameters and predictions, along with maximum absolute difference exactly 0.0. Both scales and both masks complete this check within a fold and seed before the scorer reads any hidden target. The saved [evidence](results/m5b/evidence.json.gz) includes both prediction and parameter digests, the exact anchor residual, per-gene scores and landmark IDs.

## 3. Paired estimators

All four methods share the same A labels, the same masked B fold and the same scoring unit. A labels are log1p counts with per-gene mean removed and scale floored at 0.1. No method sees native A responses before aggregation. The [fitting code](src/smfvi_ft/m5b/fit.py) uses the [sparse operations](src/smfvi_ft/smfvi_fast_ops.py) for both scales.

- **Coarse_Only_Nyquist_Baseline** interpolates the 12 nearest A centers with Gaussian weights of bandwidth $\sigma_A$. It uses coordinates alone on B. This baseline measures the resolution of one coarse interpolator. Other interpolators can perform differently.
- **Panel_Ridge** follows M5's nonspatial overlap transformation and up to 32 A PCs, with penalty $0.05n_A$ on the feature Gram matrix. It has no access to spatial features.
- **Original_SMFVI** instantiates the [original Phase 4 model](scripts/phase4_real_multiomics_benchmark.py) with one unanchored neural decoder. It uses focal and diffused overlap features, physical coordinates, exposure and pitch.
- **SMFVI_GF_SuperRes** adds [MultiScaleCrossPanelBridge](src/smfvi_ft/model_smfvi_gf.py) through `SMFVI_GF.registered_superres(overlap_dim, out_dim)`. The original constructor, parameters and aliases remain available. The bridge uses the canonical paired field for its biological component.

Both neural models receive separately standardized log1p overlap features plus log1p overlap depth. They use two exposure views of A, the observed counts at $c=+1$ and a further 70% binomial subsample of the overlap at $c=-1$, with identical A responses. B uses $+1$. No B nuisance parameter is fitted. Training uses 60 full-batch AdamW epochs, learning rate and weight decay 0.003, MSE plus 0.01 times KL, and gradient norm capped at 3. Neither model uses query-based stopping.

### Multiscale bridge

At a site with observed features $m$, connect 12 spatial neighbors with Gaussian weights in physical and feature distance. Use the current pitch for spatial bandwidth and the median squared edge feature difference, floored at $10^{-4}$, for the squared feature bandwidth. Symmetrize before normalizing. The lazy walk $P=0.75I+0.25D^{-1}W$ leaves isolates fixed. On B its only inputs are the native coordinates, pitch and observed features. Each graph has at most $25N$ CSR entries. Diffusion and interpolation allocate no dense site-by-site array.

Let $\bar m$ denote the block average lifted to each member of a $q\times q$ block. The prediction is

$$
\hat y=b(s,\bar m,\overline{Pm},\sigma)+w_{C1}\,h(Pm-\bar m)+c\,w_{C1}\,a(z_{\mathrm{bio}}).
$$

The canonical paired field uses position in millimetres, aperture-averaged 1 mm sine and cosine features, pitch and the two block means. The macro readout includes a linear skip. The fine branch combines a linear map with a zero-intercept tanh network. It vanishes at zero contrast. The support weight is the clipped value of $(r_{\rm support}-0.52)/0.28$, using the ratio of top-five cross-view and within-view mean cosine similarities, with zero weight for nonpositive within-view support. For a fixed biological code and support, the two equally weighted opposite exposures cancel exactly. This C2-NL statement concerns the reference exposures. It does not assert that an empirical tissue average vanishes.

During fitting A plays the finer role relative to a further $q\times q$ parent. The observed A labels give both parent means and child contrasts. Regularized linear initializations use penalty 0.15 times the number of examples. Additional supervised macro and contrast MSE terms each receive weight 0.25. At inference the same head maps native B features into hidden-gene predictions without B labels.

## 4. Scoring and paired inference

The [scorer](src/smfvi_ft/m5b/scoring.py) takes read-only predictions. All 25,200 gene–design pairs varied on the held-out rows and were scored. Predictions are never rescaled on B. Scores are averaged over genes within a design, then over repeated designs with equal weights.

- **Spatial r and RMSE.** Within each hidden gene correlate predicted values with native log1p counts across query positions. A constant prediction receives zero correlation. Compute that gene's RMSE against standardized B log1p counts and then average the roots. Marker r uses the same calculation. `partial_r` removes log overlap depth from both fields. `within_r` subtracts means within the aligned source-pitch blocks. `common_r` restricts r to the common 120 hidden genes.
- **Fine-scale energy and localization.** Form $L=I-S$ on the four-neighbor native lattice with weight 1/4 per step. Missing steps reflect to self. A wave at the axial coarse Nyquist frequency has eigenvalue $\lambda_q=(1-\cos(\pi/q))/2$. Use a degree-48 Jackson-damped Chebyshev approximation on $[\lambda_q,2]$ with zero DC response. This is an axial cutoff convention on a masked two-dimensional grid. With filter $H_q$, report $\rho_{\rm fine}=\lVert H_q\hat Y\rVert_F^2/\lVert H_qY\rVert_F^2$ and the mean within-gene correlation of the two filtered fields. Equal energy does not imply that variation occurs at the right positions.
- **Coupled persistence.** Draw 160 common landmarks round-robin across shuffled 5×5 spatial strata. IDs depend only on position and seed. All models, widths and factors use identical IDs within a tissue, fold and seed. Compute Vietoris–Rips diagrams on joint coordinates $(s/(2\sigma_B),Y/\delta)$, using the median pairwise truth feature distance on those landmarks for $\delta$ in the scorer only. Each prediction uses that same scale. Remove infinite bars and compute W₁ with Euclidean cost and matching to the diagonal. Smaller distances are better. Exact pairwise topology is restricted to the landmark set.
- **Uncertainty.** Average seeds within each spatial fold and average widths there for pooled comparisons. For the three-tissue summary first average folds within each tissue. Resample paired units 20,000 times with seed 20261231 for percentile 95% intervals. Enumerate all sign assignments of average absolute ranks after removing exact zeros for the two-sided Wilcoxon signed-rank test. Apply Holm correction across the three comparators within each group and endpoint. `p_holm_36` additionally covers all 36 width-specific spatial r contrasts. Intervals are descriptive and unadjusted. Spatial training folds overlap and do not provide independent biological replicates.

## 5. Measured results

### Separate overlap widths

Each cell averages 15 runs per method. GF is the bridge. Columns following GF r refer to that model.

| Tissue | Bin | Overlap | Coarse r | Ridge r | Original r | GF r | RMSE | ρ fine | Fine r | H₁ W₁ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E13 embryo | 2×2 | 20% | 0.437 | 0.623 | 0.736 | 0.725 | 0.682 | 0.375 | 0.466 | 3.722 |
| E13 embryo | 2×2 | 40% | 0.437 | 0.652 | 0.741 | 0.717 | 0.693 | 0.424 | 0.444 | 3.633 |
| E13 embryo | 3×3 | 20% | 0.391 | 0.541 | 0.730 | 0.715 | 0.696 | 0.457 | 0.505 | 3.595 |
| E13 embryo | 3×3 | 40% | 0.391 | 0.612 | 0.736 | 0.710 | 0.704 | 0.487 | 0.491 | 3.532 |
| Human tonsil | 2×2 | 20% | 0.061 | 0.319 | 0.480 | 0.422 | 0.921 | 0.235 | 0.251 | 4.477 |
| Human tonsil | 2×2 | 40% | 0.059 | 0.364 | 0.484 | 0.392 | 0.956 | 0.317 | 0.223 | 4.145 |
| Human tonsil | 3×3 | 20% | 0.034 | 0.132 | 0.476 | 0.389 | 0.967 | 0.375 | 0.271 | 4.007 |
| Human tonsil | 3×3 | 40% | 0.033 | 0.194 | 0.482 | 0.363 | 1.006 | 0.484 | 0.241 | 3.613 |
| Human spleen | 2×2 | 20% | 0.033 | 0.120 | 0.180 | 0.120 | 1.053 | 0.165 | 0.066 | 4.627 |
| Human spleen | 2×2 | 40% | 0.034 | 0.141 | 0.185 | 0.100 | 1.133 | 0.318 | 0.055 | 3.729 |
| Human spleen | 3×3 | 20% | 0.035 | 0.089 | 0.160 | 0.099 | 1.095 | 0.235 | 0.058 | 4.281 |
| Human spleen | 3×3 | 40% | 0.034 | 0.111 | 0.162 | 0.087 | 1.173 | 0.451 | 0.051 | 3.307 |

Increasing overlap did not improve the GF mean even when we restricted evaluation to the 120 common targets. With equal tissue weights the common-target r changed from 0.421 to 0.403 at 2×2 and from 0.399 to 0.386 at 3×3. Average energy rose at both scales while fine localization worsened. The change in width also changes the decoder output dimension.

### Pooled markers and topology

Each row averages 30 GF runs. The [offline explorer](results/SMFVI_GF_Explorer.html#tabM5b) displays all 12 marker maps at seed 101, across every scale, width and method. Figure 8b uses 2×2 bins, 40% overlap and the same fixed seed for both genes.

| Tissue | Bin | RMSE | Spatial r | ρ fine | Fine r | H₀ W₁ | H₁ W₁ | Held-out marker r |
|---|---|---:|---:|---:|---:|---:|---:|---|
| E13 embryo | 2×2 | 0.688 | 0.721 | 0.399 | 0.455 | 41.182 | 3.677 | Myh3 0.633, Ttn 0.774, Col3a1 0.794, Col1a2 0.781, Col1a1 0.749 |
| E13 embryo | 3×3 | 0.700 | 0.713 | 0.472 | 0.498 | 39.356 | 3.564 | Myh3 0.608, Ttn 0.736, Col3a1 0.773, Col1a2 0.770, Col1a1 0.732 |
| Human tonsil | 2×2 | 0.938 | 0.407 | 0.276 | 0.237 | 49.185 | 4.311 | IGKC 0.918, IGHG1 0.823, CD74 0.804 |
| Human tonsil | 3×3 | 0.987 | 0.376 | 0.429 | 0.256 | 41.111 | 3.810 | IGKC 0.895, IGHG1 0.792, CD74 0.785 |
| Human spleen | 2×2 | 1.093 | 0.110 | 0.241 | 0.060 | 54.816 | 4.178 | CD74 0.138, MS4A1 0.042, C1QA 0.346, HBA1 0.059 |
| Human spleen | 3×3 | 1.134 | 0.093 | 0.343 | 0.055 | 48.995 | 3.794 | CD74 0.110, MS4A1 0.057, C1QA 0.298, HBA1 0.055 |

### Matched differences in spatial r

The following differences are GF minus comparator with 95% paired fold bootstrap intervals. All 18 tests have raw p = 0.0625, the smallest possible with five nonzero pairs, and Holm p = 0.1875. For the 36 separate-width comparisons Holm p within each group is 0.1875 except spleen 2×2 at 20% versus ridge (1.000). The study-wide Holm p is 1.000 for every one of those 36 comparisons.

| Tissue | Bin | Δr vs coarse | Δr vs ridge | Δr vs Original |
|---|---|---:|---:|---:|
| E13 embryo | 2×2 | +0.284 [+0.227, +0.340] | +0.084 [+0.075, +0.089] | -0.018 [-0.024, -0.012] |
| E13 embryo | 3×3 | +0.322 [+0.260, +0.383] | +0.136 [+0.120, +0.157] | -0.020 [-0.028, -0.013] |
| Human tonsil | 2×2 | +0.347 [+0.299, +0.409] | +0.066 [+0.058, +0.075] | -0.075 [-0.080, -0.071] |
| Human tonsil | 3×3 | +0.342 [+0.277, +0.407] | +0.213 [+0.202, +0.224] | -0.103 [-0.104, -0.102] |
| Human spleen | 2×2 | +0.076 [+0.061, +0.100] | -0.020 [-0.025, -0.016] | -0.072 [-0.082, -0.063] |
| Human spleen | 3×3 | +0.058 [+0.050, +0.072] | -0.008 [-0.012, -0.003] | -0.068 [-0.078, -0.059] |

The next table uses the three tissues as paired units. Differences, estimates, uncertainty and test results for every other endpoint and each marker are in the [statistics JSON](results/m5b_registered_superres_stats.json). `width=0` and `p_ov="both"` indicate pooled widths.

| Bin | Comparator | GF − comparator | 95% interval | Wilcoxon p | Holm p |
|---|---|---:|---:|---:|---:|
| 2×2 | Coarse only | +0.236 | [+0.076, +0.347] | 0.250 | 0.750 |
| 2×2 | Panel ridge | +0.043 | [-0.020, +0.084] | 0.500 | 0.750 |
| 2×2 | Original SMFVI | -0.055 | [-0.075, -0.018] | 0.250 | 0.750 |
| 3×3 | Coarse only | +0.241 | [+0.058, +0.342] | 0.250 | 0.750 |
| 3×3 | Panel ridge | +0.114 | [-0.008, +0.213] | 0.500 | 0.750 |
| 3×3 | Original SMFVI | -0.064 | [-0.103, -0.020] | 0.250 | 0.750 |

### All four methods

After regressing out log overlap depth, the three-tissue mean GF spatial r fell to 0.136 at 2×2 and 0.124 at 3×3. Overlap depth can reflect both tissue composition and capture variation. In spleen, GF 3×3 RMSE exceeded even coarse interpolation. For E13 at 3×3 ridge had the smallest H₁ distance. These observations limit any general claim about super-resolution.

| Tissue | Bin | Method | RMSE | Spatial r | ρ fine | Fine r | H₀ W₁ | H₁ W₁ | Partial r | Within r |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E13 embryo | 2×2 | Coarse only | 1.002 | 0.437 | 0.003 | -0.026 | 64.599 | 5.668 | 0.179 | 0.032 |
| E13 embryo | 2×2 | Panel ridge | 0.765 | 0.637 | 0.406 | 0.374 | 43.530 | 3.832 | 0.060 | 0.414 |
| E13 embryo | 2×2 | Original SMFVI | 0.669 | 0.739 | 0.317 | 0.519 | 48.978 | 4.038 | 0.333 | 0.562 |
| E13 embryo | 2×2 | GF SuperRes | 0.688 | 0.721 | 0.399 | 0.455 | 41.182 | 3.677 | 0.298 | 0.512 |
| E13 embryo | 3×3 | Coarse only | 0.998 | 0.391 | 0.005 | -0.011 | 64.323 | 5.584 | 0.159 | 0.053 |
| E13 embryo | 3×3 | Panel ridge | 0.865 | 0.576 | 0.760 | 0.352 | 33.217 | 3.476 | 0.048 | 0.358 |
| E13 embryo | 3×3 | Original SMFVI | 0.690 | 0.733 | 0.443 | 0.565 | 47.422 | 3.851 | 0.309 | 0.568 |
| E13 embryo | 3×3 | GF SuperRes | 0.700 | 0.713 | 0.472 | 0.498 | 39.356 | 3.564 | 0.284 | 0.506 |
| Human tonsil | 2×2 | Coarse only | 1.488 | 0.060 | 0.004 | 0.024 | 73.606 | 5.814 | 0.020 | 0.019 |
| Human tonsil | 2×2 | Panel ridge | 0.946 | 0.341 | 0.192 | 0.175 | 60.541 | 4.895 | 0.036 | 0.216 |
| Human tonsil | 2×2 | Original SMFVI | 0.868 | 0.482 | 0.149 | 0.327 | 62.473 | 5.006 | 0.100 | 0.376 |
| Human tonsil | 2×2 | GF SuperRes | 0.938 | 0.407 | 0.276 | 0.237 | 49.185 | 4.311 | 0.066 | 0.297 |
| Human tonsil | 3×3 | Coarse only | 1.144 | 0.034 | 0.003 | 0.020 | 74.730 | 5.935 | 0.015 | -0.006 |
| Human tonsil | 3×3 | Panel ridge | 1.027 | 0.163 | 0.215 | 0.083 | 58.688 | 5.068 | 0.013 | 0.104 |
| Human tonsil | 3×3 | Original SMFVI | 0.872 | 0.479 | 0.197 | 0.369 | 61.907 | 4.913 | 0.097 | 0.401 |
| Human tonsil | 3×3 | GF SuperRes | 0.987 | 0.376 | 0.429 | 0.256 | 41.111 | 3.810 | 0.055 | 0.299 |
| Human spleen | 2×2 | Coarse only | 1.107 | 0.033 | 0.002 | -0.004 | 81.228 | 5.427 | 0.016 | 0.005 |
| Human spleen | 2×2 | Panel ridge | 1.002 | 0.130 | 0.086 | 0.072 | 72.979 | 5.080 | 0.046 | 0.089 |
| Human spleen | 2×2 | Original SMFVI | 0.985 | 0.182 | 0.040 | 0.112 | 78.009 | 5.315 | 0.078 | 0.135 |
| Human spleen | 2×2 | GF SuperRes | 1.093 | 0.110 | 0.241 | 0.060 | 54.816 | 4.178 | 0.044 | 0.081 |
| Human spleen | 3×3 | Coarse only | 1.096 | 0.034 | 0.002 | 0.006 | 81.687 | 5.447 | 0.019 | 0.014 |
| Human spleen | 3×3 | Panel ridge | 1.033 | 0.100 | 0.148 | 0.060 | 66.530 | 4.783 | 0.039 | 0.070 |
| Human spleen | 3×3 | Original SMFVI | 1.001 | 0.161 | 0.056 | 0.113 | 76.786 | 5.246 | 0.064 | 0.127 |
| Human spleen | 3×3 | GF SuperRes | 1.134 | 0.093 | 0.343 | 0.055 | 48.995 | 3.794 | 0.032 | 0.070 |

## 6. Reproduction

Use the [M2 shared environment](m2-requirements.txt) and [prepared RNA measurements](M2_PROTOCOL.md). E13 is bundled. For human tonsil and spleen, `M2_INPUT` points to the parent of `humantonsil/` and `humanspleen/`, each containing `metadata.npz` and `rna.npz`. The default is `data/m2_input/`. The numerical run used Python 3.13 on macOS arm64. Library versions and result hashes are in the statistics file. For figure regeneration use ReportLab 4.4.9, Matplotlib's DejaVu Sans fonts and Poppler's `pdftocairo`. The optional browser check uses Node with Playwright and Chromium. Set `CHROME` to a local Chromium executable if needed.

```bash
# Run the synthetic poison check, then the complete experiment
python -W error scripts/m5b_registered_coarsening_superres.py --smoke
python -W error scripts/m5b_registered_coarsening_superres.py

# Recompute summaries from existing receipts, render and check the offline page
python -W error scripts/m5b_registered_coarsening_superres.py --summarize-only
python -W error scripts/m5b_generate_fig8b.py
python -W error scripts/phase5_build_html_explorer.py
node scripts/m5b_check_explorer.cjs

# Check both proof files and the frozen and companion hashes
export ELAN_TOOLCHAIN=leanprover/lean4:v4.15.0
lean -DwarningAsError=true formal/GaugeIdentifiability.lean
lean -DwarningAsError=true formal/IdentifiabilityResolution.lean
shasum -a 256 -c results/m4a/frozen.sha256
shasum -a 256 -c results/m5/SHA256SUMS
shasum -a 256 -c results/m5b/SHA256SUMS
PYTHONPATH=src python -m pytest tests/m5b -q -W error
PYTHONPATH=src M2_REQUIRE_CACHE=1 python -m pytest -q -W error
```

The full suite requires the original [M4a workspaces](M4A_PROTOCOL.md#reproduce) and M2 cache. The [M5b integrity tests](tests/m5b/test_smfvi_ft_integrity.py) live in a separate package because the [198-file freeze](results/m4a/frozen.sha256) includes the original top-level integrity test. This preserves its exact bytes.

The [runner](scripts/m5b_registered_coarsening_superres.py) accepts `--out DIR` for a separate replay and `--measure-only` to stop before aggregation. It spawns four workers with one thread each. Numerical environment limits are set before importing numerical libraries. Model computations use float32 and evaluation uses PyTorch inference mode. M5 certificate and inverse calculations retain their original double precision. Distance indexing, reductions and statistical summaries can also use double precision. The [figure script](scripts/m5b_generate_fig8b.py) accepts `--data DIR --out DIR/figures`. SVG and PDF share drawing geometry at 8 × 10.5 inches. The PNG is 2,400 × 3,150 pixels at 300 dpi.

The [marker archive](results/m5b/marker_maps.npz) uses keys `{tissue}_q{factor}_m{width}_{xy,fold,values}`. The values have axes of position, marker in the statistics file's order, then truth, interpolation, ridge, Original SMFVI and GF. All spots in a displayed field are out of fold. Figure colors clip to ±1.5 for display only. The explorer exports unclipped values, coordinates and fold IDs.
