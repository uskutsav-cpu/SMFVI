# SMFVI-GF and five official multi-omics method families

[Interactive explorer](Explorer.html) · [Protocol](../../M2_PROTOCOL.md) · [Registry](../../baselines_registry.json) · [Verified artifacts](artifact_index.csv)

In the 12 sections excluded from model development, SMFVI-GF had a mean RMSE of **1.0938** and a mean gene-wise spatial correlation of **0.2512**. MISO had the lowest external RMSE (**1.1079**) and the highest external spatial correlation (**0.2018**). GF’s mean RMSE was 0.0142 lower than MISO’s (95% interval for GF minus MISO [-0.0193, -0.0095], Holm-adjusted p = 0.00977). In each of the 12 sections, GF had lower RMSE and higher spatial, within-tile and fine-scale correlations than each of the five external methods under these protocols.

The comparison uses the archived GF run scores and the same spatial partitions. Each section has equal weight. We report reconstruction, integration and interpolation separately because they give the models different information.

## 1. Predicting RNA from measured companion assays

| Method | RMSE ↓ | Spatial r ↑ | Within-tile r ↑ | Fine r ↑ |
| --- | ---: | ---: | ---: | ---: |
| SMFVI-GF | 1.0938 | 0.2512 | 0.2200 | 0.1404 |
| SpaMosaic | 1.1538 | 0.1831 | 0.1523 | 0.1061 |
| SpatialGlue / 3M | 1.1117 | 0.1915 | 0.1558 | 0.0914 |
| MISO | 1.1079 | 0.2018 | 0.1708 | 0.1039 |
| totalVI / MultiVI | 1.7002 | 0.0765 | 0.0731 | 0.0358 |
| MEFISTO | 1.1181 | 0.1434 | 0.1010 | 0.0215 |
| Original SMFVI (local) | 1.0972 | 0.2485 | 0.2197 | 0.1365 |
| Spatial ridge | 1.1089 | 0.2269 | 0.1990 | 0.1294 |

The five external rows use official implementations. SpatialGlue and MISO require a training-only ridge readout. SpaMosaic uses native missing-view transfer and MEFISTO uses masked conditional imputation. For the embryo, SpatialGlue uses three views and MultiVI uses the two histone assays as binary regions. For protein sections, the totalVI row tests the reverse of its documented missing-protein setting. Original SMFVI and spatial ridge are historical controls.

MEFISTO produced a spatially constant profile in 3 of 350 paired fits at the saved precision, all on human spleen. One of these has a matching GF score. All fits count toward RMSE. Descriptive correlation means use available values. Paired correlation tests against MEFISTO use the same 123 runs on both sides, compared with 124 for RMSE. We retained the correlations for one more human spleen fit at seed 17, even though its predicted expression varied by less than one millionth of a log unit across spots. See the [pairwise section estimates](paired_contrast_sections.csv).

### Differences from the strongest external mean on each endpoint

| Metric | Best external mean | GF | External | GF minus external [95% CI] | GF wins | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RMSE ↓ | MISO | 1.0938 | 1.1079 | -0.0142 [-0.0193, -0.0095] | 12/12 | 0.00977 |
| Spatial r ↑ | MISO | 0.2512 | 0.2018 | +0.0494 [+0.0384, +0.0613] | 12/12 | 0.00977 |
| Within-tile r ↑ | MISO | 0.2200 | 0.1708 | +0.0492 [+0.0375, +0.0618] | 12/12 | 0.00977 |
| Fine r ↑ | SpaMosaic | 0.1404 | 0.1061 | +0.0343 [+0.0245, +0.0434] | 12/12 | 0.00977 |

Positive differences favor GF for correlation, and negative differences favor GF for error. Intervals resample sections 10,000 times. The best external mean is selected after scoring. The [full analysis](paired_tests.csv) uses exact two-sided sign flips and adjusts all 20 comparisons together. The intervals are pointwise. Shared study origins and the small number of sections limit population inference.

### What changes with section and seed selection?

| Comparison | RMSE ↓ | Spatial r ↑ | Within-tile r ↑ | Fine r ↑ |
| --- | ---: | ---: | ---: | ---: |
| 12 untouched sections | 1.0938 | 0.2512 | 0.2200 | 0.1404 |
| 2 development sections | 0.9283 | 0.2655 | 0.2204 | 0.1170 |
| 14 sections, descriptive | 1.0701 | 0.2532 | 0.2201 | 0.1371 |
| 12 untouched, seed 17 | 1.1022 | 0.2561 | 0.2284 | 0.1440 |

The matched analysis reproduces M1 weighting. Each protein section contributes five seeds on fold 0 and seed 17 on the other folds. The embryo contributes all 25 keys. A [second analysis](paired_summary.csv) uses seed 17 with equal fold weights. Human tonsil and mouse spleen are the two development sections.

**All five rotations on the 12 untouched sections**

| Method | RMSE ↓ | Spatial r ↑ | Within-tile r ↑ | Fine r ↑ |
| --- | ---: | ---: | ---: | ---: |
| SpaMosaic | 1.1614 | 0.1878 | 0.1611 | 0.1071 |
| SpatialGlue / 3M | 1.1202 | 0.1941 | 0.1644 | 0.0893 |
| MISO | 1.1172 | 0.2044 | 0.1784 | 0.1047 |
| totalVI / MultiVI | 1.7105 | 0.0749 | 0.0799 | 0.0330 |
| MEFISTO | 1.1279 | 0.1469 | 0.1076 | 0.0186 |

The [complete external runs](official_runs.csv) cover five seeds and five folds on all 14 sections. Each seed traverses 25,807 distinct paired spots per method family. Of 1,750 external fits, 710 have matching GF results. The additional fits describe seed sensitivity. They do not create new GF observations. See [matched runs](paired_runs.csv), [section means](paired_sections.csv) and [external scores by seed](official_oof_by_seed.csv).

### How much error comes from expression scale?

Differences in gene means accounted for 90.6% of MultiVI’s mean squared error on the histone section and 48.9% of totalVI’s on protein sections.

| Assay | Method | Mean measured | Mean predicted | Gene bias MSE | Centered MSE | Bias share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Histone | MEFISTO | 0.991 | 0.991 | 0.005 | 0.471 | 1.1% |
| Histone | MISO | 0.991 | 0.996 | 0.008 | 0.456 | 1.7% |
| Histone | MultiVI | 0.991 | 3.243 | 5.146 | 0.533 | 90.6% |
| Histone | SpaMosaic | 0.991 | 1.025 | 0.009 | 0.472 | 1.9% |
| Histone | SpatialGlue 3M | 0.991 | 0.996 | 0.011 | 0.464 | 2.4% |
| Protein | MEFISTO | 1.852 | 1.862 | 0.016 | 1.381 | 1.1% |
| Protein | MISO | 1.852 | 1.858 | 0.013 | 1.355 | 0.9% |
| Protein | SpaMosaic | 1.852 | 1.880 | 0.016 | 1.471 | 1.1% |
| Protein | SpatialGlue | 1.852 | 1.859 | 0.014 | 1.363 | 1.0% |
| Protein | totalVI | 1.852 | 2.711 | 1.346 | 1.404 | 48.9% |

For each gene we split the residual into its mean across held-out spots and the remaining spatial deviations. The two mean squared terms sum to that fit’s squared RMSE. The [calibration table](paired_calibration.csv) averages these terms over all 25 external runs within each section, then gives each section equal weight. The protein rows cover 13 sections and the histone rows cover one embryo. Bias share is the fraction of this average squared error attributable to differences in gene means. We applied no correction to the predictions. These figures describe the tested protocols, including the reverse-direction totalVI query and the histone adaptation of MultiVI.

## 2. Spatial structure

SpaMosaic had a lower coupled H₁ Wasserstein distance than GF in 12 of the 12 untouched sections (mean 6.88 versus 10.49). The two methods retained 44.1% and 21.4% of the measured fine-scale energy, respectively. The distance compares the loop structure of predicted and measured data. It uses the 48 matched runs per method scheduled for this endpoint, three in each of 11 protein sections and 15 in the embryo. Energy uses all 124 matched runs. These [section results](paired_sections.csv) are descriptive and fall outside the 20 primary tests. Greater energy by itself does not establish that variation is in the correct locations.

### E13 embryo

GF had a higher Myh3 correlation than SpaMosaic (0.599 versus 0.477). Across the gene panels, SpaMosaic recovered more of the measured fine-scale energy (65.5% versus 39.5%) and had a lower coupled H₁ distance (5.14 versus 5.70).

| Method | Myh3 r ↑ | Myh3 RMSE ↓ | Fine energy ratio | Coupled H₁ W₁ ↓ |
| --- | ---: | ---: | ---: | ---: |
| SMFVI-GF | 0.599 | 0.763 | 0.395 | 5.70 |
| SpaMosaic | 0.477 | 0.855 | 0.655 | 5.14 |
| SpatialGlue 3M | 0.416 | 0.889 | 0.585 | 5.46 |
| MISO | 0.310 | 0.913 | 0.511 | 5.38 |
| MultiVI | -0.272 | 3.339 | 0.002 | 8.74 |
| MEFISTO | 0.556 | 0.791 | 0.012 | 8.53 |
| Original SMFVI (local) | 0.543 | 0.802 | 0.214 | 6.56 |

The Myh3 columns combine all held-out spots at seed 17. The final two columns use the full training-selected gene panels. Fine energy compares predicted with measured energy, with 1 indicating equal amplitude. The distance uses the fixed Phase 4 endpoint on 15 matched keys. These are descriptive results from one embryo. See [ten marker maps](marker_maps.npz) and [marker-level scores](markers.csv).

## 3. Biological retention in fully observed samples

The C1 version of SMFVI-GF passed on 4/5 DBiT seeds, 3/5 serial osteosarcoma seeds and 0/5 cross-organ seeds. Across organs it retained 100.5% of PCA biology but only 55.9% of marker R².

External methods passing on all five seeds by cohort

- **DBiT** MISO, SpaMosaic, SpatialGlue, totalVI
- **Serial osteosarcoma** SpaMosaic, scVI
- **Human organs** SpatialGlue, totalVI

| Cohort | Method | Biology | Batch | Bio / PCA | Marker R² / PCA | Passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DBiT | SMFVI-GF (C1) | 0.335 | 0.693 | 0.923 | — | 4/5 |
| DBiT | SpaMosaic | 0.396 | 0.578 | 1.089 | — | 5/5 |
| DBiT | SpatialGlue | 0.348 | 0.236 | 0.957 | — | 5/5 |
| DBiT | MISO | 0.352 | 0.501 | 0.968 | — | 5/5 |
| DBiT | totalVI | 0.346 | 0.498 | 0.951 | — | 5/5 |
| DBiT | MEFISTO | 0.275 | 0.106 | 0.757 | — | 0/5 |
| DBiT | PCA | 0.363 | 0.425 | 1.000 | — | 5/5 |
| DBiT | Original SMFVI (local) | 0.345 | 0.652 | 0.950 | — | 5/5 |
| Serial osteosarcoma | SMFVI-GF (C1) | 0.384 | 0.484 | 0.888 | — | 3/5 |
| Serial osteosarcoma | SpaMosaic | 0.428 | 0.460 | 0.991 | — | 5/5 |
| Serial osteosarcoma | SpatialGlue | 0.379 | 0.348 | 0.877 | — | 0/5 |
| Serial osteosarcoma | MISO | 0.388 | 0.509 | 0.899 | — | 2/5 |
| Serial osteosarcoma | scVI | 0.414 | 0.432 | 0.958 | — | 5/5 |
| Serial osteosarcoma | MEFISTO | 0.324 | 0.131 | 0.751 | — | 0/5 |
| Serial osteosarcoma | PCA | 0.432 | 0.396 | 1.000 | — | 5/5 |
| Serial osteosarcoma | Original SMFVI (local) | 0.426 | 0.533 | 0.985 | — | 5/5 |
| Human organs | SMFVI-GF (C1) | 0.392 | 0.370 | 1.005 | 0.559 | 0/5 |
| Human organs | SpaMosaic | 0.333 | 0.407 | 0.853 | 0.920 | 0/5 |
| Human organs | SpatialGlue | 0.374 | 0.140 | 0.959 | 0.970 | 5/5 |
| Human organs | MISO | 0.322 | 0.517 | 0.825 | 0.983 | 0/5 |
| Human organs | totalVI | 0.382 | 0.395 | 0.979 | 0.900 | 5/5 |
| Human organs | MEFISTO | 0.303 | 0.131 | 0.778 | 0.991 | 0/5 |
| Human organs | PCA | 0.390 | 0.245 | 1.000 | 1.000 | 5/5 |
| Human organs | Original SMFVI (local) | 0.348 | 0.256 | 0.892 | 0.949 | 1/5 |

Each pass requires at least 90% of PCA biology and, across human organs, at least 85% of PCA marker R². Higher batch mixing can coexist with failure of that test. Biology is a surrogate-label score. The serial osteosarcoma experiment splits one RNA assay into two panels for two-view methods. These fits use separate fully observed inputs. [All seed-level scores](integration_runs.csv) retain the individual scIB-style components.

### What changes under the M1 overlap rule?

M1 also varied the regularization setting with estimated support overlap. Both moderate settings on serial osteosarcoma passed all five seeds, with biology retention between 101.0% and 103.1%. The zero-penalty cross-organ setting retained 92.8% of marker R², but retained 88.8% of biology and passed on 1/5 seeds. These are historical sensitivity results. The main comparison uses the same C1 variant throughout.

| Cohort | Overlap | M1 setting | Biology | Batch | Bio / PCA | Marker R² / PCA | Passes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DBiT | 0.361 | C1 | 0.335 | 0.693 | 0.923 | — | 4/5 |
| Serial osteosarcoma | 0.707 | λ = 0.015 | 0.445 | 0.581 | 1.031 | — | 5/5 |
| Serial osteosarcoma | 0.707 | λ = 0.04 | 0.437 | 0.642 | 1.010 | — | 5/5 |
| Human organs | 0.147 | λ = 0 | 0.347 | 0.294 | 0.888 | 0.928 | 1/5 |

The [archived operating points](integration_m1_policy.csv) follow the cutoffs in the M1 manuscript. Both endpoints of the moderate penalty range are shown to avoid choosing a setting by its M2 performance.

## 4. Spatial interpolation in 25 osteosarcoma sections

Contiguous RMSE was 0.3309 for GF and 0.3342 for MEFISTO GP, the best external method on RMSE (GF lower in 13/18 donors, Holm-adjusted p = 0.0221). Tile RMSE was 0.3144 for GF and 0.3106 for MEFISTO GP, the best external method on RMSE (GF lower in 2/18 donors, Holm-adjusted p = 0.00252).

| Method | Contiguous RMSE | Spatial r | n for r | Tile RMSE | Spatial r | n for r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF (48 slides) | 0.3309 | 0.0448 | 18 | 0.3144 | 0.1127 | 18 |
| scVI + IDW8 | 0.5320 | 0.0322 | 18 | 0.5030 | 0.0796 | 18 |
| MEFISTO GP | 0.3342 | 0.0305 | 18 | 0.3106 | 0.1174 | 18 |
| Support IDW8 | 0.3469 | 0.0344 | 18 | 0.3252 | 0.0945 | 18 |
| Support ridge | 0.8142 | 0.0223 | 18 | 0.3179 | 0.1059 | 18 |
| Support mean | 0.3356 | — | 0 | 0.3217 | — | 0 |

The frozen GF spatial correlations were 0.04476 and 0.11270. Relative to the original manuscript’s common reference r = 0.00436, these are 10.3× and 25.8×. That historical denominator is shared across protocols. The paired tests below use the protocol-specific external results.

MEFISTO produced spatially constant predictions in 10 of 125 contiguous and 5 of 125 tile runs. RMSE includes all of them. Their within-gene correlations are undefined. The descriptive means use all defined values. Each correlation contrast restricts both methods to the same section and seed pairs before averaging by donor.

| Holdout | External fit | Metric | Matched runs | GF minus fit [95% CI] | GF wins | Holm p |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Contiguous | scVI + IDW8 | RMSE ↓ | 125 | -0.2010 [-0.2189, -0.1837] | 18/18 | 6.1e-05 |
| Contiguous | MEFISTO GP | RMSE ↓ | 125 | -0.0033 [-0.0058, -0.0012] | 13/18 | 0.0221 |
| Contiguous | scVI + IDW8 | Spatial r ↑ | 125 | +0.0125 [+0.0020, +0.0238] | 14/18 | 0.116 |
| Contiguous | MEFISTO GP | Spatial r ↑ | 115 | +0.0145 [-0.0033, +0.0322] | 12/18 | 0.272 |
| Tile | scVI + IDW8 | RMSE ↓ | 125 | -0.1886 [-0.2058, -0.1711] | 18/18 | 6.1e-05 |
| Tile | MEFISTO GP | RMSE ↓ | 125 | +0.0038 [+0.0019, +0.0059] | 2/18 | 0.00252 |
| Tile | scVI + IDW8 | Spatial r ↑ | 125 | +0.0331 [+0.0202, +0.0471] | 16/18 | 0.00032 |
| Tile | MEFISTO GP | Spatial r ↑ | 120 | -0.0036 [-0.0110, +0.0052] | 6/18 | 0.414 |

The study averages five seeds within each section, then sections within each of 18 donors. The two protocols test missing locations in known tissues. The GF reference had additional training slides. scVI uses section-specific inverse-square interpolation from eight neighbors after fitting pooled support. MEFISTO uses native GP factor interpolation in each section. Support IDW8 reports what the same neighbor rule achieves directly on the observed support values. [Patient contrasts](patient_tests.csv) have their own Holm correction. See the [paired donor values](patient_paired_donors.csv), [unrestricted donor means](patient_donors.csv) and [section scores](patient_sections.csv).

## 5. Reproducibility

- [70 paired partitions](paired_splits.csv) and [50 patient partitions](patient_splits.csv) passed independent checks. Replacing excluded RNA and associated library totals left the model input hashes unchanged. The largest paired target discrepancy against the archive was 4.8e-07.
- [Nine smoke tests](smoke_receipts.json) cover eight official model classes and the separate GP prediction path. A [fresh second installation](smoke_repeat.csv) reproduced all nine numeric payloads byte for byte. The ledger contains 2,085 fitted artifacts. All 1,470 neural checkpoints were restored. The largest absolute difference in latent coordinates was 4.8e-07. The scoring audit checks deterministic expression readouts and preserves the saved Monte Carlo predictions.
- The first Annoy build on Apple Silicon returned only one neighbor for requests of ten. That invalidated both graph construction and imputation in SpaMosaic. We excluded those files, rebuilt Annoy from its official source with conservative compiler settings and reran all 365 SpaMosaic fits. The final runs passed ten-neighbor retrieval and distance checks. Every paired SpaMosaic prediction varies by location.
- [Reference hashes](reference_hashes.json) identify the frozen scores and available maps. Full-panel GF predictions for arbitrary genes were unavailable. The external cache retains query IDs, panel names, millimeter coordinates, predictions, latent vectors and numeric inference parameters.

## Figures

**[Figure M2A](../figures/m2_reconstruction.svg) · RNA reconstruction in the 12 untouched sections.** Rows show matched section averages. Positive differences favor GF. The RMSE axis uses an inverse hyperbolic sine scale to show small and large differences together. Filled dots pass Holm correction across 20 tests.

**[Figure M2B](../figures/m2_marker_maps.svg) · Out-of-fold RNA in the E13 embryo.** Each gene shares a color scale across measurements and five external fits plus GF. Correlations use all 2,133 seed-17 query spots, before any display clipping.

**[Figure M2C](../figures/m2_integration.svg) · Biological retention and batch mixing.** Each point summarizes five independent fits. Biology and batch scores are shown separately. The cross-organ guard also requires marker retention.

**[Figure M2D](../figures/m2_patients.svg) · Within-patient spatial holdouts.** Rows summarize 18 donors. Points show each donor’s error difference. The reference uses 48 additional slides, scVI pools section support, and MEFISTO fits each section separately.
