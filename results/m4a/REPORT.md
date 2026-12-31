# M4a · Coupled diffusion, C1 preservation and reconstruction

[Protocol and API](../../M4A_PROTOCOL.md) · [Offline explorer](../SMFVI_GF_Explorer.html#tabM4a) · [Figure 10 PDF](../figures/fig10_m4a_sparse_scaling.pdf) · [Vector SVG](../figures/fig10_m4a_sparse_scaling.svg)

![Figure 10. Scaling, dense accuracy and cross-organ preservation](../figures/fig10_m4a_sparse_scaling.png)

## Sparse diffusion through 100,000 spots

**2.603 s** for graph construction plus heat at 100,000 spots, including **1.292 s** for heat alone. The median normalized graph and degrees occupied **24.16 MiB**. The five-stage process used **493.5 MiB** peak RSS, including Python, Torch and inputs. Each median uses five fresh single-thread processes on Apple M1.

| Spots | Entries | Graph MiB | Heat s | Build + heat s | Build + heat Q1–Q3 s | Five stages s | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 21,036 | 0.25 | 0.0115 | 0.0237 | 0.0224–0.0269 | 0.155 | 242.1 |
| 2,500 | 51,644 | 0.62 | 0.0321 | 0.0638 | 0.0610–0.0689 | 0.385 | 257.9 |
| 5,000 | 102,348 | 1.23 | 0.0594 | 0.1278 | 0.1121–0.1380 | 0.718 | 272.4 |
| 10,000 | 203,346 | 2.44 | 0.1287 | 0.2536 | 0.2519–0.2644 | 1.491 | 285.5 |
| 25,000 | 505,328 | 6.07 | 0.3570 | 0.6665 | 0.6470–0.7223 | 3.772 | 371.0 |
| 50,000 | 1,007,548 | 12.10 | 0.6669 | 1.2928 | 1.2638–1.2932 | 7.253 | 431.0 |
| 75,000 | 1,509,238 | 18.13 | 0.9427 | 1.9489 | 1.9235–1.9632 | 10.780 | 429.2 |
| 100,000 | 2,010,716 | 24.16 | 1.2916 | 2.6034 | 2.4925–2.6332 | 14.152 | 493.5 |

These eight sizes use 20 neighbors on fixed-density synthetic grids. At 100,000 spots the middle half of peak RSS measurements spanned 484.1–512.8 MiB. The median process peak after warm-up and input generation was 285.5 MiB. Each column summarizes the same five runs separately. RSS depends on host load and memory compression. The graph column counts allocated CSR and degree buffers directly.

### Varying the neighborhood at 25,000 spots

| Neighbors | Entries | Graph MiB | Heat s | Build + heat s | Five stages s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5 | 134,700 | 1.83 | 0.1690 | 0.3036 | 1.477 |
| 10 | 261,840 | 3.28 | 0.2201 | 0.4078 | 2.199 |
| 20 | 505,328 | 6.07 | 0.3570 | 0.6665 | 3.772 |
| 40 | 1,027,150 | 12.04 | 0.5744 | 1.2208 | 6.465 |

The 20-neighbor row is shared with the first table. The two sweeps cover 11 distinct settings and 55 fresh processes. Every operation uses all spots.

### How close is scaling to linear?

| Response | N exponent | Range by seed | Linear R² vs N | k exponent | Linear R² vs k |
| --- | ---: | ---: | ---: | ---: | ---: |
| Graph bytes | 0.991 | 0.991–0.991 | 1.0000 | 0.905 | 0.9998 |
| Heat wall time | 1.023 | 0.981–1.039 | 0.9987 | 0.599 | 0.9977 |
| Heat CPU time | 1.022 | 0.982–1.033 | 0.9992 | 0.589 | 0.9991 |
| Build + heat wall time | 1.016 | 0.982–1.033 | 0.9999 | 0.673 | 0.9985 |
| Build + heat CPU time | 1.011 | 0.983–1.030 | 0.9995 | 0.669 | 0.9969 |
| Five-stage wall time | 0.984 | 0.973–0.994 | 0.9997 | 0.717 | 0.9988 |

The polynomial uses one sparse multiplication per degree. For fixed channel count and degree the filter work and graph storage scale as O(Nk). The exponents are log–log slopes fitted to the medians. The range shows the smallest and largest N exponent from five separate fits, one per seed. Each linear R² comes from a separate regression with an intercept using all eight size medians or all four neighborhood medians. A high linear R² alone cannot establish an asymptotic runtime bound. Spatial tree construction, cache effects and shared-host load also affect observed time.

The five stages cover neighbor search and graph construction, degree-24 heat on 24 channels at time 2, a fixed-weight GF forward pass on every row, a nine-time trace estimate and a four-channel gradient check. This measures the spatial operator and inference. Training, exact multi-batch support search and persistent homology lie outside these timings.

The separate `expm_multiply` check covered all 55 runs. At 100,000 spots the largest absolute error against the independent matrix exponential was **1.55e-15** and the largest relative Frobenius error was **3.61e-16**. The largest signal-adjoint error was 1.11e-15. Validation follows the five-stage memory and time measurements.

[Run log](scaling_runs.csv) · [Medians and quartiles](scaling_summary.csv) · [All regressions](scaling_fits.csv) · [Return estimates](scaling_returns.csv) · [Environment](environment.json)

## Numerical agreement and its limits

Five small graphs at six diffusion times provided 30 independent dense comparisons, including real E13 histone features. The worst degree-32 float64 absolute heat error was **1.69e-14** and the largest relative Frobenius error was **4.03e-15**. The maximum random-walk heat error was 1.82e-14, the signal gradient error 7.77e-15 and the directed one-step error 8.88e-16. The largest float32 decoder discrepancy was 0.

**An independent walk at 100,000 spots** rebuilt the weights and normalized the graph by row. Across the same six times on the seed 7 grid, the largest degree-32 heat difference from its matrix exponential was 2.11e-15. The degree-weighted channel means changed by at most 4.16e-17. The public float32 expert differed from the float64 reference by at most 1.02e-07. This check used all 24 channels outside the timing sweep.

**Spectral dimension is an estimate on large graphs.** The table reports maximum absolute differences across the five graphs and nine times. The first column of errors checks the recurrence against direct evaluation of the same polynomial. The other errors compare with the original dense eigenscores.

| ρ | Trace recurrence | Polynomial return | Polynomial Dₛ | 32-probe Dₛ |
| --- | ---: | ---: | ---: | ---: |
| 0.5 | 9.37e-17 | 9.37e-17 | 1.11e-14 | 0.428 |
| 0.8 | 1.53e-16 | 2.55e-05 | 0.000385 | 0.372 |

With ρ = 0.5, the integer powers are polynomials. With ρ = 0.8, clipping adds truncation error. The 32-probe calculation introduces sampling noise, particularly for small graphs. The exact small-graph path preserves the earlier scores. The strict heat tolerance does not apply to stochastic trace estimates.

[Dense comparisons](equivalence.csv) · [100,000-spot walk](full_heat.csv) · [Convergence by degree](convergence.csv) · [Spectral decomposition of error](spectral_accuracy.csv)

## Four-organ preservation

**The archived C1 latent passed 0/5 joint checks. The new canonical readout passed 5/5.** The original latent exceeded the shared biology threshold but lost too much marker information. On the same 1,400 spots from tonsil, spleen, thymus and skin, each seed had to retain at least 90% of the unintegrated PCA biology score and 85% of its organ marker R².

| 16-dimensional embedding | Biology | Marker R² | Pass | Batch | iLISI | ARI | NMI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Canonical GF** | 103.15% | 94.91% | 5/5 | 0.268 | 0.000 | 0.107 | 0.227 |
| M1 C1 latent | 100.47% | 55.85% | 0/5 | 0.370 | 0.184 | 0.156 | 0.270 |
| Global HSIC 0.35 | 69.29% | 2.27% | 0/5 | 0.857 | 0.798 | 0.017 | 0.043 |

The first two rows use the **same fitted encoder** with the M1 hidden width of 96 and the original protein panel for estimating overlap. At mean overlap 0.147, the new readout combines its latent with centered, variance-matched measured protein PCs, scales that block by the unsupported fraction and projects back to 16 dimensions. It uses neither marker identities nor the six-cluster evaluation labels. The raw output remains available as `.latent`. Global batch HSIC requires `c1_guardrail=False`.

**Preservation came with less mixing.** Organ-neighbor purity reached 99.40%. iLISI fell to zero, and ARI and NMI both fell relative to the original latent. The old latent's high ARI and NMI belong to that historical representation.

### Does the readout alone explain the result?

| 16-dimensional embedding | Biology | Marker R² | Pass | Batch | iLISI | ARI | NMI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Public API defaults | 103.95% | 94.49% | 5/5 | 0.297 | 0.000 | 0.099 | 0.229 |
| Global HSIC + readout | 87.15% | 95.18% | 0/5 | 0.510 | 0.000 | 0.032 | 0.088 |
| Protein PCA alone | 106.81% | 94.44% | 5/5 | 0.310 | 0.000 | 0.117 | 0.249 |

The public constructor uses the compressed protein view for its support estimate and a hidden width of 64. The same readout on the global-HSIC latent restored marker retention but missed the biology threshold. Simple protein PCA also passed both thresholds. The readout was designed after observing the marker failure on these data. This comparison measures preservation on a known cohort with RNA observed during fitting. It cannot establish a unique advantage, cell-type accuracy or transfer to new organs.

### Same-tissue preservation

Both settings enable C1. The two replicate cohorts use only the 90% biology requirement. The first pair of columns keeps the M1 settings. The last pair uses the public constructor without optional overrides.

| Cohort | M1 settings · biology | Passes | API defaults · biology | Passes |
| --- | ---: | ---: | ---: | ---: |
| DBiT embryo | 100.35% | 5/5 | 99.61% | 5/5 |
| Serial osteosarcoma | 91.93% | 4/5 | 91.40% | 4/5 |

With the M1 settings, seed 17 on the serial sections retained 87.74%, below the 90% requirement.

[Per-seed scores](integration_runs.csv) · [Cohort means](integration_summary.csv) · [Three controls](integration_controls.csv) · [Original four-organ scores](../m1/scib_cross_organ_guardrail.csv)

## Untouched 12-section reconstruction

The single-section recipe has no batch alignment pairs. Its directed one-step expert now uses CSR. **142/142** prediction arrays matched an independent refit of the pre-M4a Git revision byte for byte. The maximum score difference between these two implementations was 3e-14 across all ten endpoints. Excluded-RNA replacement left the training tensors unchanged on 70/70 folds covering 25,807 out-of-fold spots.

**Historical CSV discrepancy.** Both implementations differ from the archived scores on E13 fold 3 across five seeds. The largest absolute difference was 4.37e-06 on a primary endpoint and 0.000131 across all ten endpoints. The archived metadata does not establish the cause. All five keys remain in the analysis. Every primary mean on the 12-section split is within 10⁻⁷ of the archive. The historical files are unchanged.

The [archived seed 17 marker maps](../phase4/gse263333/gse263333_marker_maps.npz) also permit a spotwise comparison. All 2,133 coordinates and 8,532 observed values for Ttn, Myh3, Map2 and Nes matched. Of the corresponding predictions, 1,460 differed, all in fold 3. The largest absolute change was 0.000769. The lowest correlation between the old and new predictions within a gene and fold was 0.99999997.

| Primary endpoint | GF | Best external family | External | GF section wins |
| --- | ---: | ---: | ---: | ---: |
| RMSE ↓ | 1.0938 | MISO | 1.1079 | 12/12 |
| Spatial r ↑ | 0.2512 | MISO | 0.2018 | 12/12 |
| Within-tile r ↑ | 0.2200 | MISO | 0.1708 | 12/12 |
| Fine r ↑ | 0.1404 | SpaMosaic | 0.1061 | 12/12 |

**20/20** primary comparisons favored GF at Holm-adjusted **p = 0.009765625**. Each test uses 12 equally weighted sections, with folds and seeds averaged within section. The five external families come from the frozen M2 fits. Correlation contrasts with MEFISTO use 123 defined pairs, all other primary contrasts 124. These are replays of the same section split.

### Fixed Laplacian ablation

**The penalty improved H₁ distance and slightly increased fine r, but worsened RMSE.** The default weight remains zero. The other 142 fits changed only the training loss by adding 0.02 times a sparse Laplacian amplitude penalty. Changes below are intervention minus default. Intervals are descriptive percentiles from 10,000 section bootstrap resamples. The two development sections are excluded.

| Endpoint | Default | + Laplacian | Change | 95% interval | Keys |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMSE ↓ | 1.093778 | 1.096523 | +0.002746 | [+0.001791, +0.003733] | 124 |
| Spatial r ↑ | 0.251165 | 0.248933 | -0.002233 | [-0.003608, -0.000479] | 124 |
| Within-tile r ↑ | 0.220000 | 0.217296 | -0.002704 | [-0.004073, -0.001002] | 124 |
| Fine r ↑ | 0.140418 | 0.142131 | +0.001713 | [-0.000085, +0.003482] | 124 |
| H₁ distance ↓ | 10.489840 | 9.820608 | -0.669232 | [-1.174851, -0.294381] | 48 |
| Fine energy ratio | 0.213522 | 0.256119 | +0.042596 | [+0.036007, +0.049821] | 124 |

H₁ distance decreased on 12/12 sections. RMSE worsened on 11/12, and the interval for fine r includes zero. Restricting reconstruction to the **same 48 keys** scored for H₁ gave an RMSE change of +0.002367 and a fine-r change of +0.002463. The original H₁ mask uses at most 180 spots per evaluation. This loss targets high-frequency amplitude and provides no guarantee about loop structure.

**Two M2 counterresults remain.** SpaMosaic had smaller coupled H₁ distance on all 12 sections (6.88 versus 10.49 for default GF). For within-slide patient tile interpolation, MEFISTO achieved RMSE 0.3106 versus 0.3144 for GF. Contiguous holdouts favored GF (0.3309 versus 0.3342). The patient results use the original M2 comparison across 18 donor groups and a separate atlas model.

[Fold checks](paired_folds.csv) · [Historical refits](reference_runs.csv) · [Fit scores](paired_runs.csv) · [Section means](paired_sections.csv) · [Cohort means](paired_summary.csv) · [Replay errors](replay_errors.csv) · [20 paired tests](paired_tests.csv) · [Ablation contrasts](laplacian_contrasts.csv) · [Patient results](../m2/patient_summary.csv)

## Release lineage

The unified base `fb74571` already contains M1, M2 (`c394c91`) and M3 (`077c38e`). The supplied M2 patch applied to its M1 base reconstructed the exact M2 tree. The [198-file manifest](frozen.sha256) preserves the earlier results, all earlier figures, data, tests, adapters and the Lean file. M2 contributes the [2,085 official fits](../m2/artifact_index.csv), 70 paired and 50 patient input checks. The original [M3 Figure 7](../figures/fig7_m3_field_blind_spot_audit.pdf) and Nicheformer records remain unchanged.
