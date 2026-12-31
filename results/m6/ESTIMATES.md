# M6 estimate appendix

[Study findings](REPORT.md) · [Analysis plan](../../M6_PROTOCOL.md) · [Figure 9](../figures/fig9_m6_osteosarcoma.pdf) · [Reproduction](../../M6_REPRODUCE.md)

The primary hypothesis is the univariate continuous SMFVI-GF survival association in TARGET-OS. All other clinical tests are secondary. Holm correction is applied separately within each cohort, endpoint and specification, excluding the primary test. A small P value for one score alone does not establish a difference from another. The linked tables preserve full precision.

All eight scores met the coverage requirement in both external cohorts.

## GSE293065 spatial recovery

The unit of inference is a patient. Each section contributes its mean over runs. Section means are averaged within each patient. The reference is SMFVI-GF (GF). W/T/L counts its higher, tied and lower patient correlations. Differences use paired patient resampling for the intervals and an exact sign-flip test for P. Ties allow absolute differences up to 10⁻¹².

| Method | Pearson r [95% CI] | GF − method [95% CI] | W/T/L | Exact P | Holm P |
| --- | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | 0.1600 [0.1231, 0.1973] | Reference | — | — | — |
| SpaMosaic | 0.2017 [0.1791, 0.2256] | -0.0417 [-0.0703, -0.0157] | 6/0/12 | 0.0050 | 0.0200 |
| MEFISTO | 0.1759 [0.1560, 0.1982] | -0.0159 [-0.0452, +0.0104] | 10/0/8 | 0.3455 | 0.3455 |
| scVI | 0.2016 [0.1767, 0.2269] | -0.0416 [-0.0743, -0.0101] | 7/0/11 | 0.0228 | 0.0683 |
| MISO | 0.1812 [0.1541, 0.2090] | -0.0212 [-0.0456, +0.0001] | 9/0/9 | 0.0995 | 0.1990 |
| PCA | 0.2155 [0.1923, 0.2402] | -0.0555 [-0.0833, -0.0302] | 0/0/18 | 7.63e-06 | 3.81e-05 |

Relative RMSE uses the training-fold mean as reference. Moran error is the mean absolute difference in gene-wise spatial autocorrelation. Depth HSIC measures dependence on the library proxy. Neighbor agreement and area coverage describe the local partitions. H₀ and H₁ are bottleneck distances between the withheld and predicted expression maps on the same landmarks of the largest physical component. Seed ARI is pairwise adjusted Rand agreement between partitions from different runs. PCA is deterministic.

| Method | Relative RMSE | Moran error | Depth HSIC | Agreement | Coverage | H₀ | H₁ | Seed ARI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | 0.953 | 0.363 | 0.088 | 78.9% | 92.8% | 5.112 | 2.611 | 0.542 |
| SpaMosaic | 0.941 | 0.528 | 0.311 | 89.6% | 98.6% | 5.051 | 2.615 | 0.818 |
| MEFISTO | 0.953 | 0.836 | 0.300 | 89.6% | 97.9% | 5.161 | 2.614 | 0.996 |
| scVI | 0.937 | 0.421 | 0.738 | 71.7% | 88.0% | 5.047 | 2.613 | 0.679 |
| MISO | 1.027 | 0.225 | 0.177 | 86.9% | 96.7% | 4.475 | 2.617 | 0.522 |
| PCA | 0.934 | 0.367 | 0.384 | 84.5% | 96.1% | 4.637 | 2.617 | — |

[Per-run denominators](readout_runs.csv) · [Section diagnostics](spatial_sections.csv) · [Patient scores](readout_patients.csv) · [Summary](readout_summary.csv)

## Site contrast

The full randomization distribution has 3,360 assignments. The maximum absolute change controls over six states within each method. Holm columns separately cover the six method-level maxima and the six leave-one-patient-out (LOPO) AUC tests.

| Method | Largest shift | Δ, pp | Max P | Max Holm P | LOPO AUC | AUC P | AUC Holm P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | S4 | +14.4 | 0.3265 | 0.3265 | 0.9375 | 0.0030 | 0.0179 |
| SpaMosaic | S3 | -26.4 | 0.0366 | 0.1098 | 0.8500 | 0.0455 | 0.1366 |
| MEFISTO | S5 | -24.5 | 0.0405 | 0.1098 | 0.8125 | 0.0804 | 0.1607 |
| scVI | S3 | -21.2 | 0.0205 | 0.0821 | 0.8875 | 0.0244 | 0.0976 |
| MISO | S2 | +31.8 | 0.0101 | 0.0506 | 0.7625 | 0.1461 | 0.1607 |
| PCA | S1 | -34.0 | 0.0027 | 0.0161 | 0.9250 | 0.0155 | 0.0774 |

S1–S6 are method-specific. Values are mean fractions of all eligible spots, including unclassified spots in the denominator. Parentheses count patients with a nonzero fraction, among eight primary and ten pulmonary patient-site observations. Δ is lung minus primary in percentage points. The last column gives the five highest standardized center coordinates. These labels do not establish cell types.

| State | Primary | Lung | Δ, pp | Raw P | Max P | Leading genes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF S1 | 25.3% (8) | 15.4% (10) | -9.9 | 0.2771 | 0.6940 | MS4A6A, FCGR3A, CXCR4, IRF8, CD163 |
| SMFVI-GF S2 | 0.2% (1) | 0.0% (0) | -0.2 | 0.4000 | 1.0000 | PICALM, RAC1, TRAC, ATP1A1, PTPN1 |
| SMFVI-GF S3 | 55.0% (8) | 43.4% (10) | -11.6 | 0.3702 | 0.5357 | PTN, SOD1, APP, PCOLCE, SRPX |
| SMFVI-GF S4 | 0.0% (0) | 14.4% (7) | +14.4 | 0.0179 | 0.3265 | MAL2, GPRC5A, TCIM, SFTA2, INMT |
| SMFVI-GF S5 | 12.2% (7) | 11.5% (7) | -0.8 | 0.9548 | 1.0000 | MAMDC2, BAMBI, UFC1, COL5A2, CCDC78 |
| SMFVI-GF S6 | 0.0% (0) | 9.3% (5) | +9.3 | 0.0583 | 0.7640 | NONO, COL5A2, PCOLCE, PRKDC, SOD1 |
| SpaMosaic S1 | 0.0% (0) | 1.3% (1) | +1.3 | 1.0000 | 1.0000 | PRG4, DPT, DST, RTN4, MAP4 |
| SpaMosaic S2 | 0.6% (3) | 19.5% (7) | +19.0 | 0.0131 | 0.1539 | COL5A2, PCOLCE, PTN, SOD1, PRKDC |
| SpaMosaic S3 | 71.5% (8) | 45.0% (10) | -26.4 | 0.0366 | 0.0366 | UFC1, ATP1A1, BAMBI, DPT, VDAC1 |
| SpaMosaic S4 | 1.6% (1) | 3.2% (3) | +1.6 | 0.5952 | 0.9991 | CXCL9, CD3D, CCL19, PTPRC, CD3E |
| SpaMosaic S5 | 24.7% (8) | 13.8% (10) | -10.9 | 0.1473 | 0.5714 | COL4A2, FCGR3A, CD14, MS4A6A, PDGFRB |
| SpaMosaic S6 | 0.0% (0) | 16.0% (7) | +16.0 | 0.0167 | 0.2521 | TCIM, MAL2, GPRC5A, INMT, RTKN2 |
| MEFISTO S1 | 0.0% (0) | 6.3% (4) | +6.3 | 0.1167 | 0.9756 | NONO, COL5A2, PRKDC, SNRNP200, PCOLCE |
| MEFISTO S2 | 20.1% (7) | 5.2% (6) | -14.9 | 0.0408 | 0.3042 | MS4A6A, FCGR3A, CD163, LY86, AIF1 |
| MEFISTO S3 | 2.3% (4) | 8.9% (5) | +6.6 | 0.7512 | 0.9604 | ACTA2, XBP1, CTSK, ANPEP, MAMDC2 |
| MEFISTO S4 | 13.5% (7) | 24.2% (8) | +10.6 | 0.1679 | 0.5967 | PCOLCE, PTN, DPEP1, FKBP11, BAMBI |
| MEFISTO S5 | 61.2% (8) | 36.8% (9) | -24.5 | 0.0405 | 0.0405 | CBX3, DDX3X, ATP1A1, HSPD1, ARF1 |
| MEFISTO S6 | 0.0% (0) | 18.0% (7) | +18.0 | 0.0202 | 0.1598 | TCIM, GPRC5A, MAL2, INMT, CD55 |
| scVI S1 | 1.1% (1) | 0.0% (0) | -1.1 | 0.5000 | 1.0000 | AQP9, ELF5, CLECL1, BMPR1B, SLAMF1 |
| scVI S2 | 19.9% (8) | 14.5% (10) | -5.4 | 0.3446 | 0.8524 | FCGR3A, PDGFRB, COL4A2, CAVIN1, SH3BP5 |
| scVI S3 | 63.1% (8) | 41.9% (10) | -21.2 | 0.0205 | 0.0205 | CTSK, BAMBI, COL5A2, PCOLCE, DPT |
| scVI S4 | 2.2% (2) | 1.7% (4) | -0.5 | 0.8524 | 1.0000 | CXCL9, PTPRC, CCL5, MS4A6A, LY86 |
| scVI S5 | 0.2% (1) | 15.5% (8) | +15.3 | 0.0131 | 0.1339 | COL5A2, PTN, PCOLCE, OGN, NONO |
| scVI S6 | 0.0% (0) | 16.1% (7) | +16.1 | 0.0202 | 0.0964 | TCIM, GPRC5A, RTKN2, INMT, CXCL2 |
| MISO S1 | 22.1% (7) | 5.8% (8) | -16.3 | 0.0265 | 0.3429 | CD163, CD14, CXCR4, MS4A6A, LY86 |
| MISO S2 | 0.0% (0) | 31.8% (8) | +31.8 | 0.0042 | 0.0101 | PCOLCE, PTN, COL5A2, SOD1, NONO |
| MISO S3 | 55.7% (8) | 31.6% (10) | -24.1 | 0.0494 | 0.0717 | CBX3, ARF1, HSPD1, ATP1A1, VDAC1 |
| MISO S4 | 0.0% (0) | 3.2% (2) | +3.2 | 0.7333 | 1.0000 | GNLY, MCEMP1, TSPAN8, TMEM100, CFLAR |
| MISO S5 | 18.2% (8) | 9.1% (8) | -9.1 | 0.3688 | 0.8560 | MAMDC2, CTSK, XBP1, PDGFRA, BAMBI |
| MISO S6 | 0.0% (0) | 15.4% (6) | +15.4 | 0.0708 | 0.4077 | TCIM, GPRC5A, MAL2, CAV1, MLPH |
| PCA S1 | 70.0% (8) | 36.0% (10) | -34.0 | 0.0027 | 0.0027 | DDX3X, PDGFRB, AHR, ARF1, C5orf46 |
| PCA S2 | 0.0% (0) | 10.3% (4) | +10.3 | 0.1000 | 0.5818 | NONO, COL5A2, PCOLCE, PRKDC, SOD1 |
| PCA S3 | 0.2% (1) | 0.0% (0) | -0.2 | 0.4000 | 1.0000 | TRAC, PICALM, RAC1, IGF1, PTPN1 |
| PCA S4 | 0.0% (0) | 18.3% (7) | +18.3 | 0.0167 | 0.1568 | MCEMP1, TCIM, RTKN2, INMT, GPRC5A |
| PCA S5 | 24.6% (8) | 30.5% (10) | +5.9 | 0.4134 | 0.8670 | PCOLCE, CTSK, BAMBI, DPEP1, PTN |
| PCA S6 | 1.8% (2) | 1.3% (3) | -0.4 | 0.7000 | 1.0000 | CXCL9, IRF8, CCL5, CD3D, CD3E |

[Section fractions](section_fractions.csv) · [Patient-site scores](patient_site.csv) · [Paired patient changes and state support](state_support.csv) · [State centers](centers.csv) · [Patient holdouts](discovery_folds.json) · [Site tests](site_tests.csv)

### Sensitivity to the graph correction

Only the canonical graph contributes to external scores. Before the lock, the shared heat operator changed from clipping node degrees at 10⁻¹² to isolating only degree-zero nodes. The two versions operate on identical embeddings. Tiny counts spots with degree strictly positive and at most 10⁻¹². Changed counts sections with different patch assignments. State ARI compares all spot labels, including unclassified spots, without matching class numbers. Shared signed genes retain the same direction in both sets of 24 markers.

| Method | Tiny | Changed | State ARI | Shared signed genes | Prior AUC | Prior AUC P | Prior AUC Holm P | Current AUC | Prior max P | Prior max Holm P | Current max P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | 34 | 11/25 | 0.349 | 11/24 | 0.8125 | 0.0720 | 0.1988 | 0.9375 | 0.0101 | 0.0506 | 0.3265 |
| SpaMosaic | 6 | 4/25 | 0.994 | 22/24 | 0.8625 | 0.0360 | 0.1801 | 0.8500 | 0.0414 | 0.1241 | 0.0366 |
| MEFISTO | 49 | 14/25 | 0.825 | 16/24 | 0.8250 | 0.0497 | 0.1988 | 0.8125 | 0.2804 | 0.2804 | 0.0405 |
| scVI | 6 | 3/25 | 0.478 | 10/24 | 0.8625 | 0.0557 | 0.1988 | 0.8875 | 0.0036 | 0.0214 | 0.0205 |
| MISO | 76 | 17/25 | 0.349 | 10/24 | 0.7500 | 0.1417 | 0.1988 | 0.7625 | 0.1351 | 0.2702 | 0.0101 |
| PCA | 26 | 13/25 | 0.660 | 11/24 | 0.9125 | 0.0235 | 0.1411 | 0.9250 | 0.0277 | 0.1107 | 0.0027 |

[Comparison](graph_sensitivity.csv) · [Section-level changes](graph_sections.csv) · [Retired discovery-only vectors](retired_graph_weights.json)

## Locked weights and assay coverage

Positive loadings increase the score. Negative loadings decrease it. The six spatial scores and the non-spatial pseudobulk contrast each contain 12 genes per arm with 0.5 absolute weight per arm. The separate proliferation control assigns +0.125 to each of eight genes. Fold counts show retention with the original sign when leaving out each of 14 patients. There was no stability-based reselection.

### SMFVI-GF

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAMDC2 | +0.06025 | 11/14 | VCAN | -0.05359 | 10/14 |
| MCEMP1 | +0.04892 | 3/14 | APP | -0.05166 | 7/14 |
| CTNND1 | +0.04333 | 6/14 | CTSK | -0.04477 | 4/14 |
| MAL2 | +0.04261 | 6/14 | SRPX | -0.04412 | 7/14 |
| RND1 | +0.04147 | 11/14 | PCOLCE | -0.04360 | 3/14 |
| TCIM | +0.04086 | 3/14 | PDPN | -0.04298 | 5/14 |
| TMC5 | +0.03806 | 5/14 | CD99 | -0.04087 | 4/14 |
| CD44 | +0.03769 | 0/14 | PTN | -0.03925 | 1/14 |
| IL3RA | +0.03753 | 2/14 | FBLN1 | -0.03889 | 7/14 |
| KCNK3 | +0.03724 | 1/14 | COL5A2 | -0.03555 | 1/14 |
| CD34 | +0.03608 | 3/14 | FGFBP2 | -0.03258 | 5/14 |
| DMBT1 | +0.03597 | 2/14 | VDAC1 | -0.03213 | 2/14 |

### SpaMosaic

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| SRSF2 | +0.05406 | 12/14 | SRPX | -0.06127 | 11/14 |
| CTNNB1 | +0.05401 | 11/14 | PCOLCE | -0.04754 | 4/14 |
| LENG8 | +0.04695 | 10/14 | VCAN | -0.04611 | 13/14 |
| ERG | +0.04092 | 5/14 | IFNGR2 | -0.04458 | 12/14 |
| RND1 | +0.04062 | 12/14 | CCL19 | -0.04289 | 9/14 |
| MCEMP1 | +0.04036 | 6/14 | VDAC1 | -0.03889 | 0/14 |
| IL1RL1 | +0.03921 | 8/14 | COL5A2 | -0.03813 | 5/14 |
| SH3BP5 | +0.03770 | 1/14 | FGFBP2 | -0.03768 | 0/14 |
| CTNND1 | +0.03754 | 7/14 | PDPN | -0.03696 | 2/14 |
| RTN4 | +0.03726 | 6/14 | ANPEP | -0.03660 | 7/14 |
| FOXP1 | +0.03574 | 1/14 | IFNAR1 | -0.03468 | 5/14 |
| MAMDC2 | +0.03562 | 12/14 | CTSK | -0.03466 | 5/14 |

### MEFISTO

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAMDC2 | +0.07562 | 11/14 | CXCL9 | -0.05172 | 9/14 |
| LYVE1 | +0.04434 | 11/14 | IFI16 | -0.04692 | 7/14 |
| GPC3 | +0.04160 | 4/14 | TREM2 | -0.04250 | 1/14 |
| EPCAM | +0.04115 | 2/14 | MS4A6A | -0.04174 | 1/14 |
| TMC5 | +0.04087 | 4/14 | POSTN | -0.04165 | 8/14 |
| IL1RL1 | +0.03801 | 5/14 | CD14 | -0.04123 | 0/14 |
| SDC4 | +0.03693 | 3/14 | PDGFRB | -0.04045 | 5/14 |
| TCIM | +0.03692 | 5/14 | TRAC | -0.04024 | 8/14 |
| CD55 | +0.03638 | 3/14 | IFNGR2 | -0.04007 | 9/14 |
| LENG8 | +0.03615 | 12/14 | AEBP1 | -0.03978 | 3/14 |
| CTNND1 | +0.03610 | 10/14 | CCL19 | -0.03783 | 11/14 |
| MYLK | +0.03593 | 0/14 | LGMN | -0.03588 | 0/14 |

### scVI

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| RND1 | +0.04914 | 6/14 | CTSK | -0.04817 | 4/14 |
| SH3BP5 | +0.04703 | 2/14 | DPEP1 | -0.04817 | 10/14 |
| CD44 | +0.04447 | 4/14 | PCOLCE | -0.04598 | 11/14 |
| CD34 | +0.04254 | 3/14 | VCAN | -0.04344 | 12/14 |
| MCEMP1 | +0.04234 | 14/14 | CCL19 | -0.04327 | 3/14 |
| ERG | +0.04122 | 1/14 | COL5A2 | -0.04214 | 8/14 |
| IL3RA | +0.04119 | 6/14 | IFNGR2 | -0.04087 | 6/14 |
| LENG8 | +0.04045 | 9/14 | FGFBP2 | -0.03914 | 10/14 |
| SRSF2 | +0.03854 | 4/14 | ANPEP | -0.03862 | 4/14 |
| CAVIN1 | +0.03844 | 3/14 | SRPX | -0.03798 | 13/14 |
| FOXP1 | +0.03803 | 1/14 | TIMP4 | -0.03683 | 6/14 |
| CSF3 | +0.03660 | 2/14 | GNS | -0.03540 | 2/14 |

### MISO

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| CTNNB1 | +0.06101 | 10/14 | CCL19 | -0.05798 | 6/14 |
| SRSF2 | +0.05560 | 6/14 | FBLN1 | -0.05361 | 7/14 |
| MAMDC2 | +0.05182 | 14/14 | VCAN | -0.04680 | 10/14 |
| SNRNP200 | +0.04946 | 11/14 | TRAC | -0.04426 | 5/14 |
| TFRC | +0.04365 | 7/14 | C7 | -0.04094 | 2/14 |
| MAP4 | +0.04117 | 3/14 | SRPX | -0.03904 | 11/14 |
| DST | +0.03696 | 2/14 | GLIPR1 | -0.03772 | 4/14 |
| PRG4 | +0.03623 | 6/14 | IKZF1 | -0.03721 | 2/14 |
| GTF2I | +0.03444 | 3/14 | PTPRC | -0.03629 | 3/14 |
| KCNMA1 | +0.03044 | 1/14 | PDGFRB | -0.03615 | 5/14 |
| SMARCC1 | +0.02983 | 0/14 | CRISPLD2 | -0.03502 | 0/14 |
| MCEMP1 | +0.02939 | 11/14 | IRF8 | -0.03498 | 2/14 |

### PCA

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAMDC2 | +0.06712 | 13/14 | APP | -0.04923 | 7/14 |
| MCEMP1 | +0.06010 | 10/14 | FBLN1 | -0.04537 | 9/14 |
| LENG8 | +0.05155 | 13/14 | SRPX | -0.04512 | 10/14 |
| PRG4 | +0.04089 | 6/14 | VCAN | -0.04434 | 12/14 |
| TCIM | +0.03856 | 4/14 | IFI16 | -0.04361 | 5/14 |
| IL1RL1 | +0.03839 | 7/14 | CD99 | -0.04147 | 2/14 |
| TFRC | +0.03638 | 2/14 | PDPN | -0.03953 | 10/14 |
| SNCA | +0.03514 | 1/14 | PDGFRB | -0.03927 | 3/14 |
| TMC5 | +0.03456 | 2/14 | AEBP1 | -0.03916 | 3/14 |
| EDN1 | +0.03342 | 1/14 | PTN | -0.03815 | 2/14 |
| CTNND1 | +0.03215 | 7/14 | C5orf46 | -0.03788 | 5/14 |
| CD55 | +0.03174 | 3/14 | IFNGR2 | -0.03688 | 5/14 |

### Pseudobulk

| Positive | Weight | Folds | Negative | Weight | Folds |
| --- | ---: | ---: | ---: | ---: | ---: |
| MUC1 | +0.04586 | — | SNRNP200 | -0.05871 | — |
| C7 | +0.04317 | — | RTN4 | -0.05258 | — |
| MLPH | +0.04259 | — | VCAN | -0.04530 | — |
| CD55 | +0.04230 | — | SNAI1 | -0.04475 | — |
| GPRC5A | +0.04191 | — | ILF3 | -0.04470 | — |
| ST6GAL1 | +0.04135 | — | HSPA8 | -0.04088 | — |
| FGL2 | +0.04116 | — | CTNNB1 | -0.03986 | — |
| KRT7 | +0.04066 | — | RABL6 | -0.03539 | — |
| TMC5 | +0.04048 | — | DPT | -0.03507 | — |
| KIF5B | +0.04034 | — | SOD1 | -0.03502 | — |
| INMT | +0.04012 | — | ANXA2 | -0.03431 | — |
| ECSCR | +0.04006 | — | GTF2I | -0.03344 | — |

### Proliferation

CCNB2, CDK1, CENPF, MCM7, MKI67, PCNA, TOP2A, UBE2C.

### Exact symbol matches

Mass is the sum of absolute weights retained. The least covered arm is reported as a fraction of its locked gene count. Exact decile is the fraction of all control slots that matched the requested expression decile.

| Cohort | Score | Matched | Mass | Least covered arm | Pool | Exact decile | Missing |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TARGET-OS | SMFVI-GF | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | SpaMosaic | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | MEFISTO | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | scVI | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | MISO | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | PCA | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | Pseudobulk | 24/24 | 100.0% | 100.0% | 399 | 100.0% | None |
| TARGET-OS | Proliferation | 8/8 | 100.0% | 100.0% | 399 | 100.0% | None |
| GSE21257 | SMFVI-GF | 21/24 | 87.3% | 83.3% | 350 | 100.0% | FGFBP2, TCIM, VCAN |
| GSE21257 | SpaMosaic | 21/24 | 86.2% | 83.3% | 350 | 100.0% | FGFBP2, SRSF2, VCAN |
| GSE21257 | MEFISTO | 20/24 | 83.7% | 75.0% | 350 | 100.0% | EPCAM, LYVE1, TCIM, TRAC |
| GSE21257 | scVI | 20/24 | 84.0% | 83.3% | 350 | 100.0% | CAVIN1, FGFBP2, SRSF2, VCAN |
| GSE21257 | MISO | 19/24 | 76.7% | 75.0% | 350 | 100.0% | IKZF1, SNRNP200, SRSF2, TRAC, VCAN |
| GSE21257 | PCA | 21/24 | 87.9% | 83.3% | 350 | 100.0% | C5orf46, TCIM, VCAN |
| GSE21257 | Pseudobulk | 20/24 | 82.1% | 75.0% | 350 | 100.0% | ECSCR, RABL6, SNRNP200, VCAN |
| GSE21257 | Proliferation | 7/8 | 87.5% | 87.5% | 350 | 100.0% | CDK1 |

[Full-precision weights and hashes](../m6_locked_signatures.json) · [Stability](marker_stability.csv) · [Coverage, match quality and seeds](coverage.csv)

## TARGET-OS overall survival

Each row includes the score and the listed adjustment. HR is the mortality hazard ratio per one cohort standard deviation of the continuous score. C is apparent Harrell concordance for the fitted model. Fixed C uses the signed score without reorienting it. PH reports the score-specific and global proportional hazards test P values. Model sizes reflect complete cases. A dash in the primary Holm column indicates the one primary test.

Metastasis means presentation at diagnosis. Site distinguishes axial from appendicular tumors.

| Score | Adjustment | N | Deaths | HR [95% CI] | Wald P | Holm P | C | Fixed C | PH P | Global PH P | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | Score alone | 86 | 29 | 1.172 [0.813, 1.687] | 0.3951 | — | 0.540 | 0.540 | 0.3945 | 0.3945 | ok |
| SMFVI-GF | Age + sex | 86 | 29 | 1.107 [0.757, 1.619] | 0.6010 | 1.0000 | 0.580 | 0.540 | 0.4102 | 0.3961 | ok |
| SMFVI-GF | Age + sex + metastasis | 85 | 29 | 1.337 [0.914, 1.956] | 0.1342 | 0.6709 | 0.743 | 0.539 | 0.7701 | 0.0894 | ok |
| SMFVI-GF | Age + sex + metastasis + site | 85 | 29 | 1.494 [1.004, 2.225] | 0.0479 | 0.2395 | 0.762 | 0.539 | 0.5597 | 0.1283 | ok |
| SMFVI-GF | Proliferation | 86 | 29 | 1.161 [0.806, 1.672] | 0.4226 | 1.0000 | 0.571 | 0.540 | 0.3715 | 0.6664 | ok |
| SpaMosaic | Score alone | 86 | 29 | 1.041 [0.745, 1.454] | 0.8157 | 1.0000 | 0.542 | 0.542 | 0.4562 | 0.4562 | ok |
| SpaMosaic | Age + sex | 86 | 29 | 1.005 [0.710, 1.421] | 0.9787 | 1.0000 | 0.564 | 0.542 | 0.4250 | 0.3924 | ok |
| SpaMosaic | Age + sex + metastasis | 85 | 29 | 1.017 [0.716, 1.445] | 0.9244 | 1.0000 | 0.730 | 0.541 | 0.5385 | 0.0678 | ok |
| SpaMosaic | Age + sex + metastasis + site | 85 | 29 | 1.051 [0.726, 1.522] | 0.7912 | 1.0000 | 0.755 | 0.541 | 0.3815 | 0.0841 | ok |
| SpaMosaic | Proliferation | 86 | 29 | 0.994 [0.691, 1.429] | 0.9741 | 1.0000 | 0.532 | 0.542 | 0.4481 | 0.7020 | ok |
| MEFISTO | Score alone | 86 | 29 | 1.720 [1.186, 2.493] | 0.0042 | 0.0297 | 0.666 | 0.666 | 0.1945 | 0.1945 | ok |
| MEFISTO | Age + sex | 86 | 29 | 1.698 [1.187, 2.429] | 0.0037 | 0.0299 | 0.678 | 0.666 | 0.1982 | 0.2367 | ok |
| MEFISTO | Age + sex + metastasis | 85 | 29 | 1.654 [1.148, 2.384] | 0.0070 | 0.0488 | 0.775 | 0.663 | 0.4425 | 0.1017 | ok |
| MEFISTO | Age + sex + metastasis + site | 85 | 29 | 1.706 [1.170, 2.489] | 0.0055 | 0.0388 | 0.789 | 0.663 | 0.3759 | 0.1019 | ok |
| MEFISTO | Proliferation | 86 | 29 | 1.774 [1.181, 2.665] | 0.0057 | 0.0400 | 0.666 | 0.666 | 0.2053 | 0.3905 | ok |
| scVI | Score alone | 86 | 29 | 0.984 [0.696, 1.392] | 0.9282 | 1.0000 | 0.500 | 0.500 | 0.6915 | 0.6915 | ok |
| scVI | Age + sex | 86 | 29 | 0.938 [0.652, 1.351] | 0.7316 | 1.0000 | 0.576 | 0.500 | 0.6263 | 0.4456 | ok |
| scVI | Age + sex + metastasis | 85 | 29 | 0.908 [0.621, 1.328] | 0.6195 | 1.0000 | 0.741 | 0.500 | 0.7730 | 0.0790 | ok |
| scVI | Age + sex + metastasis + site | 85 | 29 | 0.912 [0.617, 1.347] | 0.6423 | 1.0000 | 0.753 | 0.500 | 0.6650 | 0.1061 | ok |
| scVI | Proliferation | 86 | 29 | 0.943 [0.656, 1.356] | 0.7524 | 1.0000 | 0.523 | 0.500 | 0.6479 | 0.8745 | ok |
| MISO | Score alone | 86 | 29 | 1.525 [1.127, 2.064] | 0.0063 | 0.0378 | 0.677 | 0.677 | 0.3022 | 0.3022 | ok |
| MISO | Age + sex | 86 | 29 | 1.538 [1.129, 2.095] | 0.0064 | 0.0445 | 0.708 | 0.677 | 0.2922 | 0.2810 | ok |
| MISO | Age + sex + metastasis | 85 | 29 | 1.659 [1.183, 2.327] | 0.0033 | 0.0268 | 0.775 | 0.674 | 0.6625 | 0.1708 | ok |
| MISO | Age + sex + metastasis + site | 85 | 29 | 1.656 [1.175, 2.334] | 0.0040 | 0.0319 | 0.796 | 0.674 | 0.5748 | 0.1936 | ok |
| MISO | Proliferation | 86 | 29 | 1.717 [1.166, 2.530] | 0.0062 | 0.0400 | 0.702 | 0.677 | 0.2913 | 0.4284 | ok |
| PCA | Score alone | 86 | 29 | 1.589 [1.099, 2.298] | 0.0138 | 0.0691 | 0.649 | 0.649 | 0.1041 | 0.1041 | ok |
| PCA | Age + sex | 86 | 29 | 1.540 [1.050, 2.259] | 0.0271 | 0.1626 | 0.662 | 0.649 | 0.1093 | 0.2396 | ok |
| PCA | Age + sex + metastasis | 85 | 29 | 1.627 [1.108, 2.388] | 0.0130 | 0.0782 | 0.782 | 0.648 | 0.2389 | 0.0717 | ok |
| PCA | Age + sex + metastasis + site | 85 | 29 | 1.731 [1.166, 2.571] | 0.0065 | 0.0391 | 0.797 | 0.648 | 0.1939 | 0.0850 | ok |
| PCA | Proliferation | 86 | 29 | 1.571 [1.079, 2.288] | 0.0185 | 0.0927 | 0.655 | 0.649 | 0.1019 | 0.2453 | ok |
| Pseudobulk | Score alone | 86 | 29 | 1.177 [0.821, 1.690] | 0.3753 | 1.0000 | 0.567 | 0.567 | 0.2987 | 0.2987 | ok |
| Pseudobulk | Age + sex | 86 | 29 | 1.137 [0.776, 1.666] | 0.5107 | 1.0000 | 0.581 | 0.567 | 0.3608 | 0.4046 | ok |
| Pseudobulk | Age + sex + metastasis | 85 | 29 | 1.255 [0.827, 1.904] | 0.2854 | 1.0000 | 0.729 | 0.568 | 0.3472 | 0.0573 | ok |
| Pseudobulk | Age + sex + metastasis + site | 85 | 29 | 1.323 [0.854, 2.052] | 0.2105 | 0.8422 | 0.759 | 0.568 | 0.2662 | 0.0764 | ok |
| Pseudobulk | Proliferation | 86 | 29 | 1.315 [0.896, 1.932] | 0.1620 | 0.6478 | 0.609 | 0.567 | 0.3131 | 0.5418 | ok |
| Proliferation | Score alone | 86 | 29 | 1.149 [0.775, 1.702] | 0.4900 | 1.0000 | 0.533 | 0.533 | 0.9596 | 0.9596 | ok |
| Proliferation | Age + sex | 86 | 29 | 1.211 [0.808, 1.815] | 0.3548 | 1.0000 | 0.590 | 0.533 | 0.9890 | 0.4438 | ok |
| Proliferation | Age + sex + metastasis | 85 | 29 | 1.152 [0.755, 1.758] | 0.5117 | 1.0000 | 0.726 | 0.530 | 0.7097 | 0.0886 | ok |
| Proliferation | Age + sex + metastasis + site | 85 | 29 | 1.141 [0.730, 1.783] | 0.5637 | 1.0000 | 0.739 | 0.530 | 0.6022 | 0.1167 | ok |

### Fixed Kaplan–Meier groups

Cutpoints are in cohort score SD units. High means strictly above the median. Tertile ties enter the lower group. Median and omnibus P values use the log-rank test. Trend is a one-degree-of-freedom ordered log-rank test.

| Score | Low/high | Median | Median P | Holm P | Tertile cuts | Omnibus P | Holm P | Trend z | Trend P | Holm P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | 43/43 | 0.118 | 0.2507 | 1.0000 | -0.583, 0.480 | 0.5492 | 1.0000 | 0.602 | 0.5470 | 1.0000 |
| SpaMosaic | 43/43 | 0.054 | 0.9507 | 1.0000 | -0.366, 0.367 | 0.5902 | 1.0000 | 0.534 | 0.5933 | 1.0000 |
| MEFISTO | 43/43 | -0.042 | 0.1049 | 0.6292 | -0.436, 0.303 | 0.0177 | 0.1414 | 2.828 | 0.0047 | 0.0375 |
| scVI | 43/43 | -0.065 | 0.3469 | 1.0000 | -0.383, 0.335 | 0.4309 | 1.0000 | 0.061 | 0.9517 | 1.0000 |
| MISO | 43/43 | -0.051 | 0.0027 | 0.0218 | -0.423, 0.204 | 0.0392 | 0.2741 | 2.527 | 0.0115 | 0.0806 |
| PCA | 43/43 | 0.050 | 0.0326 | 0.2281 | -0.576, 0.395 | 0.1257 | 0.7543 | 1.801 | 0.0717 | 0.4300 |
| Pseudobulk | 43/43 | -0.059 | 0.8429 | 1.0000 | -0.417, 0.373 | 0.8265 | 1.0000 | 0.557 | 0.5778 | 1.0000 |
| Proliferation | 43/43 | 0.024 | 0.3178 | 1.0000 | -0.534, 0.504 | 0.5373 | 1.0000 | 1.072 | 0.2837 | 1.0000 |

[Cox estimates and standard errors](cox.csv) · [Fixed split statistics](logrank.csv) · [KM steps, censoring and risk sets](km_curves.csv)

## GSE21257 overall survival

Each row includes the score and the listed adjustment. HR is the mortality hazard ratio per one cohort standard deviation of the continuous score. C is apparent Harrell concordance for the fitted model. Fixed C uses the signed score without reorienting it. PH reports the score-specific and global proportional hazards test P values. Model sizes reflect complete cases. A dash in the primary Holm column indicates the one primary test.

Huvos III–IV versus I–II is a separate sensitivity analysis using post-treatment response.

| Score | Adjustment | N | Deaths | HR [95% CI] | Wald P | Holm P | C | Fixed C | PH P | Global PH P | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | Score alone | 53 | 23 | 0.964 [0.618, 1.502] | 0.8702 | 1.0000 | 0.485 | 0.515 | 0.4953 | 0.4953 | ok |
| SMFVI-GF | Age + sex | 53 | 23 | 0.943 [0.584, 1.522] | 0.8097 | 1.0000 | 0.546 | 0.515 | 0.5068 | 0.8431 | ok |
| SMFVI-GF | Age + sex + Huvos | 47 | 19 | 0.978 [0.604, 1.584] | 0.9284 | 1.0000 | 0.689 | 0.485 | 0.1900 | 0.4275 | ok |
| SMFVI-GF | Proliferation | 53 | 23 | 1.000 [0.628, 1.590] | 0.9990 | 1.0000 | 0.563 | 0.515 | 0.4708 | 0.7499 | ok |
| SpaMosaic | Score alone | 53 | 23 | 0.767 [0.468, 1.256] | 0.2916 | 1.0000 | 0.576 | 0.424 | 0.5182 | 0.5182 | ok |
| SpaMosaic | Age + sex | 53 | 23 | 0.725 [0.416, 1.263] | 0.2564 | 1.0000 | 0.597 | 0.424 | 0.5407 | 0.8725 | ok |
| SpaMosaic | Age + sex + Huvos | 47 | 19 | 0.555 [0.278, 1.110] | 0.0961 | 0.6724 | 0.680 | 0.411 | 0.7217 | 0.5241 | ok |
| SpaMosaic | Proliferation | 53 | 23 | 0.794 [0.478, 1.319] | 0.3732 | 1.0000 | 0.605 | 0.424 | 0.4833 | 0.7622 | ok |
| MEFISTO | Score alone | 53 | 23 | 1.100 [0.718, 1.685] | 0.6613 | 1.0000 | 0.530 | 0.530 | 0.5899 | 0.5899 | ok |
| MEFISTO | Age + sex | 53 | 23 | 1.081 [0.697, 1.676] | 0.7271 | 1.0000 | 0.540 | 0.530 | 0.5550 | 0.8749 | ok |
| MEFISTO | Age + sex + Huvos | 47 | 19 | 0.947 [0.586, 1.529] | 0.8223 | 1.0000 | 0.694 | 0.505 | 0.7678 | 0.5660 | ok |
| MEFISTO | Proliferation | 53 | 23 | 1.034 [0.654, 1.634] | 0.8878 | 1.0000 | 0.574 | 0.530 | 0.6681 | 0.8995 | ok |
| scVI | Score alone | 53 | 23 | 0.869 [0.576, 1.312] | 0.5033 | 1.0000 | 0.499 | 0.501 | 0.3423 | 0.3423 | ok |
| scVI | Age + sex | 53 | 23 | 0.840 [0.527, 1.339] | 0.4644 | 1.0000 | 0.533 | 0.501 | 0.3764 | 0.3800 | ok |
| scVI | Age + sex + Huvos | 47 | 19 | 0.593 [0.340, 1.035] | 0.0661 | 0.5285 | 0.712 | 0.443 | 0.1579 | 0.2509 | ok |
| scVI | Proliferation | 53 | 23 | 0.910 [0.582, 1.423] | 0.6808 | 1.0000 | 0.540 | 0.501 | 0.3423 | 0.4862 | ok |
| MISO | Score alone | 53 | 23 | 1.094 [0.694, 1.726] | 0.6988 | 1.0000 | 0.536 | 0.536 | 0.9101 | 0.9101 | ok |
| MISO | Age + sex | 53 | 23 | 1.073 [0.665, 1.730] | 0.7729 | 1.0000 | 0.538 | 0.536 | 0.9849 | 0.9168 | ok |
| MISO | Age + sex + Huvos | 47 | 19 | 1.048 [0.626, 1.753] | 0.8587 | 1.0000 | 0.686 | 0.534 | 0.7565 | 0.5638 | ok |
| MISO | Proliferation | 53 | 23 | 0.994 [0.583, 1.695] | 0.9829 | 1.0000 | 0.561 | 0.536 | 0.9020 | 0.9212 | ok |
| PCA | Score alone | 53 | 23 | 1.119 [0.707, 1.772] | 0.6318 | 1.0000 | 0.517 | 0.517 | 0.9226 | 0.9226 | ok |
| PCA | Age + sex | 53 | 23 | 1.148 [0.715, 1.842] | 0.5680 | 1.0000 | 0.535 | 0.517 | 0.9535 | 0.9129 | ok |
| PCA | Age + sex + Huvos | 47 | 19 | 1.154 [0.719, 1.851] | 0.5524 | 1.0000 | 0.696 | 0.482 | 0.4605 | 0.5921 | ok |
| PCA | Proliferation | 53 | 23 | 1.114 [0.706, 1.756] | 0.6430 | 1.0000 | 0.562 | 0.517 | 0.9689 | 0.9671 | ok |
| Pseudobulk | Score alone | 53 | 23 | 1.187 [0.757, 1.860] | 0.4552 | 1.0000 | 0.569 | 0.569 | 0.1439 | 0.1439 | ok |
| Pseudobulk | Age + sex | 53 | 23 | 1.177 [0.746, 1.858] | 0.4844 | 1.0000 | 0.586 | 0.569 | 0.1916 | 0.4214 | ok |
| Pseudobulk | Age + sex + Huvos | 47 | 19 | 1.086 [0.642, 1.837] | 0.7581 | 1.0000 | 0.693 | 0.511 | 0.2359 | 0.3541 | ok |
| Pseudobulk | Proliferation | 53 | 23 | 1.330 [0.804, 2.199] | 0.2662 | 1.0000 | 0.591 | 0.569 | 0.1300 | 0.2254 | ok |
| Proliferation | Score alone | 53 | 23 | 1.180 [0.781, 1.783] | 0.4311 | 1.0000 | 0.563 | 0.563 | 0.7666 | 0.7666 | ok |
| Proliferation | Age + sex | 53 | 23 | 1.217 [0.777, 1.905] | 0.3913 | 1.0000 | 0.584 | 0.563 | 0.7841 | 0.9253 | ok |
| Proliferation | Age + sex + Huvos | 47 | 19 | 1.319 [0.805, 2.161] | 0.2709 | 1.0000 | 0.699 | 0.581 | 0.9771 | 0.6508 | ok |

### Fixed Kaplan–Meier groups

Cutpoints are in cohort score SD units. High means strictly above the median. Tertile ties enter the lower group. Median and omnibus P values use the log-rank test. Trend is a one-degree-of-freedom ordered log-rank test.

| Score | Low/high | Median | Median P | Holm P | Tertile cuts | Omnibus P | Holm P | Trend z | Trend P | Holm P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | 27/26 | -0.004 | 0.4338 | 1.0000 | -0.531, 0.358 | 0.7195 | 1.0000 | 0.777 | 0.4371 | 1.0000 |
| SpaMosaic | 27/26 | -0.241 | 0.5021 | 1.0000 | -0.425, 0.181 | 0.5127 | 1.0000 | -1.113 | 0.2658 | 1.0000 |
| MEFISTO | 27/26 | -0.060 | 0.6328 | 1.0000 | -0.482, 0.425 | 0.8324 | 1.0000 | 0.577 | 0.5642 | 1.0000 |
| scVI | 27/26 | -0.143 | 0.7548 | 1.0000 | -0.488, 0.278 | 0.8798 | 1.0000 | -0.078 | 0.9374 | 1.0000 |
| MISO | 27/26 | -0.110 | 0.7646 | 1.0000 | -0.418, 0.367 | 0.4239 | 1.0000 | 1.001 | 0.3167 | 1.0000 |
| PCA | 27/26 | 0.006 | 0.7753 | 1.0000 | -0.543, 0.366 | 0.1297 | 1.0000 | -0.040 | 0.9683 | 1.0000 |
| Pseudobulk | 27/26 | 0.041 | 0.5759 | 1.0000 | -0.215, 0.481 | 0.6517 | 1.0000 | 0.798 | 0.4250 | 1.0000 |
| Proliferation | 27/26 | 0.157 | 0.5039 | 1.0000 | -0.383, 0.424 | 0.6380 | 1.0000 | 0.743 | 0.4576 | 1.0000 |

[Cox estimates and standard errors](cox.csv) · [Fixed split statistics](logrank.csv) · [KM steps, censoring and risk sets](km_curves.csv)

## GSE21257 five-year metastasis

AUC treats the recorded case as positive and a larger score as higher risk. Intervals use the DeLong variance. U and the two-sided, tie-corrected Mann–Whitney P value use the same orientation. The published outcome groups determine the case and control counts.

| Score | Cases | Controls | AUC [95% CI] | U | P | Holm P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMFVI-GF | 34 | 19 | 0.433 [0.273, 0.594] | 280.0 | 0.4305 | 1.0000 |
| SpaMosaic | 34 | 19 | 0.385 [0.228, 0.542] | 249.0 | 0.1728 | 0.9036 |
| MEFISTO | 34 | 19 | 0.676 [0.523, 0.830] | 437.0 | 0.0353 | 0.2470 |
| scVI | 34 | 19 | 0.433 [0.261, 0.606] | 280.0 | 0.4305 | 1.0000 |
| MISO | 34 | 19 | 0.621 [0.460, 0.782] | 401.0 | 0.1506 | 0.9036 |
| PCA | 34 | 19 | 0.478 [0.318, 0.639] | 309.0 | 0.8023 | 1.0000 |
| Pseudobulk | 34 | 19 | 0.430 [0.271, 0.590] | 278.0 | 0.4092 | 1.0000 |
| Proliferation | 34 | 19 | 0.704 [0.558, 0.850] | 455.0 | 0.0147 | 0.1178 |

[ROC points](roc.csv) · [Metastasis estimates](metastasis.csv)

## Matched random gene sets

Each row compares a score with 1,000 expression-matched draws. For survival the statistic is the single-score Cox Wald z. The empirical test uses its absolute value. The AUC test uses absolute distance from 0.5. The null interval contains the central 95% of the statistics in their original direction. P is (extreme + 1)/1,001. Failed numerical null fits count as extreme.

| Cohort | Test | Score | Observed | Null median [95% range] | Extreme | Failed | Empirical P | Holm P |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TARGET-OS | Wald z | SMFVI-GF | 0.850 | 0.642 [-1.507, 2.482] | 497 | 0 | 0.4975 | 1.0000 |
| TARGET-OS | Wald z | SpaMosaic | 0.233 | 0.269 [-2.059, 2.585] | 858 | 0 | 0.8581 | 1.0000 |
| TARGET-OS | Wald z | MEFISTO | 2.860 | 0.259 [-2.257, 2.789] | 35 | 0 | 0.0360 | 0.2557 |
| TARGET-OS | Wald z | scVI | -0.090 | 0.653 [-1.735, 3.022] | 924 | 0 | 0.9241 | 1.0000 |
| TARGET-OS | Wald z | MISO | 2.732 | 0.344 [-2.280, 2.795] | 36 | 0 | 0.0370 | 0.2557 |
| TARGET-OS | Wald z | PCA | 2.462 | 0.343 [-1.921, 2.446] | 31 | 0 | 0.0320 | 0.2557 |
| TARGET-OS | Wald z | Pseudobulk | 0.887 | 0.115 [-1.743, 2.014] | 375 | 0 | 0.3756 | 1.0000 |
| TARGET-OS | Wald z | Proliferation | 0.690 | -0.779 [-2.592, 1.094] | 603 | 0 | 0.6034 | 1.0000 |
| GSE21257 | Wald z | SMFVI-GF | -0.163 | -0.456 [-2.146, 1.374] | 878 | 0 | 0.8781 | 1.0000 |
| GSE21257 | Wald z | SpaMosaic | -1.055 | -0.379 [-2.182, 1.405] | 315 | 0 | 0.3157 | 1.0000 |
| GSE21257 | Wald z | MEFISTO | 0.438 | -0.283 [-2.096, 1.553] | 662 | 0 | 0.6623 | 1.0000 |
| GSE21257 | Wald z | scVI | -0.669 | -0.531 [-2.182, 1.310] | 558 | 0 | 0.5584 | 1.0000 |
| GSE21257 | Wald z | MISO | 0.387 | -0.317 [-2.258, 1.689] | 752 | 0 | 0.7522 | 1.0000 |
| GSE21257 | Wald z | PCA | 0.479 | -0.293 [-1.995, 1.449] | 642 | 0 | 0.6424 | 1.0000 |
| GSE21257 | Wald z | Pseudobulk | 0.747 | -0.347 [-2.183, 1.629] | 532 | 0 | 0.5325 | 1.0000 |
| GSE21257 | Wald z | Proliferation | 0.787 | -0.399 [-1.879, 1.583] | 468 | 0 | 0.4685 | 1.0000 |
| GSE21257 | AUC | SMFVI-GF | 0.433 | 0.492 [0.268, 0.731] | 614 | 0 | 0.6144 | 1.0000 |
| GSE21257 | AUC | SpaMosaic | 0.385 | 0.503 [0.271, 0.732] | 358 | 0 | 0.3586 | 1.0000 |
| GSE21257 | AUC | MEFISTO | 0.676 | 0.497 [0.269, 0.729] | 170 | 0 | 0.1708 | 1.0000 |
| GSE21257 | AUC | scVI | 0.433 | 0.477 [0.280, 0.703] | 614 | 0 | 0.6144 | 1.0000 |
| GSE21257 | AUC | MISO | 0.621 | 0.471 [0.234, 0.732] | 398 | 0 | 0.3986 | 1.0000 |
| GSE21257 | AUC | PCA | 0.478 | 0.505 [0.277, 0.743] | 881 | 0 | 0.8811 | 1.0000 |
| GSE21257 | AUC | Pseudobulk | 0.430 | 0.470 [0.241, 0.723] | 647 | 0 | 0.6474 | 1.0000 |
| GSE21257 | AUC | Proliferation | 0.704 | 0.372 [0.197, 0.613] | 236 | 0 | 0.2368 | 1.0000 |

## Paired discrimination

Reported differences are in C or AUC units. C is fixed-direction Harrell concordance. Intervals use 2,000 paired patient resamples conditional on the fixed score values. The AUC resampling preserves case and control counts. These descriptive intervals are unadjusted for multiple comparisons.

| Cohort | Metric | Score | Estimate [95% CI] | Score − proliferation [95% CI] | GF − score [95% CI] |
| --- | --- | --- | ---: | ---: | ---: |
| TARGET-OS | C | SMFVI-GF | 0.540 [0.432, 0.650] | +0.007 [-0.142, +0.171] | Reference |
| TARGET-OS | C | SpaMosaic | 0.542 [0.431, 0.651] | +0.010 [-0.114, +0.143] | -0.002 [-0.085, +0.085] |
| TARGET-OS | C | MEFISTO | 0.666 [0.564, 0.760] | +0.133 [+0.011, +0.253] | -0.126 [-0.240, -0.001] |
| TARGET-OS | C | scVI | 0.500 [0.391, 0.604] | -0.033 [-0.175, +0.109] | +0.040 [-0.075, +0.164] |
| TARGET-OS | C | MISO | 0.677 [0.568, 0.779] | +0.144 [+0.060, +0.236] | -0.137 [-0.260, -0.009] |
| TARGET-OS | C | PCA | 0.649 [0.531, 0.760] | +0.116 [-0.027, +0.263] | -0.109 [-0.181, -0.038] |
| TARGET-OS | C | Pseudobulk | 0.567 [0.448, 0.681] | +0.034 [-0.166, +0.224] | -0.027 [-0.142, +0.091] |
| TARGET-OS | C | Proliferation | 0.533 [0.419, 0.641] | Reference | +0.007 [-0.142, +0.171] |
| GSE21257 | C | SMFVI-GF | 0.515 [0.378, 0.649] | -0.048 [-0.224, +0.126] | Reference |
| GSE21257 | C | SpaMosaic | 0.424 [0.272, 0.579] | -0.139 [-0.329, +0.057] | +0.091 [-0.069, +0.237] |
| GSE21257 | C | MEFISTO | 0.530 [0.393, 0.662] | -0.033 [-0.179, +0.117] | -0.016 [-0.184, +0.149] |
| GSE21257 | C | scVI | 0.501 [0.367, 0.623] | -0.062 [-0.256, +0.135] | +0.013 [-0.134, +0.175] |
| GSE21257 | C | MISO | 0.536 [0.391, 0.679] | -0.027 [-0.160, +0.115] | -0.022 [-0.178, +0.124] |
| GSE21257 | C | PCA | 0.517 [0.370, 0.669] | -0.046 [-0.215, +0.125] | -0.002 [-0.097, +0.095] |
| GSE21257 | C | Pseudobulk | 0.569 [0.417, 0.711] | +0.006 [-0.207, +0.199] | -0.054 [-0.213, +0.113] |
| GSE21257 | C | Proliferation | 0.563 [0.439, 0.684] | Reference | -0.048 [-0.224, +0.126] |
| GSE21257 | AUC | SMFVI-GF | 0.433 [0.282, 0.591] | -0.271 [-0.475, -0.046] | Reference |
| GSE21257 | AUC | SpaMosaic | 0.385 [0.235, 0.543] | -0.319 [-0.525, -0.085] | +0.048 [-0.121, +0.226] |
| GSE21257 | AUC | MEFISTO | 0.676 [0.517, 0.819] | -0.028 [-0.217, +0.150] | -0.243 [-0.446, -0.025] |
| GSE21257 | AUC | scVI | 0.433 [0.268, 0.604] | -0.271 [-0.512, -0.005] | +0.000 [-0.198, +0.212] |
| GSE21257 | AUC | MISO | 0.621 [0.463, 0.772] | -0.084 [-0.237, +0.064] | -0.187 [-0.370, -0.002] |
| GSE21257 | AUC | PCA | 0.478 [0.325, 0.632] | -0.226 [-0.426, -0.014] | -0.045 [-0.163, +0.076] |
| GSE21257 | AUC | Pseudobulk | 0.430 [0.279, 0.591] | -0.274 [-0.503, -0.023] | +0.003 [-0.187, +0.197] |
| GSE21257 | AUC | Proliferation | 0.704 [0.550, 0.841] | Reference | -0.271 [-0.475, -0.046] |

[Matched results](matched_null.csv) · [Random draws and statistics](matched_controls.npz) · [Paired estimates](paired_discrimination.csv) · [Independent checks](validation_checks.json)
