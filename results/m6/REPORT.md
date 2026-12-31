# M6 · Do lung-associated osteosarcoma micro-niches predict prognosis?

[Figure 9](../figures/fig9_m6_osteosarcoma.pdf) · [Offline tissue and survival explorer](Explorer.html) · [All estimates](ESTIMATES.md) · [Analysis plan](../../M6_PROTOCOL.md) · [Reproduction](../../M6_REPRODUCE.md)

**The prespecified survival test did not establish prognostic value for SMFVI-GF.** In TARGET-OS, the mortality hazard ratio was **1.17 per standard deviation** of the frozen score (95% CI 0.81–1.69, two-sided Wald P = 0.395, 29 deaths in 86 patients). Its fixed-direction concordance was 0.540. Scores from MEFISTO and MISO had stronger associations in this cohort. Neither association replicated in GSE21257.

In spatial tissue, a six-state SMFVI-GF profile distinguished primary bone from lung metastasis with a held-patient AUC of 0.9375. This test asks which **organ** supplied the section. The clinical test asks whether a **patient** with high expression of the corresponding genes in a primary tumor has a different prognosis. These datasets support different conclusions for those questions.

| Test of SMFVI-GF | Patient sample | Estimate | Two-sided P | Matched-set P |
|---|---|---|---:|---:|
| TARGET-OS overall survival, primary | 86, 29 deaths | HR 1.172 (0.813–1.687) | 0.395 | 0.498 |
| GSE21257 overall survival | 53, 23 deaths | HR 0.964 (0.618–1.502) | 0.870 | 0.878 |
| GSE21257 five-year metastasis | 34 cases, 19 controls | AUC 0.433 (0.273–0.594) | 0.431 | 0.614 |

Intervals are 95% Wald intervals for continuous Cox models and a 95% DeLong interval for AUC. The binary test uses Mann–Whitney ranks with tie and continuity correction. Matched-set P compares the absolute Wald statistic or the absolute distance from AUC 0.5 against 1,000 random gene sets. All three matched-set P values for SMFVI-GF are 1 after adjustment. No sign or threshold was optimized on either external cohort.

[![Figure 9. All four matched pairs, patient-level spatial tests, survival estimates for eight scores, two median-split Kaplan–Meier plots, the five-year ROC curve and three expression-matched null distributions.](../figures/fig9_m6_osteosarcoma.png)](../figures/fig9_m6_osteosarcoma.pdf)

## What was fixed before external access

On 31 December 2026, all eight score vectors, directions, analysis rules and 82 input digests were [frozen using GSE293065](../m6_locked_signatures.json). The discovery run used no external expression, survival or metastasis records. We committed and pushed the lock before the first external request. This timestamp documents prespecification for retrospective research on public data. No prospective trial was registered.

| UTC | Recorded event |
|---|---|
| 19:38:52 | The discovery process wrote the lock after checking all fits and replaying patch and state assignments. |
| 19:39:10 | [Commit 55c2f39](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434) captured the lock and analysis plan. |
| 19:39:31 | The first external request began. Both successful and failed requests are in the [provenance record](../m6_cohort_provenance.json). |
| 19:51:50 | [Commit 3a82bb2](https://github.com/uskutsav-cpu/SMFVI/commit/3a82bb283e01c124cc7ce74d9f75f0d50b2c2fee) recorded field decoding and [source reconciliation](CLINICAL_SOURCES.md) before score evaluation. |
| 19:52:07–19:52:40 | The [clinical analysis](https://github.com/uskutsav-cpu/SMFVI/commit/dad388d4d02e21f55e468d72f89682050845b531) evaluated every eligible score and specification. Subsequent runs checked agreement against the recorded output. |

The SHA-256 digest of the canonical payload is `4ad96baf3ec3ae63400fa148287fae3ca537e3f5b5dd01eb0261ef967da32693`. The complete JSON file, which also contains that digest, hashes to `9240b0a47065bfdbd879449d380a08943b9085a9ed9f8a995a82a1f817e6d2dc`.

The univariate continuous SMFVI-GF score for overall survival in TARGET-OS was the single primary hypothesis at 0.05. For each cohort, endpoint and specification we applied Holm correction across the other scores, omitting only that primary hypothesis from its corresponding family. The matched controls form separate families. Secondary findings remain exploratory across the full set of analyses. The [appendix](ESTIMATES.md) includes nominal and adjusted results, uncertainty, diagnostics, baseline ties and all signed coefficients.

## Discovery in GSE293065

### Which tissues contributed

The [GEO series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293065) contains 26 Visium sections from 19 patients. Titles, tissues and donor codes agreed with the [workspace QC records](workspace_qc.csv) for all 26. PT6 had only 461 in-tissue spots and failed the original section threshold. Of 52,848 spots in the remaining 25 sections, one in PT4 and one in MR4 had no reads after removing the withheld genes. This left 52,846 spots from 18 patients. Each spot has a section-local position in millimeters on the staggered [Visium grid](https://www.10xgenomics.com/support/software/space-ranger/latest/getting-started/space-ranger-glossary).

| Lesion | GEO sections | Analyzed sections | Patients analyzed | Contribution |
|---|---:|---:|---:|---|
| Primary bone | 9 | 8 | 8 | Site comparison |
| Lung metastasis | 12 | 12 | 10 | Site comparison |
| Lymph node metastasis | 1 | 1 | 1 | Projection |
| Cardiac metastasis | 1 | 1 | 1 | Projection |
| Local soft-tissue relapse | 3 | 3 | 3 | Projection |

Rows overlap by patient. Patients 01–04 supplied matched primary and lung specimens, and patient 05 supplied primary and locally recurrent tissue. Following the [source study](https://doi.org/10.1038/s41467-026-74603-x), we distinguished the two lung tumors of patient 10 from the two sections of one metastasis in patient 11. We averaged repeat lung measurements within each patient. Thus 20 primary and lung sections contributed 18 patient-site measurements from **14 patients**. No spatial edges cross sections. The other lesions entered the comparison of RNA recovery, but their profiles did not train the six cross-section states or supply the lung contrast.

[All section decisions](sections.csv) · [Spot counts and input checksums](input_manifest.csv) · [Source and earlier cache audit](discovery_provenance.json)

### What a micro-niche represents

A micro-niche is a connected group of at least seven measured spots with the same local cluster assignment. Each spot may contain several cell types. We split the 501 commonly measured genes into two disjoint RNA views of 128 and 273 genes, plus a withheld panel of 100. The library used by every method excludes all reads from the held panel. This is one assay. The views provide no independent protein measurement.

Each model fitted each section separately without lesion labels. Six local classes were computed after sparse diffusion and spatial band filtering. Physical connectivity split each class into patches. Smaller components stayed unclassified, and the denominator for state area included those spots. SMFVI-GF assigned 49,352 of 52,846 spots (93.4%) to 702 patches. The 93.4% figure weights each spot equally. With equal patient weights, coverage was 92.8%. The local partitions varied by seed. The median across sections of mean pairwise adjusted Rand index was 0.629, with a range of 0.062–0.871.

We pooled observed counts within each patch and measured its log-expression difference from its own section. Six states summarize these profiles. The training data give equal total weight to each patient, divided equally among their sections and then by classified area. The 337 eligible genes exclude the eight proliferation genes. State indices apply only to one representation. S4 from one model need not resemble S4 from any other.

| SMFVI-GF state | Genes with highest standardized values | Primary | Lung | Change in percentage points | Exact P | Within-model adjusted P |
|---|---|---:|---:|---:|---:|---:|
| S1 | MS4A6A, FCGR3A, CXCR4, IRF8, CD163 | 25.3% | 15.4% | −9.9 | 0.277 | 0.694 |
| S2 | PICALM, RAC1, TRAC, ATP1A1, PTPN1 | 0.2% | 0.0% | −0.2 | 0.400 | 1.000 |
| S3 | PTN, SOD1, APP, PCOLCE, SRPX | 55.0% | 43.4% | −11.6 | 0.370 | 0.536 |
| S4 | MAL2, GPRC5A, TCIM, SFTA2, INMT | 0.0% | 14.4% | +14.4 | 0.018 | 0.326 |
| S5 | MAMDC2, BAMBI, UFC1, COL5A2, CCDC78 | 12.2% | 11.5% | −0.8 | 0.955 | 1.000 |
| S6 | NONO, COL5A2, PCOLCE, PRKDC, SOD1 | 0.0% | 9.3% | +9.3 | 0.058 | 0.764 |
| Unclassified | — | 7.2% | 6.0% | −1.2 | — | — |

Changes use unrounded patient-site means. The 3,360 assignments combine all 16 ways to retain or swap the sites in four matched donors with all 210 ways to allocate six lung labels to ten unpaired patients. The adjusted test compares each absolute shift with the largest of the six under each assignment. This enumeration is exact for that randomization scheme. Differences in treatment, sampling and tissue composition can still compromise exchangeability.

**S4 had the largest shift.** It was present in 7 of 10 lung patients and none of the 8 primary patients. Among the four paired patients, lung coverage was 0.0%, 51.2%, 15.3% and 14.6%, respectively. The largest shift did not pass the test accounting for all six states (P = 0.326). Calling S4 a reproducible metastatic cell type would overstate the evidence. Adjacent lung tissue, other stromal or immune cells, the disease course and processing differences could all contribute.

[Full site contrasts](state_contrasts.csv) · [Within-patient differences](state_support.csv) · [Section fractions](section_fractions.csv) · [Patient-site fractions](patient_site.csv) · [Population centers](centers.csv)

### What the site score measures

In each held-patient comparison, we removed all tissue from that patient before filtering genes, learning state centers and estimating a direction from primary to lung. We projected the held-out fractions onto that direction, using the midpoint of the training groups as zero. Every randomized label assignment has its own training directions. SMFVI-GF separated the two tissue sources with AUC 0.938 (75 of 80 pair comparisons credited, exact two-sided P = 0.00298). This statistic combines information from six states. A high value can coexist with a weak test of the largest individual area change.

The signed gene score used in external patients is a different quantity. We weighted all six standardized centers by their lung-minus-primary area differences. The largest twelve positive and twelve negative loadings carry equal total absolute weight per arm. MAMDC2, MCEMP1 and CTNND1 have the largest positive weights. VCAN, APP and CTSK have the largest negative weights in magnitude. The strongest single-state markers therefore need not lead the gene score.

Marker selection was unstable. The median marker returned with the same sign in only 4 of 14 held-patient fits. Six returned in at least seven, and CD44 returned in none. All 24 stayed in the locked score. The non-spatial pseudobulk contrast and the fixed eight-gene proliferation control followed the same fixed scoring and validation rules.

[All signed weights and retention](ESTIMATES.md#locked-weights-and-assay-coverage) · [Patient folds](discovery_folds.json) · [Signed retention counts](marker_stability.csv)

### Sensitivity to graph construction

The shared sparse engine changed during discovery. The previous implementation treated degrees up to 10⁻¹² as isolated. The canonical implementation retains every positive degree. All 75 stabilized SMFVI-GF fits were repeated. Their saved arrays matched exactly, including every posterior mean. The largest absolute technical-head mean over the empirical depth distribution at any observed latent was 2.59 × 10⁻⁷. This is a check of numerical centering. It gives no assurance that depth is purely technical.

The downstream graph was sensitive to the change. Across 52,846 spots, just 34 had small positive degree under the old threshold. Patches changed in 11 of 25 sections, and agreement between state maps was 0.349 by adjusted Rand index. Only 11 of 24 markers remained with the same sign. The earlier graph gave a larger maximum shift (35.3 percentage points, within-model P = 0.010, across-method Holm P = 0.0506) but lower site discrimination (AUC 0.813, P = 0.072). The current graph gave 14.4 points (P = 0.326) and AUC 0.938 (P = 0.003). These are sensitivity results on the same tissue. The site inference depends on the graph convention.

We recorded both versions across all methods before external access. Only the canonical scores entered external testing. We also set aside **all** 18 runs from the initial unstable optimization pilot, including the successful fits. Final losses across the 75 stabilized fits ranged from 0.525 to 0.917. The [analysis plan](../../M6_PROTOCOL.md) records the change in optimization and the graph update.

[Graph sensitivity for all six methods](graph_sensitivity.csv) · [Affected sections](graph_sections.csv) · [Pilot checks](pilot_diagnostics.csv) · [Repeated training audit](runtime_recheck.json) · [Final fit receipts](fit_receipts.json)

### Comparison on identical tissue

We checked all 280 relevant earlier cache entries. The joint integrations used 150 spots from each of 14 sections, and the patient experiments saved query embeddings. None covered the full M6 inputs and gene split. Each of the four [official adapters](../../scripts/m6_official.py) and SMFVI-GF therefore ran on all 25 sections with seeds 17, 29 and 43. The settings and package checks match the [M2 receipts](../m2/smoke_receipts.json) for the four external models. All 375 M6 fits yielded finite embeddings. PCA adds one deterministic result per section.

We predicted held genes from each representation by ridge regression, training outside each target set of 0.5 mm tiles and a 0.10 mm buffer. In each section 38–88 of the 100 held genes met the detection threshold (median 67). These were identical across models. The embeddings could use the observed RNA views on every spot, so this measures out-of-panel RNA recovery within a section. It does not estimate performance in an entirely new patient.

| Representation | Mean held-gene r | GF wins / ties / losses | Paired Holm P | Held-patient site AUC | AUC Holm P | Largest shift, pp | Max-statistic Holm P |
|---|---:|---:|---:|---:|---:|---:|---:|
| SMFVI-GF | 0.1600 | Reference | — | 0.9375 | 0.0179 | 14.4 | 0.3265 |
| SpaMosaic | 0.2017 | 6 / 0 / 12 | 0.0200 | 0.8500 | 0.1366 | 26.4 | 0.1098 |
| MEFISTO | 0.1759 | 10 / 0 / 8 | 0.3455 | 0.8125 | 0.1607 | 24.5 | 0.1098 |
| scVI | 0.2016 | 7 / 0 / 11 | 0.0683 | 0.8875 | 0.0976 | 21.2 | 0.0821 |
| MISO | 0.1812 | 9 / 0 / 9 | 0.1990 | 0.7625 | 0.1607 | 31.8 | 0.0506 |
| PCA | 0.2155 | 0 / 0 / 18 | 0.000038 | 0.9250 | 0.0774 | 34.0 | 0.0161 |

The paired column tests differences from SMFVI-GF by all 262,144 sign changes over 18 patients. The two site columns use the 14 patients with primary or pulmonary lesions. Each tests association with site within one representation. They give no pairwise test of superiority between methods. We used separate Holm corrections over the five paired comparisons, the six site AUCs and the six maximum shifts.

**PCA recovered withheld RNA best**, ahead of GF in every patient. The mean difference for GF minus PCA was −0.0555 (95% patient bootstrap interval −0.0833 to −0.0302). SpaMosaic also exceeded GF after correction. SpaMosaic and scVI differed by less than 0.0001 in mean correlation. GF and MISO split the 18 patient wins evenly. The other differences from GF remained inconclusive after adjustment. The GF site AUC exceeded PCA by just one of 80 primary–lung comparisons. Only PCA's maximum shift passed correction across representations. Site discrimination, recovery of held RNA and prognostic association answer different questions.

All upstream settings stayed fixed. MEFISTO advised using its sparse Gaussian process above 1,000 spots. Eight sections were smaller, affecting 24 fits. This limits interpretation of the comparison. The official training logs also contain library deprecations and advice about GPU and loader settings. We retained the one-thread CPU policy throughout. The models differ in latent width and objective, including MEFISTO's six factors and MISO's 96 dimensions. All readouts used each model’s native width. Domain construction used at most 16 components. Coherence, seed agreement, dependence on depth and landmark persistence are diagnostics without histologic reference labels.

[All runs](readout_runs.csv) · [Patient measurements](readout_patients.csv) · [Bootstrap intervals and sign tests](readout_summary.csv) · [Exact site tests](site_tests.csv) · [Full estimate appendix](ESTIMATES.md)

## Frozen scores in independent cohorts

### How the measurements transfer

We used primary tumor expression and one record per patient. Within each assay, we trimmed and uppercased symbols, dropped invalid mappings and averaged duplicate rows on the analysis scale. We standardized each varying gene across patients, summed the matched genes with their original signed weights and standardized the result to one sample SD. Higher values always mean a more lung-associated pattern, or higher proliferation for the fixed proliferation control. A missing gene contributed nothing. We used no synonym replacement or renormalization of an individual arm.

All eight scores met the requirement of at least half the genes in each occupied arm and at least half the total absolute weight. TARGET-OS covered every locked gene. GSE21257 covered **21/24 SMFVI-GF genes** and 87.3% of the weight. FGFBP2, TCIM and VCAN lacked an exact varying match. The array covered seven of the eight proliferation genes, missing CDK1. The [coverage table](coverage.csv) gives every omission. This within-cohort transformation requires a reference population. It supplies no independently calibrated score for an individual patient.

| Source | Specimens | Clinical fields and scale |
|---|---|---|
| [GDC TARGET-OS](https://gdc.cancer.gov/content/target-os-publications-summary) | 88 distinct primary tumors from 383 project cases, 86 evaluable | Unstranded STAR TPM, log₂(1 + TPM) once. Time from GDC death or dated follow-up fields, converted from days to months. |
| [GSE21257](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE21257) | 53 pre-chemotherapy biopsies on [GPL10295](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL10295) | Published variance-stabilized, spline-normalized expression. The status field gives vital status and months from diagnosis. The separate group field gives metastasis. |

All specified Xena files returned HTTP 403. We used the prespecified NCI GDC fallback. All 88 STAR files matched the NCI file sizes and MD5 checksums. The GEO annotation-only URL returned 404. The original platform table matched all 48,701 array probes. The [source notes](CLINICAL_SOURCES.md) explain the field choices and [download manifest](../m6_cohort_provenance.json) gives the exact URLs, times, checksums and cohort counts. The raw files and individual scores stay outside the repository.

### TARGET-OS overall survival

Among 88 patients, two lacked reported vital status. The 86 evaluable patients included 29 deaths and 57 censored observations, one at day zero. For 85 patients whose overall survival times could be compared with the earlier clinical supplement, 82 agreed. We used harmonized GDC times throughout, including two deaths and one censor with longer observation. The three differences were 114, 118 and 1,300 days. One record with a follow-up time lacked an explicit index-date category, metastatic status at diagnosis and specific primary site. We retained it for the analysis of survival and omitted it from the models requiring those fields. Primary specimen classification does not verify pretreatment timing for every tumor.

| SMFVI-GF Cox model | N | HR per SD (95% CI) | Wald P | Holm P | Fitted C | Fixed C |
|---|---:|---|---:|---:|---:|---:|
| Score alone, primary | 86 | 1.172 (0.813–1.687) | 0.3951 | — | 0.540 | 0.540 |
| Age and sex | 86 | 1.107 (0.757–1.619) | 0.6010 | 1.000 | 0.580 | 0.540 |
| Age, sex and metastatic presentation | 85 | 1.337 (0.914–1.956) | 0.1342 | 0.671 | 0.743 | 0.539 |
| Age, sex, metastatic presentation and primary site | 85 | 1.494 (1.004–2.225) | 0.0479 | 0.240 | 0.762 | 0.539 |
| Proliferation score | 86 | 1.161 (0.806–1.672) | 0.4226 | 1.000 | 0.571 | 0.540 |

All five specifications retained the 29 deaths. Age entered per decade. Metastatic disease was present at diagnosis in 21/85. **Only four** tumors were axial. The site-adjusted model yielded a nominal P of 0.0479, which rose to 0.2395 with Holm correction. With few events and so few axial tumors, this secondary estimate is imprecise. Fitted C includes all variables and their fitted coefficients on those same patients. Its value of 0.762 cannot establish incremental predictive performance for the score. The locked direction alone gave C = 0.539 in that subset.

The prespecified median divided the cohort into 43 low and 43 high scores. The log-rank P was 0.251. The three-group omnibus P was 0.549 and the ordered trend P was 0.547. All three adjusted P values were 1.

**Other methods had stronger TARGET-OS results.** The MEFISTO-derived score had HR 1.720 (1.186–2.493, P = 0.0042, Holm P = 0.0297). MISO had HR 1.525 (1.127–2.064, P = 0.0063, Holm P = 0.0378). Both remained below 0.05 within each of the four adjusted model families. The PCA score had HR 1.589 (1.099–2.298, P = 0.0138, Holm P = 0.0691). Only its model including site passed correction (HR 1.731, Holm P = 0.0391). The MISO median comparison (Holm P = 0.0218) and MEFISTO ordered trend (Holm P = 0.0375) also passed their respective corrections. No other fixed split or trend did.

All eight scores were tested regardless of their spatial performance. SpaMosaic, scVI, pseudobulk and proliferation had unadjusted HRs of 1.041, 0.984, 1.177 and 1.149, respectively. None showed an association after correction in any model. The full [Cox results](cox.csv) give coefficients, standard errors, intervals, nominal and adjusted tests, concordance and proportional hazards diagnostics.

### GSE21257 survival and five-year metastasis

The [original study](https://pubmed.ncbi.nlm.nih.gov/21372215/) selected 34 patients with metastasis within five years and 19 without. The 34 include **14 with metastasis already present at diagnosis** and 20 with subsequent metastasis at 5–44 months. All controls had at least 60 months of follow-up. No recorded metastasis occurred beyond five years or after the last observation. This is an outcome-selected comparison, so neither the case fraction nor the AUC estimates the incidence of new disease in patients presenting with localized tumors.

All 23 deaths occurred in the group with metastasis. For continuous SMFVI-GF, the unadjusted HR was 0.964 (0.618–1.502, P = 0.870). The fitted coefficient was negative. Consequently the fitted C was 0.485 while the unchanged high-score risk direction gave C = 0.515. Adjustment for age and sex gave HR 0.943 (P = 0.810). Including Huvos response yielded HR 0.978 (P = 0.928, 47 patients, 19 deaths). This is a sensitivity analysis because response is known only after chemotherapy. Adjustment for proliferation alone gave HR 1.000 (P = 0.999). Median, tertile and trend P values were 0.434, 0.719 and 0.437. The median split contained 27 low and 26 high scores.

The TARGET-OS associations did not replicate. MEFISTO had HR 1.100 (P = 0.661) and MISO had HR 1.094 (P = 0.699). No score passed a Holm-corrected survival or metastasis test in this cohort. The sample size and case selection limit the ability to distinguish weak effects from no effect.

| Score | Five-year AUC (95% CI) | Mann–Whitney U | P | Holm P |
|---|---|---:|---:|---:|
| SMFVI-GF | 0.433 (0.273–0.594) | 280 | 0.431 | 1.000 |
| SpaMosaic | 0.385 (0.228–0.542) | 249 | 0.173 | 0.904 |
| MEFISTO | 0.676 (0.523–0.830) | 437 | 0.035 | 0.247 |
| scVI | 0.433 (0.261–0.606) | 280 | 0.431 | 1.000 |
| MISO | 0.621 (0.460–0.782) | 401 | 0.151 | 0.904 |
| PCA | 0.478 (0.318–0.639) | 309 | 0.802 | 1.000 |
| Pseudobulk | 0.430 (0.271–0.590) | 278 | 0.409 | 1.000 |
| Proliferation | 0.704 (0.558–0.850) | 455 | 0.015 | 0.118 |

**SMFVI-GF tied scVI exactly**, with 280 of 646 case–control comparisons credited to each. Their patient rankings differ, so the two AUC intervals differ. The proliferation control had the highest AUC. Neither it nor MEFISTO passed Holm correction. The AUC below 0.5 for SMFVI-GF was retained in its original direction.

[All survival splits](logrank.csv) · [Kaplan–Meier steps and risk sets](km_curves.csv) · [Metastasis results](metastasis.csv) · [ROC points](roc.csv)

### Specificity and paired comparisons

For every score and cohort we drew 1,000 gene sets from the assayed, varying portion of the 401 discovery genes, a pool of 399 in TARGET-OS and 350 in GSE21257. Each draw excluded the score’s genes and sampled without replacement, retaining each signed coefficient and matching the corresponding mean-expression decile. All slots matched their exact decile. The controls match average expression within this panel. They do not match all gene correlations, cell-type specificity or other biological properties.

| SMFVI-GF test | Observed | Null median (central 95%) | At least as extreme | Empirical P |
|---|---:|---|---:|---:|
| TARGET-OS survival Wald z | 0.850 | 0.642 (−1.507 to 2.482) | 497/1,000 | 0.498 |
| GSE21257 survival Wald z | −0.163 | −0.456 (−2.146 to 1.374) | 878/1,000 | 0.878 |
| GSE21257 AUC | 0.433 | 0.492 (0.268 to 0.731) | 614/1,000 | 0.614 |

The empirical P is the number of equally or more extreme results plus one, divided by 1,001. The survival test uses absolute z and the metastasis test uses absolute distance from 0.5. A skewed null can have a nonzero median. TARGET-OS matched-set P values were 0.036 for MEFISTO, 0.037 for MISO and 0.032 for PCA. All three adjusted to 0.256. **None of the 24 comparisons passed Holm correction.** The GSE21257 survival and AUC tests use the same 1,000 sets for each score. There are 16,000 sets in total.

We used the same 2,000 patient bootstrap samples for all scores within each comparison and preserved the two group sizes for AUC. The paired differences below are descriptive percentile intervals conditional on the scored cohort. They have no additional multiplicity adjustment.

* In TARGET-OS, fixed C was 0.540 for SMFVI-GF and 0.533 for proliferation. The difference was +0.007 (95% interval −0.142 to +0.171). Fixed C was 0.666 for MEFISTO, 0.677 for MISO and 0.649 for PCA. SMFVI-GF minus those scores was −0.126, −0.137 and −0.109, respectively.
* In GSE21257 the fixed C difference from proliferation was −0.048 (−0.224 to +0.126). The AUC difference was −0.271 (−0.475 to −0.046). The corresponding AUC differences from MEFISTO and MISO were −0.243 (−0.446 to −0.025) and −0.187 (−0.370 to −0.002).

[All paired contrasts](paired_discrimination.csv) · [All empirical tests](matched_null.csv) · [Exact matched genes and null statistics](matched_controls.npz)

## Verification and interpretation

All 70 Cox specifications used Efron ties and complete cases. All converged. No score-specific or global proportional hazards diagnostic crossed 0.05. With only 29 and 23 deaths, the tests have limited power to detect departures from proportional hazards.

* R survival and the independent Python calculations agreed on [128 univariate and log-rank checks](validation_checks.json). The largest absolute difference was 3.33 × 10⁻¹⁵. Independent statsmodels and lifelines calculations agreed with [all 70 R fits](model_agreement.csv) to within 5.6 × 10⁻¹⁰ for the score coefficient, standard error, P value and both concordance measures.
* A post-analysis [independent R reconstruction](../../scripts/m6_raw_audit.R) read the GDC STAR files, case records, GEO matrix and platform table again. It checked sample alignment via event, time, score and adjustment fields. It used the recorded draw indices and independently calculated all 16,000 Efron Wald statistics and 8,000 corresponding AUCs. The [largest absolute errors](raw_agreement.csv) were below 1.2 × 10⁻¹⁵ for scores, 2.6 × 10⁻⁹ for null Wald statistics and 1.2 × 10⁻¹⁶ for null AUC. Every empirical tail count agreed.
* A repeat run from the checksummed files reproduced the clinical tables, random draws and cohort digests. An [independent check with resampled patient rows](../../scripts/m6_resample_check.py) reproduced all 144 confidence limits of the paired discrimination tables. Rebuilding the spatial analysis from the saved embeddings reproduced all 400 measurements, canonical patches and both graph conventions. This verifies the calculations on these data. It does not add an independent patient cohort.

The available data support **exploratory localization of organ-associated patterns**. The small number of matched donors, changes under graph normalization, variation in marker retention, multicellular spots, array coverage and treatment or site differences limit biological attribution. Bulk RNA also loses the geometry of the original patches. The primary hazard interval permits both lower and higher mortality. The study provides no basis for using SMFVI-GF to assign treatment or predict an individual patient's risk.
