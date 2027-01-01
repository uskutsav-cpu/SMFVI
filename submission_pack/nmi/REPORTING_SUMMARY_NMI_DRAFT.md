# Nature Portfolio Reporting Summary (Draft Pre-Fill for *Nature Machine Intelligence*)

> **Status:** Pre-filled working draft accompanying `SMFVI-GF-NMI-Article.pdf` (`v1.0.0-nmi-submission`). Corresponding author must transcribe verified entries into the official Nature Portfolio PDF Reporting Summary form and confirm institutional ethics/authorship declarations prior to upload.

---

## 1. Software and Code

### Data collection
- No new primary experimental or clinical data were collected. Public datasets were retrieved via standard programmatic HTTPS clients (`curl` / Python `urllib` / `requests`) from GEO (`GSE263333`, `GSE293065`, `GSE21257`), NCI GDC (`TARGET-OS` STAR count files, MD5-verified), and Zenodo (`10.5281/zenodo.17999961`, `10.5281/zenodo.17986017`, `10.5281/zenodo.18000256`), with fallback records logged in `results/m6/CLINICAL_SOURCES.md` and SHA-256 input manifests in `results/m5/input_manifest.json` and `results/m6_cohort_provenance.json`.

### Data analysis & formal verification
- **Repository:** `https://github.com/uskutsav-cpu/SMFVI` (MIT license; tag `v1.0.0-nmi-submission`; package version `1.0.0`, exposing `smfvi_gf`, `smfvi_ft`, and model-agnostic `smfvi_audit`).
- **Formal theorem prover:** Lean `4.15.0` (`leanprover/lean4:v4.15.0`, `arm64-apple-darwin23.6.0`, commit `11651562caae`), compiled with `-DwarningAsError=true` across three zero-dependency files: `formal/GaugeIdentifiability.lean` (22 theorems), `formal/IdentifiabilityResolution.lean` (21 theorems), and `formal/HierarchySeparation.lean` (9 theorems) — 52 theorems total, zero `sorry`, standard Lean core axioms only (`propext`, `Quot.sound`, `Classical.choice`; audited in `results/post_audit/lean_axiom_audit.json`).
- **Core scientific Python stack:** Python `3.13` (also verified compatible with Python `>= 3.10`), `numpy`, `scipy`, `torch`, `scikit-learn`, `pandas`, `matplotlib`, `anndata`, `spatialdata` (verified via isolated `/tmp` wheel install in `results/post_audit/nmi_install_verification.json` and `results/release_install_verification.json`), `ripser` / `persim` / `gudhi` (persistent homology), `pytest` (`-W error`).
- **Published comparator packages audited / benchmarked:** Official releases and pinned adapters for `Nicheformer`, `SpaMosaic`, `MEFISTO`, `scVI`, `SpatialGlue` (2-modality and 3-modality), `MISO`, `totalVI`, and `MultiVI` (exact versions, commits, and SHA-256 provenance recorded in `baselines_registry.json`, `results/m5/baseline_provenance_audit.json`, and `results/release_evidence.json`).
- **Hardware & determinism locks:** Single-host 8-core Apple M1 (8 GiB unified memory, macOS), single-threaded execution enforced via `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`, and `torch.set_num_interop_threads(1)` (verified AST-wide by `tests/test_m4a_guardrail.py`). Darwin `ru_maxrss` converted from bytes to GiB by dividing by `2**30`.

---

## 2. Data

### Availability
All datasets analyzed are publicly available from their original repositories:
- Paired spatial multi-omics (14 sections across spatial CITE-seq, DBiT-seq, Spatial-Mux-seq): `GSE263333` and original public repositories listed in `M2_PROTOCOL.md`.
- Cross-platform human cancer spatial transcriptomics (Visium / CytAssist, Visium HD, Xenium, Xenium MT; 6 cancer specimens & 250k breast Xenium benchmark): Zenodo records `10.5281/zenodo.17999961`, `10.5281/zenodo.17986017`, `10.5281/zenodo.18000256` (Cervilla et al., *Genome Biology* 2026).
- Osteosarcoma spatial discovery cohort: `GSE293065` (25 Visium sections, 52,846 spots, 18 patients; Moquin-Beaudry et al., *Nature Communications* 2026).
- Independent osteosarcoma bulk clinical cohorts: NCI GDC `TARGET-OS` (88 MD5-verified STAR files, 86 patients with overall survival; 29 deaths) and GEO `GSE21257` with original `GPL10295` platform annotation (53 patients; 23 deaths; 34 five-year metastasis cases vs. 19 controls; Buddingh et al., *Clin. Cancer Res.* 2011).
- All aggregate evaluation tables, locked manifests (324 SHA-256-verified files across `m4a`, `m5`, `m5b`, `m6`), post-audit diagnostic traces (`results/post_audit/`), and offline interactive explorers are distributed directly in the GitHub repository.

---

## 3. Study Design, Sample Sizes, Exclusions & Blinding / Lock Provenance

### Sample sizes (exact, no statistical power calculation used to pre-determine size because all cohorts are public retrospective benchmarks)
- **Tier 1 simulations (M1):** 3 spatial worlds × 3 confounding levels × 5 seeds × 2 mechanisms (linear, multiplicative) × 10 model variants = **900 fits** (**45 paired GF vs. ridge contrasts per mechanism**).
- **Tier 1 external perturbation audit (M3):** **258 external probes** across 9 published variants (+ 18 local nuisance controls = 276 historical pool; 354 total archive rows spanning 192 measured-data and 162 simulated runs; **54 simulated external runs per mechanism** for biological RMSE evaluation).
- **Paired masked RNA benchmark (M2 / M4a):** **14 total paired sections** (9 spatial CITE-seq, 4 DBiT-seq, 1 Spatial-Mux-seq E13 embryo); **2 development tissues excluded** (human tonsil, mouse spleen), leaving **12 primary sections** (124 matched keys per comparator; 123 defined correlation pairs for `MEFISTO`; 20 family-by-endpoint contrasts).
- **Four-organ human CITE-seq retention check (M4a):** **1,400 spots** across 4 organs, **5 seeds**.
- **Withheld protein alignment (M4b real gate):** **4 human spatial CITE-seq sections** (**9,177 spots** total, 282 withheld protein channels, 5 buffered spatial folds, 199 within-subtile shuffles).
- **Atlas scaling (M4b synthetic & real Xenium):** 4 synthetic sizes (`5,000`, `25,000`, `100,000`, `250,000` spots × 500 genes × 32 proteins × 4 batches) across 6 methods (24 cells: 11 completed, 13 guarded/censored stops); real breast Xenium pooled **250,000 cells** (125,000 Xenium + 125,000 Xenium MT, seed 17) × **377 shared genes**.
- **Tier 2 unregistered transfer (M5):** 9 coarse Visium/CytAssist + 15 fine Visium HD/Xenium assays across **6 cancer specimens**; **375 operator designs** (5 panel widths 16–256 × 5 seeds × 15 fine outputs), 48 withheld genes per design = **18,000 gene–design pairs**.
- **Tier 2 registered coarsening (M5b):** 3 native tissues (E13 embryo, human tonsil, human spleen) × 2 binning scales ($2\times 2$, $3\times 3$) × 2 overlap widths (40/80 of 200 genes; 160/120 hidden) × 5 spatial folds × 3 seeds = **180 designs** (**12,600 gene–design pairs per scale; 25,200 total**; **43,200 combined** with M5).
- **Tier 3 osteosarcoma spatial discovery (M6 & post-audit Diagnostic B):** **25 sections**, **52,846 spots**, **18 patients** (held-out RNA $r$ across all 18 patients); **18 patient–site units across 14 patients** in the primary-bone vs. lung-metastasis LOPO comparison.
- **Tier 3 independent bulk clinical cohorts (M6):** `TARGET-OS`: **86 patients** (29 deaths); `GSE21257`: **53 patients** (23 deaths; 34 five-year metastasis cases, of which 14 were already metastatic at diagnosis, vs. 19 controls).

### Data exclusions (explicitly pre-specified or transparently archived)
- **Paired RNA benchmark:** Two sections used during model development (human tonsil and mouse spleen) were excluded from the 12-section primary confirmation set (retained in archive).
- **M6 discovery fits:** 18 early pre-stabilization pilot fits on `GSE293065` were excluded from primary discovery summaries and retained in the repository record; all 75 stabilized `SMFVI-GF` fits reproduced bit-identically.
- **TARGET-OS clinical cohort:** 2 of 88 GDC STAR records lacked eligible survival follow-up and were excluded, leaving 86 patients; 3 discordant survival timestamps vs. secondary metadata are documented in `results/m6/CLINICAL_SOURCES.md`.
- **Atlas scaling:** Censored or resource-terminated runs (`G`: 8 GiB allocation guard, `P`: macOS host-pressure stop, `T`: 180 s external deadline) are explicitly reported as censored outcomes and never imputed or silently dropped.

### Lock, blinding & strict post-audit separation provenance
- **M6 clinical endpoint lock (TRUE prospective computational lock):** All eight 24-gene signed scores (6 spatial models + pseudobulk + proliferation) and `M6_PROTOCOL.md` were frozen in Git commit `55c2f396663a4775958309fb1d97ec4212200434` *prior to downloading or accessing* `TARGET-OS` or `GSE21257`, with fixed score directions never altered or re-tuned thereafter.
- **M5b registered protocol (NOT independent prospective registration):** `M5B_PROTOCOL.md` and M5b empirical results entered Git together in commit `b6064ba`. Zero-leakage masking was independently verified via extreme target-poisoning refits (`10^6` injected into all hidden entries on 180/180 designs producing bit-identical predictions), which verifies leakage isolation without claiming prospective preregistration.
- **Post-audit Diagnostics A & B (`results/post_audit/`):** Strictly separated from all locked `v1.0.0-rc1` artifacts (all 324 frozen files verified 100% unchanged by SHA-256) and labeled **"Post-audit diagnostic"** everywhere. Diagnostic A tested one zero-tuning stabilization on the 250k breast Xenium fit; Diagnostic B operated strictly on `GSE293065` discovery sections (`external_clinical_cohorts_accessed: false`) and never re-ran or re-tuned against `TARGET-OS` or `GSE21257`.

---

## 4. Statistical Methods & Multiple-Testing Control

| Analysis | Exact Statistical Test / Estimator | Uncertainty & Multiple-Testing Family | Assumptions & Caveats |
|---|---|---|---|
| Paired masked RNA (12 sections) | Exact two-sided paired sign-flip test on section-level means (equal section weights) | 10,000 section bootstrap 95% CIs; Holm–Bonferroni across all 20 family × endpoint contrasts | Exchangeable sign assumption; sections share study/species provenance. |
| External perturbation probes (258/276 runs) | Direct empirical group means; Spearman $\rho$ (descriptive, pooled across 162 simulated runs) | Pointwise $\le 0.015$ budget compliance check | Finite projected-gradient search yields a lower bound on the true supremum; raw vs. projected searches constrain distinct support sets. |
| Withheld protein alignment (4 tissues) | Out-of-fold spatial ridge within-tile Pearson $r$ vs. 199 within-$5\times 5$-subtile shuffles | 95th percentile local shuffle threshold per section | Passing local shuffle does not establish superiority over PCA or XY+depth baselines. |
| Unregistered transfer (M5, 6 specimens) | Cluster-level exact sign flips on equal-specimen means | 20,000 cluster bootstrap 95% CIs; Holm correction across 8 primary contrasts | Non-registered platforms measure different tissue sections; 0/18,000 pairs source-feasible. |
| Registered coarsening (M5b, 3 tissues × 2 scales) | Exact two-sided Wilcoxon signed-rank test across 5 spatial folds | Descriptive 95% fold bootstrap CIs; Holm families of 3 pooled-width contrasts (all 18 give Holm $P = 0.1875$) and separate 36 width-specific family (adjusted $P = 1$) | Minimum achievable two-sided exact $P$ for $n=5$ folds is $0.0625$; 0/25,200 pairs source-feasible. |
| GSE293065 site discrimination (14 patients / 18 units) | Leave-one-patient-out (LOPO) AUC & max individual state shift ($\max T$) | Exact two-sided randomization over all 3,360 pair-preserving allocations; Holm across 6 methods (`GF` canonical Holm $P = 0.0179$; $\max T$ $P = 0.326$) | Highly sensitive to discrete-graph boundary cutoff (34 tiny-degree spots; post-audit regularized $L_{\mathrm{reg}}$ LOPO AUC `0.7625`, $P = 0.189$ at $\lambda = 10^{-2}$). |
| External clinical survival (`TARGET-OS`, `GSE21257`) | Continuous univariate Cox proportional hazards (Efron ties) per 1 s.d. fixed-direction score | Two-sided Wald 95% CIs & $P$ values; Holm across secondary comparators; 1,000 expression-matched random gene sets per score × cohort (24 comparisons) | Retrospective cohorts; no primary clinical association established; no clinical utility supported. |
| External 5-year metastasis (`GSE21257`) | Fixed-direction ROC AUC (two-sided Mann–Whitney $U$) | 95% DeLong CIs; Holm correction across secondary comparators | 14 of 34 metastasis cases were already metastatic at diagnosis. |

---

## 5. Human Research Participants & Ethics

- **Secondary analysis only:** All human data (`GSE263333`, `GSE293065`, `GSE21257`, `TARGET-OS`, Zenodo cancer spatial datasets) are publicly available, de-identified datasets originally published under ethical approval and informed consent documented in their respective source publications.
- **No new recruitment or intervention:** No clinical intervention, patient randomization, or primary biospecimen collection was conducted in this study.
- **Required author action before submission:** Corresponding author must verify local institutional secondary-use review/exemption requirements, complete demographic/sex reporting caveats from source studies, and sign off on `AUTHOR_DECLARATIONS_AND_AI_DISCLOSURE.md`.
