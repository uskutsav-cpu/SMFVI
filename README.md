# SMFVI-GF · Gauge fixing for spatial multi-omics

A technical reference defines which part of a fitted decoder is reported as biology. This repository pairs the formal argument with tests of what the measurements and the trained model actually support.

[Manuscript](submission_pack/MANUSCRIPT_DRAFT.md) · [Figure map and legends](submission_pack/FIGURE_MAP.md) · [Provenance and limitations](PROVENANCE_AND_LIMITATIONS.md) · [Reporting notes](submission_pack/REPORTING_NOTES.md) · [MIT software licence](LICENSE)

## Run the examples

Use Python 3.10 or newer in a fresh environment from this checkout. The Git candidate is `v1.0.0-rc1`. The package keeps its existing version `1.0.0`.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pip install '.[tutorials]'
smfvi-gf info
smfvi-gf benchmark
```

Open [AnnData quickstart](tutorials/01_quickstart_anndata.ipynb) and [Gauge audit and registered super-resolution](tutorials/02_gauge_audit_and_superres.ipynb) in a Jupyter kernel using that environment. Both use generated inputs. See the [wheel receipt](results/release_install_verification.json) and [API guide](docs/M4B_SCVERSE_ATLAS.md).

Download the [offline explorer](results/SMFVI_GF_Explorer.html) and open it in a browser. The [M4a](results/SMFVI_GF_Explorer.html#tabM4a), [M4b](results/SMFVI_GF_Explorer.html#tabM4b), [M5](results/SMFVI_GF_Explorer.html#tabM5), [M5b](results/SMFVI_GF_Explorer.html#tabM5b) and [M6](results/SMFVI_GF_Explorer.html#tabM6) sections share one file.

## M1 and M3 · What centring identifies

The two formal sources contain 43 audited results. The reference mean is unique on the specified support. Biological accuracy depends on the reference and data. In 45 paired runs per regime GF lost to ridge on average in the linear simulation and won all 45 multiplicative comparisons.

In the [M3 audit](results/release_evidence.json), 258 external runs and 18 local controls made up the historical pool of 276. All projected probes were within 0.015 RMSE, nine gaps increased, and projection worsened mean linear-regime biological RMSE. The raw and projected probes constrain different observation sets.

## M4b · End-to-end scale

[Figure 11](results/figures/fig11_m4b_atlas_scaling.pdf) · [Timing, outcomes and previous attempts](docs/M4B_SCVERSE_ATLAS.md) · [Protocol](docs/RELEASE_PROTOCOL.md)

At 250,000 synthetic spots both historical GF times were flagged (224.33 s at 0.834 GiB and 204.38 s at 0.968 GiB). The first unflagged replay at that size took 179.32 s at 1.232 GiB. Input and embedding hashes matched at all four GF sizes. Across six methods and four sizes, 11 workflows completed. The replay recorded 9 allocation guards, 1 host-pressure stop and 3 timeouts.

The [Xenium check](results/real_gate/xenium.json) ran on 250,000 cells with 377 shared genes. The maximum technical mean was 2.38 × 10⁻⁷. **The training objective rose from 1.38 to 1.64 million.** The gate confirms finite execution and centring only. The [held-protein test](results/real_gate/protein.json) exceeded its local shuffle threshold in four sections. RNA PCA and coordinates plus depth beat GF in spleen and tonsil.

## M6 · Osteosarcoma micro-niches and prognosis

[Report](results/m6/REPORT.md) · [All estimates](results/m6/ESTIMATES.md) · [Figure 9](results/figures/fig9_m6_osteosarcoma.pdf) · [Offline Explorer](results/m6/Explorer.html) · [Protocol](M6_PROTOCOL.md) · [Reproduction](M6_REPRODUCE.md)

**The primary test did not establish a survival association.** We froze eight scores from GSE293065 in [commit 55c2f39](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434) before accessing either external cohort. All scores kept their original directions. The [signed weights](results/m6_locked_signatures.json) and [cohort checksums](results/m6_cohort_provenance.json) document the analysis.

| Question | SMFVI-GF result | Comparison |
|---|---|---|
| Can spatial states distinguish primary bone from lung metastasis in GSE293065? | Held-patient AUC **0.9375** in 14 patients, Holm P = 0.0179 | PCA scored 0.9250. The difference is one of 80 pairs. The largest single state shift did not pass the six-state test (P = 0.326). |
| Can the embeddings recover withheld RNA? | Mean r **0.1600** across 18 patients | PCA had the highest r (0.2155) and led in every patient. SpaMosaic also exceeded SMFVI-GF after correction. |
| Does the frozen score predict survival in TARGET-OS? | HR **1.17** per SD (95% CI 0.81–1.69), P = 0.395, fixed C = 0.540, 29 deaths in 86 patients | MEFISTO and MISO showed secondary associations after Holm correction. Neither replicated in GSE21257. |
| Does it distinguish five-year metastasis in GSE21257? | AUC **0.433** (95% CI 0.273–0.594), P = 0.431, 34 cases and 19 controls | Exact tie with scVI. Proliferation had the highest AUC (0.704). Fourteen cases already had metastasis at diagnosis. |

GSE21257 survival was also inconclusive (HR 0.96, P = 0.870). None of the 24 comparisons with 1,000 expression-matched gene sets per score and cohort passed Holm correction. A pre-lock change in graph normalization changed 11 of 25 SMFVI-GF patch maps. Only 11 of 24 signed markers were shared. The [sensitivity analysis](results/m6/REPORT.md#sensitivity-to-graph-construction) explains why organ-associated patterns warrant caution. These retrospective results do not support clinical use.

Download the [standalone HTML](results/m6/Explorer.html) and open it locally, or choose **Fig 9 · M6 osteosarcoma** in the [combined Explorer](results/SMFVI_GF_Explorer.html#tabM6). Browse the 25 tissue sections, compare all scores, switch between fixed survival groups and export the figure and aggregate tables offline.

[![Figure 9. Four matched tissue pairs, spatial comparisons, hazard ratios, survival curves, metastasis and random-gene controls](results/figures/fig9_m6_osteosarcoma.png)](results/figures/fig9_m6_osteosarcoma.pdf)

## M5 · Which hidden genes can a finer assay resolve?

[Results](results/m5/REPORT.md) · [Protocol and reproduction](M5_PROTOCOL.md) · [21 Lean proofs](formal/IdentifiabilityResolution.lean) · [Figure 8 (M5)](results/figures/fig8_m5_identifiability_resolution.pdf) · [Offline explorer](results/SMFVI_GF_Explorer.html#tabM5)

**The threshold counts independent measurements.** If the coarse assay determines the first $c$ modes and the overlap supplies the next $m$, the first $r$ modes are identifiable exactly when $m\ge\max(0,r-c)$. A mean and 15 independent contrasts resolve a 4 × 4 block. Repeating the mean never does. The [pre-training certificate](src/smfvi_ft/transferability.py) tests the actual operators, noise sensitivity and drift assumptions for a specified linear readout.

We held out 48 genes on each of 15 fine assay outputs from six specimens. Models saw only shared counts and physical coordinates on the fine side. At 256 shared genes, spatial Pearson r was **0.252 for SMFVI-GF**, **0.330 for panel ridge** and **0.250 for official SpaMosaic**. SMFVI-GF reached **0.161 within 55 µm squares** and **0.144 on the high-pass component**. Panel ridge had higher raw r than the full neural field in all six specimens. None of the eight paired contrasts cleared the Holm threshold. These unregistered assays test prediction on 16 µm Visium HD or 12 µm Xenium analysis grids. They cannot establish exact subspot reconstruction.

Run `python scripts/m5_certificate.py --demo` to try the certificate without an atlas. For your own count panels, use [the visible-input format](M5_PROTOCOL.md#check-a-new-panel-without-a-training-run). Read the source feasibility check alongside the operator result. Under the illustrated budgets, 361 of 375 regional operators passed. The least source residual was 0.167, above the assumed 0.05. As a result, 0 of 18,000 gene–design pairs passed both checks. The calculation does not guarantee neural prediction accuracy.

[![M5 Figure 8. Identifiability, synthetic and real transfer scores, and held-out expression maps](results/figures/fig8_m5_identifiability_resolution.png)](results/figures/fig8_m5_identifiability_resolution.svg)

## M5b · Registered coarsening at 2×2 and 3×3

[Protocol and full results](M5B_PROTOCOL.md) · [Figure 8b](results/figures/fig8b_m5b_registered_superres.pdf) · [Offline marker maps](results/SMFVI_GF_Explorer.html#tabM5b) · [Runs](results/m5b_registered_superres_runs.csv) · [Paired tests](results/m5b_registered_superres_stats.json) · [Certificate comparison](results/m5b_registered_vs_unregistered_certificate.csv)

**Shared genes helped recover detail beyond coarse interpolation.** We hid 160 or 120 of 200 genes on native E13 embryo, tonsil and spleen grids. Only the training regions contributed to coarse counts. Each of 180 designs had an independent refit with all hidden entries set to one million. Every prediction stayed identical.

| Study | Coarse r | Ridge r | Original SMFVI r | GF r | Operator pass | Certified gene–design pairs |
|---|---:|---:|---:|---:|---:|---:|
| M5 unregistered | — | 0.330 | — | 0.252 | 361/375 | 0/18,000 |
| M5b registered 2×2 | 0.177 | 0.370 | 0.468 | 0.413 | 50/90 | 0/12,600 |
| M5b registered 3×3 | 0.153 | 0.280 | 0.458 | 0.394 | 0/90 | 0/12,600 |

M5 reports r at 256 shared genes and certificates over five widths. M5b averages 20% and 40% overlap and uses the [multiscale bridge](src/smfvi_ft/model_smfvi_gf.py) via `SMFVI_GF.registered_superres(overlap_dim, out_dim)`. Its spatial r exceeded ridge in E13 and tonsil, and fell below ridge in spleen. Original SMFVI led on spatial r in all six comparisons. The bridge had the lowest H₁ distance in five. No paired difference cleared the Holm threshold. Source residuals ruled out the assumed noise budget in both studies. The cohorts, models and panels differ, so the change in ranking cannot be attributed to registration alone. All 18 pooled-width spatial-r comparisons had Holm P = 0.1875 within three-comparator families. Zero of 25,200 gene–design pairs were source-feasible.

[![Figure 8b. Transfer checks, paired tissue scores and held-out IGKC and Myh3 maps](results/figures/fig8b_m5b_registered_superres.png)](results/figures/fig8b_m5b_registered_superres.svg)

## M4a · Sparse diffusion and C1 preservation

[Measurements and trade-offs](results/m4a/REPORT.md) · [Method and commands](M4A_PROTOCOL.md) · [Figure 10](results/figures/fig10_m4a_sparse_scaling.pdf) · [Offline explorer](results/SMFVI_GF_Explorer.html#tabM4a)

`from smfvi_ft import SMFVI_GF` selects the C1-guardrailed paired model. For fully observed integration, use `model.fit_integration(...).embedding`. The original M1 encoder output remains available as `.latent`. Global batch HSIC requires `c1_guardrail=False`.

On four human organs, the new companion-based readout passed both preservation criteria on **5/5 seeds**. With the M1 encoder settings it retained 103.2% of the reference biology score and 94.9% of marker R². The plain public constructor also passed **5/5** (104.0% and 94.5%). The historical C1 latent retained 100.5% and 55.9%, respectively, and passed **0/5**. The new readout reduced batch mixing. Protein PCA alone also passed. The readout was designed after observing the marker failure on this fully observed cohort.

In the 12 sections held out of model development, GF retained all **20/20** primary wins against the five official M2 families (Holm-adjusted p = 0.00977). The optional Laplacian penalty lowered H₁ distance from 10.49 to 9.82 and increased fine r from 0.1404 to 0.1421, but worsened RMSE from 1.0938 to 1.0965. It remains off. SpaMosaic still had the lower H₁ distance (6.88). MEFISTO retained its advantage on within-slide patient tile RMSE (0.3106 versus 0.3144).

The [sparse operator](src/smfvi_ft/sparse_diffusion.py) applies degree-$p$ Chebyshev heat in $O(pNkd)$ work and $O(Nk+Nd)$ inference storage for $d$ channels. Select `diffusion="chebyshev"` for heat. Single-section RNA prediction keeps the validated directed one-step expert in CSR. At **100,000 synthetic spots** with 20 neighbors, [single-thread Apple M1 measurements](results/m4a/scaling_summary.csv) gave a median of **1.292 s** for heat and **2.603 s** including graph construction. The graph occupied 24.16 MiB. Heat time scaled with a log–log slope of 1.023 over eight sizes (linear R² = 0.9987). The largest absolute error against an independent matrix exponential at 100,000 spots was 1.56 × 10⁻¹⁵ or less across all 24 channels. These timings exclude training, exact C1 search and persistent homology.

[![Figure 10. Time, memory, storage, neighborhood size, heat convergence and cross-organ preservation](results/figures/fig10_m4a_sparse_scaling.png)](results/figures/fig10_m4a_sparse_scaling.svg)

## Milestone 2 · Official spatial multi-omics benchmarks

[Results and uncertainty](results/m2/REPORT.md) · [Offline explorer](results/m2/Explorer.html) · [Protocol and cache loading](M2_PROTOCOL.md) · [Baseline registry](baselines_registry.json)

Five official method families cover 14 paired sections, three fully observed integration cohorts and two spatial holdouts across 18 patient groups. The primary paired comparison excludes the two development tissues. The report distinguishes native missing-view methods, external readouts and stress tests. Earlier tables retain their original local baseline labels.

## Repository Structure

- `PAPER_BLUEPRINT.md` — historical study notes. Use the [release draft](submission_pack/MANUSCRIPT_DRAFT.md) for submission.
- `audit_patient_collapse.md` — Phase 0 forensic audit of the 20,000× spatial variance collapse on GSE293065 (18 patients / 25 sections).
- `formal/GaugeIdentifiability.lean` — Lean 4.15 machine-checked proofs (**22 theorems: 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms**) covering Continuous Affine Gauge Non-Identifiability ($\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$), Nonlinear Counterfactual Gauge Theory ($\mathcal{G}_{\text{nl}}$, fiberwise latent diffeomorphisms $\mathcal{G}_{\text{diff}}$, pointwise weighted C2-NL, rank-$R$ separable interaction certification, marginal vs. pointwise separation, injective link lifting, canonical orbit projection, exact Lipschitz $\epsilon$-stability), and **Milestone 3 Universal Black-Box, Foundation Context-Token & Low-Pass Collapse Certificates** (`blackbox_readout_gauge_invariance_and_shift`, `foundation_context_token_gauge_ambiguity`, `blackbox_canonical_c2nl_rescue_certificate`, `lowpass_collapse_preserves_coarse_destroys_fine`).
- `formal/IdentifiabilityResolution.lean` and `src/smfvi_ft/transferability.py` implement the M5 resolution law, finite-noise limit and conditional transfer certificate.
- `src/smfvi_ft/` — Core PyTorch implementation of `SMFVI-GF` (`model_smfvi_gf.py`), continuous & nonlinear gauge orbit / $\Delta_{\text{ID}}$ auditor (`gauge_theory.py`), **universal black-box counterfactual gauge auditor & multiscale topology collapse census** (`blackbox_audit.py`), scale-resolved spatial-feature topology (`spatial_topology.py`), programmatic M1 & M3 official provenance auditor (`provenance.py`), local M1 comparators (`baselines.py`), and evaluation metrics (`metrics.py`).
- `scripts/` — Phase 0–5 and M1 through M6 experiments, official-model workers, publication figures and offline explorer builders.
- `results/m1/` — Milestone 1 forensic hardening outputs (two-regime confounding, untouched 12-tissue confirmation, programmatic M1 baseline provenance + M3 companion official audit, and decomposed scIB guardrails).
- `results/m2/` — Official benchmarks, four publication figures in `results/figures/m2_*`, and cache readers in `src/smfvi_ft/m2/`. The `scripts/m2_*.py` scripts reproduce the analyses.
- `results/m3/` — external representation audits, perturbations and simulation outcomes. See the [corrected denominators](PROVENANCE_AND_LIMITATIONS.md).
- `results/m4a/` — Coupled graph timings, dense references, C1 controls, paired replay, Laplacian ablation and the frozen file manifest.
- `results/m5/` — Phase grids, 560 real designs, 3,995 method evaluations, per-gene scores, canaries, [official SpaMosaic provenance](results/m5/baseline_provenance_audit.json) and marker maps.
- `results/m5b/` — Registered pre-training checks, poisoned refits, gene scores, native marker maps and the [M5b release hashes](results/m5b/SHA256SUMS).
- `results/m6/` — GSE293065 spatial atlas, full-section benchmark, validation tables, matched controls and [clinical source notes](results/m6/CLINICAL_SOURCES.md). The corresponding analyses are in `src/smfvi_ft/m6/` and `scripts/m6_*`.
- `results/figures/` — repository Figures 1–11, including 8b, and four M2 panels. The submission [figure map](submission_pack/FIGURE_MAP.md) uses independent numbering.
- `results/SMFVI_GF_Explorer.html` — Self-contained interactive results dashboard with embedded vector figures (`fig1`–`fig9`), sortable Phase 0–5, M1, M2, M3 Field-Wide Blind-Spot Audit and M4a measurement tables, official provenance checksums, M5 spatial maps and interactive certificates, M5b registered marker maps and paired results, M6 tissue maps and clinical comparisons, and all 43 Lean 4.15 proofs.
- `tests/test_m6_*.py` — Locked discovery inputs, patient separation, clinical readers, numerical agreement, matched gene sets, figures and both offline Explorers.
- `tests/m5b/test_smfvi_ft_integrity.py` — Masking, sparse bridge, paired results, certificate and offline figure checks alongside the frozen top-level suite.
- `tests/test_m5_*.py` — Resolution proofs, spectral bounds, poisoned targets, physical grids, paired inference and offline result files.
- `tests/test_m4a_*.py` — Sparse and dense equivalence, autograd, a live 100,000-spot test, C1 controls, matched statistics, single-thread settings and offline assets.
- `tests/test_smfvi_ft_integrity.py` — Automated exit-gate suite verifying Lean 4.15 machine-checking (22/22 theorems), zero-leakage splits, affine/nonlinear/black-box gauge invariance, pointwise C2-NL, topology non-triviality, M1 provenance & scIB guardrails, M3 zero-proxy official provenance & Nicheformer checksum, 276/276 C2-NL Lipschitz rescue, 6/6 real-tissue fine-scale wins, and bit-level seed reproducibility.

## Verification

The [M4a protocol](M4A_PROTOCOL.md#reproduce) lists the original atlas and paired workspaces required by the unified M1–M4a tests. The M4a checks can also run from a checkout with the [shared dependencies](m2-requirements.txt).

```bash
# Check the 22 gauge and 21 resolution results with Lean 4.15
export ELAN_TOOLCHAIN=leanprover/lean4:v4.15.0
lean -DwarningAsError=true formal/GaugeIdentifiability.lean
lean -DwarningAsError=true formal/IdentifiabilityResolution.lean
shasum -a 256 -c results/m4a/frozen.sha256
shasum -a 256 -c results/m5/SHA256SUMS
shasum -a 256 -c results/m5b/SHA256SUMS
shasum -a 256 -c results/m6/SHA256SUMS
python release/release_evidence.py --check
python release/release_checks.py
python m4b_verify_install.py --spatialdata

# Check M6 from the tracked evidence in a full clone
PYTHONPATH=src python -W error scripts/m6_replay.py --refit-states

# Run all integrity, leakage, provenance and results checks
PYTHONPATH=src python -m pytest -q -W error

# Also require every fitted model file from the local M2 cache
PYTHONPATH=src M2_REQUIRE_CACHE=1 python -m pytest -q -W error
```
