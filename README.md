# Three-Tier Identifiability, Certification & Audit Framework for Spatial Multi-Omics (`SMFVI` / `smfvi_audit`)

[![Lean 4.15 Verified](https://img.shields.io/badge/Lean%204.15-52%20theorems%20%7C%200%20sorry%20%7C%200%20warnings-006F68)](formal/HierarchySeparation.lean)
[![License: MIT](https://img.shields.io/badge/License-MIT-142F41.svg)](LICENSE)
[![Release Tag](https://img.shields.io/badge/Release-v1.0.0--nmi--submission-0B5D7A)](submission_pack/nmi/SMFVI-GF-NMI-Article.pdf)

**Separating decoder identifiability, measurement recovery and biological transfer in spatial multi-omics.**

Foundation models and neural fields for spatial multi-omics routinely output counterfactual "batch-corrected" or "super-resolved" molecular fields, yet strong observational fit cannot distinguish biological signal from technical confounding, unresolved spatial modes, or brittle downstream transfer. This repository pairs a **machine-checked three-tier identifiability hierarchy** (52 Lean 4.15 theorems, zero `sorry`, standard axioms only), a **model-agnostic Python/CLI audit toolkit (`smfvi_audit`)** runnable on frozen embeddings from any spatial AI model (`Nicheformer`, `scVI`, `SpaMosaic`, `MEFISTO`, `SpatialGlue`, `MISO`, `PCA`, etc.), and a controlled gauge-fixed sparse neural field testbed (**`SMFVI-GF`**).

### Nature Machine Intelligence Submission Pack (`submission_pack/nmi/`)
- **Article PDF:** [SMFVI-GF-NMI-Article.pdf](submission_pack/nmi/SMFVI-GF-NMI-Article.pdf) ([LaTeX source](submission_pack/nmi/manuscript_nmi.tex) · [BibTeX](submission_pack/nmi/references_nmi.bib))
- **Extended Data PDF:** [SMFVI-GF-NMI-ExtendedData.pdf](submission_pack/nmi/SMFVI-GF-NMI-ExtendedData.pdf) ([LaTeX source](submission_pack/nmi/extended_data_nmi.tex))
- **Editorial & Compliance Documents:** [Cover letter](submission_pack/nmi/COVER_LETTER_NMI.md) · [Reporting Summary draft](submission_pack/nmi/REPORTING_SUMMARY_NMI_DRAFT.md) · [Author declarations & AI disclosure](submission_pack/nmi/AUTHOR_DECLARATIONS_AND_AI_DISCLOSURE.md) · [bioRxiv & Zenodo checklist](submission_pack/nmi/BIORXIV_AND_ZENODO_CHECKLIST.md) · [Main & Extended figure map](submission_pack/nmi/MAIN_AND_EXTENDED_FIGURE_MAP.csv)
- **Archived v1.0.0-rc1 Review Draft:** [MANUSCRIPT_DRAFT.md](submission_pack/MANUSCRIPT_DRAFT.md) · [PROVENANCE_AND_LIMITATIONS.md](PROVENANCE_AND_LIMITATIONS.md) · [Offline Explorer](results/SMFVI_GF_Explorer.html) · [MIT License](LICENSE)

---

## The Three-Tier Identifiability & Certification Hierarchy

| Tier | Mathematical Object | Lean 4.15 Proofs | `smfvi_audit` Entrypoint | Primary Empirical Reality |
|---|---|---|---|---|
| **Tier 1 · Decoder Gauge** | Pointwise reference-bank centering (`C2-NL`): $\sum_{h \in H_{\mathrm{ref}}} w_h T(z,h) = 0$ | **22 theorems** ([GaugeIdentifiability.lean](formal/GaugeIdentifiability.lean)) | `project_c2nl_readout`, `audit_gauge_perturbation` | 258 external probes across 9 models: gap drops `0.1193 -> 0.0127` RMSE (all $\le 0.015$, 9 increased); biological RMSE **worsens** in linear confounding (`0.724 -> 0.752`) and improves in multiplicative (`1.033 -> 0.978`). |
| **Tier 2 · Measurement & Source Feasibility** | Fibre law $\ker A \subseteq \ker T$, sharp phase transition $m_\star = \max(0, r - c)$, source test $\min_{\|x\|\le R}\|Ax-y\|_2 \le \epsilon$ | **21 theorems** ([IdentifiabilityResolution.lean](formal/IdentifiabilityResolution.lean)) | `certify_linear_resolution` | **0/18,000** unregistered (M5) and **0/25,200** registered (M5b) gene–design pairs are source-feasible; simple panel ridge (`0.330`) and `Original SMFVI` lead real spatial $r$. |
| **Tier 3 · OOD, Graph & Clinical Transfer** | Atlas convergence, Lipschitz graph normalization $L_{\mathrm{reg}}(\lambda)$, pre-locked external endpoints | **9 separation theorems** ([HierarchySeparation.lean](formal/HierarchySeparation.lean)) | `audit_graph_stability` | Real 250k Xenium loss exploded `1.38 -> 1,642,688` (resolved post-audit to `1.14`); osteosarcoma graph ARI `0.349 -> 1.000` under $L_{\mathrm{reg}}$ (AUC `0.7625`); pre-locked clinical survival null (`TARGET-OS` HR `1.17`, `GSE21257` HR `0.96`). |

---

## 5-Line Model-Agnostic Audit Quickstart (`smfvi_audit`)

Install from this checkout (Python $\ge 3.10$, single-threaded guards enabled automatically on import):

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -m pip install '.[tutorials]'
```

Run all three tiers on frozen embeddings (`numpy.ndarray`, `torch.Tensor`, `AnnData`, or `SpatialData`) from any spatial model (`scVI`, `Nicheformer`, `SpaMosaic`, `PCA`, etc.):

```python
import smfvi_audit as sa

gauge_rep = sa.audit_gauge_perturbation(embeddings, conditions, targets, eps_budget=0.015)
proj_rep  = sa.project_c2nl_readout(decoder_fn, embeddings, ref_conditions)
res_cert  = sa.certify_linear_resolution(A_operator, T_target, y_source, radius=1.0, noise_budget=0.05)
graph_rep = sa.audit_graph_stability(coords, embeddings, perturbation_eps=1e-6, n_states=6)
print(gauge_rep.projected_gap_rmse, res_cert.failure_reason, graph_rep.partition_ari_reg_vs_reg_perturbed)
```

Equivalent standalone CLI commands (each supports `--demo` or user `.npz`/`.h5ad` inputs):

```bash
smfvi-gf info
smfvi-gf audit-gauge --demo
smfvi-gf certify-resolution --demo
smfvi-gf audit-graph --demo
smfvi-gf benchmark
```

Interactive tutorials (all verified in an isolated clean wheel install):
- [01_quickstart_anndata.ipynb](tutorials/01_quickstart_anndata.ipynb) — `AnnData` & `SpatialData` interface for `SMFVI-GF`
- [02_gauge_audit_and_superres.ipynb](tutorials/02_gauge_audit_and_superres.ipynb) — Tier 1 gauge auditing and Tier 2 registered super-resolution checks
- [03_audit_any_spatial_model.ipynb](tutorials/03_audit_any_spatial_model.ipynb) — Applying `smfvi_audit` directly to arbitrary frozen embeddings

---

## Honest Empirical Summary (Locked Results & Strictly Separated Post-Audit Diagnostics)

All locked `v1.0.0-rc1` negative and boundary results remain **100% unmodified** (324 SHA-256 frozen files verified intact). Post-audit root-cause diagnostics live strictly under `results/post_audit/` and `scripts/post_audit_*.py` and never touch the locked external clinical cohorts (`TARGET-OS`, `GSE21257`).

| Study / Tier | Primary Locked Finding (`v1.0.0-rc1`) | Boundary / Negative Result & Post-Audit Diagnostic | Source & Artifacts |
|---|---|---|---|
| **M1 · Confounding simulations** | Multiplicative confounding: `SMFVI-GF` biological RMSE **0.745** vs. spatial ridge **0.983** (**45/45** wins). | Linear confounding: spatial nuisance ridge (**0.541**) beat `SMFVI-GF` (**0.550**; GF won **7/45** pairs). | [Main Fig. 1](submission_pack/nmi/figures/Fig1_NMI.pdf) · [Evidence ledger](results/release_evidence.json) |
| **M3 · 258-probe field audit** | Retraining-free `C2-NL` cuts mean perturbation gap **0.1193 -> 0.0127** RMSE across 9 external models (276 pool w/ 18 controls: `0.1202 -> 0.0126`); **all $\le 0.015$**. | **9** individual gaps increased; simulated biological RMSE **rose** `0.724 -> 0.752` in linear confounding (`1.033 -> 0.978` multiplicative; 54 runs each); gap vs. bio RMSE Spearman $\rho = 0.434$. | [Main Fig. 1](submission_pack/nmi/figures/Fig1_NMI.pdf) · [Extended Data Fig. 7](results/figures/fig7_m3_field_blind_spot_audit.pdf) |
| **M2 & M4a · Paired masked RNA & topology** | Across 12 primary paired multi-omics sections, `SMFVI-GF` won **20/20** contrasts vs. 5 official families (**Holm $P = 0.00977$**; RMSE 1.0938, spatial $r$ 0.2512). | `SpaMosaic` beat GF on fine-band $H_1$ loop distance (**6.88** vs. **10.49**); `MEFISTO` edged GF on within-patient tile RMSE (**0.3106** vs. **0.3144**); 4-organ C1 latent failed marker $R^2$ (**55.9%**, 0/5 seeds; companion readout passes 5/5 at 94.9% with iLISI `0.184 -> 0.000`). | [Main Fig. 2](submission_pack/nmi/figures/Fig2_NMI.pdf) · [M4a Report](results/m4a/REPORT.md) · [M2 Report](results/m2/REPORT.md) |
| **M4b · Atlas scaling & protein gate** | 250k synthetic spots completed unflagged quiet replay in **179.32 s** at **1.232 GiB** (1-thread Apple M1; 100k CSR+Chebyshev operator in 2.603 s, 24.16 MiB). All 4 withheld-protein sections beat 95th-pct local shuffle (`0.069–0.152`). | Real 250k × 377 breast Xenium locked run satisfied `C2-NL` (`2.38e-7`) **yet loss exploded `1.38 -> 1,642,688`** (alignment `1,642,389`, MSE `1.44`, 177.73 s, 1.019 GiB). PCA & XY+depth beat GF on protein alignment in spleen and tonsil. | [Main Fig. 3](submission_pack/nmi/figures/Fig3_NMI.pdf) · [xenium.json](results/real_gate/xenium.json) · [protein.json](results/real_gate/protein.json) |
| **Post-Audit Diagnostic A (Xenium)** | *Strictly post-audit:* instrumented run reproduced locked Xenium bit-for-bit; identified **scale-unconstrained semi-gradient radial blowup under decoder `LayerNorm`** ($\|z\|_2: 6.99 \to 60{,}430$). | One zero-tuning fix (unit-norm anchor + `0.005` unit-scale prior) restored monotonic convergence (**loss `1.32 -> 1.14`**, MSE `1.12`, $\|z\|_2 = 4.47$, `C2-NL` `4.77e-7`, tech contrast `0.782`, 127.97 s, 0.816 GiB). | [xenium_diagnosis_summary.json](results/post_audit/xenium_diagnosis/xenium_diagnosis_summary.json) · [Script](scripts/post_audit_xenium_diagnosis.py) |
| **M5 · Unregistered transfer** | Sharp rank transition $m_\star = \max(0, r - c)$ verified; 361/375 operators met nominal bound ($\le 0.25$). | **0/18,000** source-feasible pairs (min residual `0.167 > 0.05`); at 256 genes, panel ridge (**0.330**) and no-graph GF (**0.281**) beat full GF (**0.252**) in all 6 specimens (`SpaMosaic` 0.250). | [Main Fig. 4](submission_pack/nmi/figures/Fig4_NMI.pdf) · [M5 Report](results/m5/REPORT.md) · [M5 Protocol](M5_PROTOCOL.md) |
| **M5b · Registered 2×2 & 3×3 coarsening** | 180/180 leakage-poisoning checks identical; GF beat coarse interpolation and had lowest $H_1$ in 5/6 rows. | **0/25,200** source-feasible pairs (0/12,600 per scale); `Original SMFVI` led all 6 spatial-$r$ rows; ridge beat GF in spleen; all 18 pooled-width contrasts **Holm $P = 0.1875$** (3-comparator families). | [Main Fig. 5](submission_pack/nmi/figures/Fig5_NMI.pdf) · [M5b Protocol](M5B_PROTOCOL.md) · [M5b Stats](results/m5b_registered_superres_stats.json) |
| **M6 · Osteosarcoma discovery & locked clinical transfer** | `GSE293065` canonical LOPO site AUC **0.9375** (Holm $P = 0.0179$) vs. PCA **0.925**; 8 signed scores frozen in [commit 55c2f39](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434) before clinical cohort access. | PCA beat GF on held-out RNA $r$ in **18/18** patients (`0.2155` vs. `0.1600`); earlier degree cutoff affected 34 spots / 11 sections (**ARI `0.349`**, AUC `0.8125`). **Locked clinical null:** `TARGET-OS` HR **1.17** ($P = 0.395$), `GSE21257` HR **0.96** ($P = 0.870$), 5-yr metastasis AUC **0.433** vs. proliferation **0.704**. | [Main Fig. 6](submission_pack/nmi/figures/Fig6_NMI.pdf) · [M6 Report](results/m6/REPORT.md) · [M6 Protocol](M6_PROTOCOL.md) · [M6 Reproduce](M6_REPRODUCE.md) |
| **Post-Audit Diagnostic B (Graph)** | *Strictly post-audit on `GSE293065` only (`TARGET-OS`/`GSE21257` untouched):* 27/34 tiny-degree spots had normal `100 µm` spacing with underflowing Gaussian affinities (`1.22e-81`–`1.78e-13`), creating an $\mathcal{O}(1)$ jump $\|S_{\mathrm{canon}} - S_{\mathrm{prior}}\|_2 = 1.000$. | Canonical self-loop regularized Laplacian $L_{\mathrm{reg}}(\lambda)$ lifts 25-section perturbation **ARI `0.349 -> 1.000`** (0/25 sections changed, 24/24 markers preserved) at fixed $\lambda \in \{10^{-2}, 10^{-1}\}$, while post-audit LOPO site AUC drops to **0.7625** ($P = 0.189$) and **0.7000** ($P = 0.178$). | [graph_stability_summary.json](results/post_audit/graph_stability/graph_stability_summary.json) · [Script](scripts/post_audit_graph_stability.py) |

---

## Formal Verification in Lean 4.15 (52 Theorems, 0 `sorry`, Standard Axioms Only)

All three Lean 4.15.0 files are self-contained (zero Mathlib or external dependencies) and compile with `-DwarningAsError=true` using only Lean core axioms (`propext`, `Quot.sound`, `Classical.choice`; audited in [lean_axiom_audit.json](results/post_audit/lean_axiom_audit.json)):

- [formal/GaugeIdentifiability.lean](formal/GaugeIdentifiability.lean) — **22 locked theorems** (unchanged from `v1.0.0-rc1`): affine & nonlinear functional gauge orbits, latent diffeomorphisms, pointwise `C2-NL` uniqueness, canonical orbit projection, Lipschitz $\epsilon$-stability, black-box foundation context-token orbits, and multiscale low-pass collapse.
- [formal/IdentifiabilityResolution.lean](formal/IdentifiabilityResolution.lean) — **21 locked theorems** (unchanged from `v1.0.0-rc1`): observation fibre criterion, kernel characterization $\ker A \subseteq \ker T$, sharp resolution phase transition $m_\star = \max(0, r - c)$, noisy block thresholds, and conditional linear transfer certificates.
- [formal/HierarchySeparation.lean](formal/HierarchySeparation.lean) — **9 new separation theorems**: reference-weight dependence, off-support non-identifiability, $\mathrm{Tier\ 1} \not\Rightarrow \mathrm{Tier\ 2}$, necessity of source feasibility, $\mathrm{Tier\ 1} \wedge \mathrm{Tier\ 2} \not\Rightarrow \mathrm{Tier\ 3}$, and strict three-tier hierarchy separation.

```bash
export ELAN_TOOLCHAIN=leanprover/lean4:v4.15.0
lean -DwarningAsError=true formal/GaugeIdentifiability.lean
lean -DwarningAsError=true formal/IdentifiabilityResolution.lean
lean -DwarningAsError=true formal/HierarchySeparation.lean
```

---

## Full Verification & Reproducibility Commands

Download the standalone [offline explorer](results/SMFVI_GF_Explorer.html) ([M4a](results/SMFVI_GF_Explorer.html#tabM4a), [M4b](results/SMFVI_GF_Explorer.html#tabM4b), [M5](results/SMFVI_GF_Explorer.html#tabM5), [M5b](results/SMFVI_GF_Explorer.html#tabM5b), [M6](results/SMFVI_GF_Explorer.html#tabM6)) or [M6 Explorer](results/m6/Explorer.html) to browse interactive figures and tables offline. See [M4A_PROTOCOL.md](M4A_PROTOCOL.md), [M2_PROTOCOL.md](M2_PROTOCOL.md), [docs/M4B_SCVERSE_ATLAS.md](docs/M4B_SCVERSE_ATLAS.md), [docs/RELEASE_PROTOCOL.md](docs/RELEASE_PROTOCOL.md), and [results/m6/CLINICAL_SOURCES.md](results/m6/CLINICAL_SOURCES.md) for full data and environment specifications.

```bash
# 1. Verify all 324 frozen SHA-256 artifacts (198 M1–M4a + 27 M5 + 10 M5b + 89 M6)
shasum -a 256 -c results/m4a/frozen.sha256
shasum -a 256 -c results/m5/SHA256SUMS
shasum -a 256 -c results/m5b/SHA256SUMS
shasum -a 256 -c results/m6/SHA256SUMS

# 2. Run release evidence, core Lean, M4b replay, and real-gate integrity suite
python release/release_evidence.py --check
python release/release_checks.py

# 3. Verify all three Lean 4.15 files (52 theorems, 0 warnings, 0 sorry)
ELAN_TOOLCHAIN=leanprover/lean4:v4.15.0 lean -DwarningAsError=true \
  formal/GaugeIdentifiability.lean formal/IdentifiabilityResolution.lean formal/HierarchySeparation.lean

# 4. Run full unified pytest suite with warnings as errors
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
PYTHONPATH=src python -m pytest -q -W error

# 5. Verify isolated wheel install + SpatialData + tutorials (without touching release receipt)
python m4b_verify_install.py --spatialdata --receipt results/post_audit/nmi_install_verification.json
```

### Repository Structure
- `src/smfvi_audit/` — Model-agnostic three-tier audit toolkit (`project_c2nl_readout`, `audit_gauge_perturbation`, `certify_linear_resolution`, `audit_graph_stability`), re-exported via `src/smfvi_gf/audit_api.py` and CLI subcommands in `src/smfvi_gf/cli.py`.
- `src/smfvi_gf/` & `src/smfvi_ft/` — Gauge-fixed sparse neural field (`SMFVI-GF`), CSR Chebyshev diffusion (`sparse_diffusion.py`), black-box gauge auditor (`blackbox_audit.py`), and Tier 2 transfer certificates (`transferability.py`).
- `formal/` — Lean 4.15 formal proofs (`GaugeIdentifiability.lean`, `IdentifiabilityResolution.lean`, `HierarchySeparation.lean`).
- `results/post_audit/` & `scripts/post_audit_*.py` — Strictly separated post-audit Xenium convergence diagnosis, `GSE293065` graph stability analysis, Lean axiom audit receipt, and NMI wheel verification receipt.
- `submission_pack/nmi/` — Complete *Nature Machine Intelligence* LaTeX manuscript, Extended Data, 6 regenerated vector Main Figures (`Fig1_NMI.pdf`–`Fig6_NMI.pdf`), cover letter, reporting summary draft, author declarations/AI disclosure, bioRxiv/Zenodo checklist, and figure manifest CSV.
- `results/m1/`–`results/m6/`, `results/m4a/`, `results/m5b/`, `results/real_gate/` — Locked empirical records and SHA-256 manifests (`m4a/frozen.sha256`, `m5/SHA256SUMS`, `m5b/SHA256SUMS`, `m6/SHA256SUMS`).
- `tests/` — Automated integrity, zero-leakage, provenance, `smfvi_audit`, post-audit diagnostic, and release-candidate verification suites (`m2-requirements.txt`, [baselines_registry.json](baselines_registry.json)).
