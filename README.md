# SMFVI: Continuous Neural Fields and Spatially Conditioned Variational Inference for Heterogeneous Multi-Omics Integration and Reconstruction

Unified mathematical and computational framework resolving the three conflicting evaluation objectives in spatial multi-omics neural fields—**reconstruction accuracy**, **biological preservation under confounding**, and **heterogeneous multi-platform scaling**—via **Continuous, Nonlinear & Universal Black-Box Counterfactual Gauge Theory** (**22 theorems machine-checked in Lean 4.15**) and **Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$**.

Includes the **Milestone 3 Field-Wide Blind-Spot Audit** across **9 official published models spanning all 6 major 2024–2026 spatial AI paradigms** with zero proxy substitutions (`scvi-tools` [`scVI`, `totalVI`, `MultiVI`], `mofapy2` [`MEFISTO`], `SpatialGlue` / `SpatialGlue_3M`, `SpaMosaic`, `MISO`, and pretrained 110M-cell `theislab/Nicheformer`).

## M4a · Sparse diffusion and C1 preservation

[Measurements and trade-offs](results/m4a/REPORT.md) · [Method and commands](M4A_PROTOCOL.md) · [Figure 8](results/figures/fig8_m4a_sparse_scaling.pdf) · [Offline explorer](results/SMFVI_GF_Explorer.html)

`from smfvi_ft import SMFVI_GF` selects the C1-guardrailed paired model. For fully observed integration, use `model.fit_integration(...).embedding`. The original M1 encoder output remains available as `.latent`. Global batch HSIC requires `c1_guardrail=False`.

On four human organs, the new companion-based readout passed both preservation criteria on **5/5 seeds**. With the M1 encoder settings it retained 103.2% of the reference biology score and 94.9% of marker R². The plain public constructor also passed **5/5** (104.0% and 94.5%). The historical C1 latent retained 100.5% and 55.9%, respectively, and passed **0/5**. The new readout reduced batch mixing. Protein PCA alone also passed. The readout was designed after observing the marker failure on this fully observed cohort.

In the 12 sections held out of model development, GF retained all **20/20** primary wins against the five official M2 families (Holm-adjusted p = 0.00977). The optional Laplacian penalty lowered H₁ distance from 10.49 to 9.82 and increased fine r from 0.1404 to 0.1421, but worsened RMSE from 1.0938 to 1.0965. It remains off. SpaMosaic still had the lower H₁ distance (6.88). MEFISTO retained its advantage on within-slide patient tile RMSE (0.3106 versus 0.3144).

The [sparse operator](src/smfvi_ft/sparse_diffusion.py) applies degree-$p$ Chebyshev heat in $O(pNkd)$ work and $O(Nk+Nd)$ inference storage for $d$ channels. Select `diffusion="chebyshev"` for heat. Single-section RNA prediction keeps the validated directed one-step expert in CSR. At **100,000 synthetic spots** with 20 neighbors, [single-thread Apple M1 measurements](results/m4a/scaling_summary.csv) gave a median of **1.292 s** for heat and **2.603 s** including graph construction. The graph occupied 24.16 MiB. Heat time scaled with a log–log slope of 1.023 over eight sizes (linear R² = 0.9987). The largest absolute error against an independent matrix exponential at 100,000 spots was 1.56 × 10⁻¹⁵ or less across all 24 channels. These timings exclude training, exact C1 search and persistent homology.

[![Figure 8. Time, memory, storage, neighborhood size, heat convergence and cross-organ preservation](results/figures/fig8_m4a_sparse_scaling.png)](results/figures/fig8_m4a_sparse_scaling.svg)

## Milestone 2 · Official spatial multi-omics benchmarks

[Results and uncertainty](results/m2/REPORT.md) · [Offline explorer](results/m2/Explorer.html) · [Protocol and cache loading](M2_PROTOCOL.md) · [Baseline registry](baselines_registry.json)

Five official method families cover 14 paired sections, three fully observed integration cohorts and two spatial holdouts across 18 patient groups. The primary paired comparison excludes the two development tissues. The report distinguishes native missing-view methods, external readouts and stress tests. Earlier tables retain their original local baseline labels.

## Repository Structure

- `PAPER_BLUEPRINT.md` — Complete manuscript blueprint with affine, nonlinear, and universal black-box counterfactual theorems, two-regime confounding, untouched 12-tissue confirmatory tables, decomposed scIB guardrails, Milestone 3 Field-Wide Blind-Spot Audit across 6 published paradigms, official provenance/checksum disclosures, and figure captions (`fig1`–`fig8`).
- `audit_patient_collapse.md` — Phase 0 forensic audit of the 20,000× spatial variance collapse on GSE293065 (18 patients / 25 sections).
- `formal/GaugeIdentifiability.lean` — Lean 4.15 machine-checked proofs (**22 theorems: 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms**) covering Continuous Affine Gauge Non-Identifiability ($\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$), Nonlinear Counterfactual Gauge Theory ($\mathcal{G}_{\text{nl}}$, fiberwise latent diffeomorphisms $\mathcal{G}_{\text{diff}}$, pointwise weighted C2-NL, rank-$R$ separable interaction certification, marginal vs. pointwise separation, injective link lifting, canonical orbit projection, exact Lipschitz $\epsilon$-stability), and **Milestone 3 Universal Black-Box, Foundation Context-Token & Low-Pass Collapse Certificates** (`blackbox_readout_gauge_invariance_and_shift`, `foundation_context_token_gauge_ambiguity`, `blackbox_canonical_c2nl_rescue_certificate`, `lowpass_collapse_preserves_coarse_destroys_fine`).
- `src/smfvi_ft/` — Core PyTorch implementation of `SMFVI-GF` (`model_smfvi_gf.py`), continuous & nonlinear gauge orbit / $\Delta_{\text{ID}}$ auditor (`gauge_theory.py`), **universal black-box counterfactual gauge auditor & multiscale topology collapse census** (`blackbox_audit.py`), scale-resolved spatial-feature topology (`spatial_topology.py`), programmatic M1 & M3 official provenance auditor (`provenance.py`), local M1 comparators (`baselines.py`), and evaluation metrics (`metrics.py`).
- `scripts/` — Phase 0–5 and M1–M4a experiments, official-model workers, publication figures and offline explorer builders.
- `results/m1/` — Milestone 1 forensic hardening outputs (two-regime confounding, untouched 12-tissue confirmation, programmatic M1 baseline provenance + M3 companion official audit, and decomposed scIB guardrails).
- `results/m2/` — Official benchmarks, four publication figures in `results/figures/m2_*`, and cache readers in `src/smfvi_ft/m2/`. The `scripts/m2_*.py` scripts reproduce the analyses.
- `results/m3/` — Milestone 3 Field-Wide Blind-Spot Audit outputs: master blind-spot matrix across all 7 paradigms, universal black-box $\Delta_{\text{ID}}$ & 276/276 retraining-free Canonical C2-NL rescue tables, pretrained `theislab/Nicheformer` 7-cohort assay/modality context-token gauge orbits (`SHA-256: 65fff02a...`), Cohort 4 cross-paradigm ground-truth validation (`n = 162`), multi-scale physical-micron topological collapse census across 6 real tissues, paired statistical tests, and official git-SHA / PyPI / weight-checksum provenance manifest.
- `results/m4a/` — Coupled graph timings, dense references, C1 controls, paired replay, Laplacian ablation and the frozen file manifest.
- `results/figures/` — Publication-grade vector figures (`fig1`–`fig8` in `.svg`, `.pdf`, and 300-DPI `.png`).
- `results/SMFVI_GF_Explorer.html` — Self-contained interactive results dashboard with embedded vector figures (`fig1`–`fig8`), sortable Phase 0–5, M1, M2, M3 Field-Wide Blind-Spot Audit and M4a measurement tables, official provenance checksums, and all 22 Lean 4.15 proofs.
- `tests/test_m4a_*.py` — Sparse and dense equivalence, autograd, a live 100,000-spot test, C1 controls, matched statistics, single-thread settings and offline assets.
- `tests/test_smfvi_ft_integrity.py` — Automated exit-gate suite verifying Lean 4.15 machine-checking (22/22 theorems), zero-leakage splits, affine/nonlinear/black-box gauge invariance, pointwise C2-NL, topology non-triviality, M1 provenance & scIB guardrails, M3 zero-proxy official provenance & Nicheformer checksum, 276/276 C2-NL Lipschitz rescue, 6/6 real-tissue fine-scale wins, and bit-level seed reproducibility.

## Verification

The [M4a protocol](M4A_PROTOCOL.md#reproduce) lists the original atlas and paired workspaces required by the unified M1–M4a tests. The M4a checks can also run from a checkout with the [shared dependencies](m2-requirements.txt).

```bash
# Machine-check all 22 formal identifiability & black-box theorems (Lean 4.15)
lean -DwarningAsError=true formal/GaugeIdentifiability.lean

# Run all integrity, leakage, provenance and results checks
PYTHONPATH=src python -m pytest -q -W error

# Also require every fitted model file from the local M2 cache
PYTHONPATH=src M2_REQUIRE_CACHE=1 python -m pytest -q -W error
```
