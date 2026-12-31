# SMFVI: Continuous Neural Fields and Spatially Conditioned Variational Inference for Heterogeneous Multi-Omics Integration and Reconstruction

Unified mathematical and computational framework resolving the three conflicting evaluation objectives in spatial multi-omics neural fields—**reconstruction accuracy**, **biological preservation under confounding**, and **heterogeneous multi-platform scaling**—via **Continuous & Nonlinear Counterfactual Gauge Theory** (18 theorems machine-checked in Lean 4.15) and **Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$**.

## Milestone 2 · Official spatial multi-omics benchmarks

[Results and uncertainty](results/m2/REPORT.md) · [Offline explorer](results/m2/Explorer.html) · [Protocol and cache loading](M2_PROTOCOL.md) · [Baseline registry](baselines_registry.json)

Five official method families cover 14 paired sections, three fully observed integration cohorts and two spatial holdouts across 18 patient groups. The primary paired comparison excludes the two development tissues. The report distinguishes native missing-view methods, external readouts and stress tests. Earlier tables retain their original local baseline labels.

## Repository Structure

- `PAPER_BLUEPRINT.md` — Complete manuscript blueprint with affine & nonlinear counterfactual theorems, two-regime confounding, untouched 12-tissue confirmatory tables, baseline provenance disclosures, decomposed scIB & cross-organ guardrails, and figure captions.
- `audit_patient_collapse.md` — Phase 0 forensic audit of the 20,000× spatial variance collapse on GSE293065 (18 patients / 25 sections).
- `formal/GaugeIdentifiability.lean` — Lean 4.15 machine-checked proofs (18 theorems: 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms) covering both Continuous Affine Gauge Non-Identifiability ($\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$) and **Nonlinear Counterfactual Gauge Theory** ($\mathcal{G}_{\text{nl}}$, fiberwise latent diffeomorphisms $\mathcal{G}_{\text{diff}}$, pointwise weighted C2-NL identifiability, rank-$R$ separable interaction certification, marginal vs. pointwise separation, injective link lifting, canonical orbit projection, and exact Lipschitz $\epsilon$-stability).
- `src/smfvi_ft/` — Core PyTorch implementation of `SMFVI-GF` (`model_smfvi_gf.py`), continuous & nonlinear gauge orbit / $\Delta_{\text{ID}}$ auditor (`gauge_theory.py`), scale-resolved spatial-feature topology (`spatial_topology.py`), programmatically audited local baselines (`baselines.py` + `provenance.py`: analytical Spatial Ridge and `matched_local_implementation` PyTorch counterparts of SpatialGlue, MEFISTO, and MultiVI), official M2 adapters and cache readers (`m2/`), and evaluation metrics (`metrics.py`).
- `scripts/` — Reproducible Phase 0–5 and Milestone 1 (`m1_*.py`) forensic hardening, figure-generation, and HTML-explorer build scripts. The `m2_*.py` scripts handle the official benchmarks.
- `results/m1/` — Milestone 1 forensic hardening outputs: two-regime confounding CSVs/tests, untouched 12-tissue confirmation & Fold 0 vs. Folds 1–4 audit, programmatic baseline provenance JSON/CSV, and decomposed scIB (same-tissue Osteosarcoma & DBiT-seq replicates + 4-organ cross-organ over-correction guardrail).
- `results/figures/` — Publication-grade vector figures (`fig1`–`fig6` and `m2_*` in `.svg`, `.pdf`, and 300-DPI `.png`).
- `results/SMFVI_GF_Explorer.html` — Self-contained interactive results dashboard with embedded vector figures, sortable tables, M1 hardening, M2 comparisons and full Lean 4.15 proofs.
- `tests/test_smfvi_ft_integrity.py` — Automated exit-gate suite verifying Lean 4.15 machine-checking, zero-leakage splits, affine & nonlinear gauge invariance, pointwise C2-NL, topology non-triviality, baseline provenance integrity, untouched 12-tissue stats, decomposed scIB guardrails, and bit-level seed reproducibility.

## Verification

```bash
# Machine-check all 18 formal identifiability theorems (Lean 4.15)
lean formal/GaugeIdentifiability.lean

# Run all integrity, leakage, provenance and results checks
PYTHONPATH=src python -m pytest -q

# Also require every fitted model file from the local M2 cache
PYTHONPATH=src M2_REQUIRE_CACHE=1 python -m pytest -q
```
