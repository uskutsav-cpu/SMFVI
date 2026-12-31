# SMFVI: Continuous Neural Fields and Spatially Conditioned Variational Inference for Heterogeneous Multi-Omics Integration and Reconstruction

Unified mathematical and computational framework resolving the three conflicting evaluation objectives in spatial multi-omics neural fields—**reconstruction accuracy**, **biological preservation under confounding**, and **heterogeneous multi-platform scaling**—via **Continuous & Nonlinear Counterfactual Gauge Theory** (18 theorems machine-checked in Lean 4.15) and **Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$**.

## Repository Structure

- `PAPER_BLUEPRINT.md` — Complete manuscript blueprint with affine & nonlinear counterfactual theorems, two-regime confounding, untouched 12-tissue confirmatory tables, baseline provenance disclosures, decomposed scIB & cross-organ guardrails, and figure captions.
- `audit_patient_collapse.md` — Phase 0 forensic audit of the 20,000× spatial variance collapse on GSE293065 (18 patients / 25 sections).
- `formal/GaugeIdentifiability.lean` — Lean 4.15 machine-checked proofs (18 theorems: 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms) covering both Continuous Affine Gauge Non-Identifiability ($\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$) and **Nonlinear Counterfactual Gauge Theory** ($\mathcal{G}_{\text{nl}}$, fiberwise latent diffeomorphisms $\mathcal{G}_{\text{diff}}$, pointwise weighted C2-NL identifiability, rank-$R$ separable interaction certification, marginal vs. pointwise separation, injective link lifting, canonical orbit projection, and exact Lipschitz $\epsilon$-stability).
- `src/smfvi_ft/` — Core PyTorch implementation of `SMFVI-GF` (`model_smfvi_gf.py`), continuous & nonlinear gauge orbit / $\Delta_{\text{ID}}$ auditor (`gauge_theory.py`), scale-resolved spatial-feature topology (`spatial_topology.py`), programmatically audited local baselines (`baselines.py` + `provenance.py`: analytical Spatial Ridge and `matched_local_implementation` PyTorch counterparts of SpatialGlue, MEFISTO, and MultiVI; official third-party packages deferred to M2/M3), and evaluation metrics (`metrics.py`).
- `scripts/` — Reproducible Phase 0–5 and Milestone 1 (`m1_*.py`) forensic hardening, figure-generation, and HTML-explorer build scripts.
- `results/m1/` — Milestone 1 forensic hardening outputs: two-regime confounding CSVs/tests, untouched 12-tissue confirmation & Fold 0 vs. Folds 1–4 audit, programmatic baseline provenance JSON/CSV, and decomposed scIB (same-tissue Osteosarcoma & DBiT-seq replicates + 4-organ cross-organ over-correction guardrail).
- `results/figures/` — Publication-grade vector figures (`fig1`–`fig6` in `.svg`, `.pdf`, and 300-DPI `.png`).
- `results/SMFVI_GF_Explorer.html` — Self-contained interactive results dashboard with embedded vector figures, sortable tables, M1 Forensic Hardening tab, and full Lean 4.15 proofs.
- `tests/test_smfvi_ft_integrity.py` — Automated exit-gate suite verifying Lean 4.15 machine-checking, zero-leakage splits, affine & nonlinear gauge invariance, pointwise C2-NL, topology non-triviality, baseline provenance integrity, untouched 12-tissue stats, decomposed scIB guardrails, and bit-level seed reproducibility.

## Verification

```bash
# Machine-check all 18 formal identifiability theorems (Lean 4.15)
lean formal/GaugeIdentifiability.lean

# Run integrity, zero-leakage, provenance, and M1 exit-gate test suite
pytest -v tests/test_smfvi_ft_integrity.py
```
