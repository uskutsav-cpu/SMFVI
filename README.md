# SMFVI: Continuous Neural Fields and Spatially Conditioned Variational Inference for Heterogeneous Multi-Omics Integration and Reconstruction

Unified mathematical and computational framework resolving the three conflicting evaluation objectives in spatial multi-omics neural fields—**reconstruction accuracy**, **biological preservation under confounding**, and **heterogeneous multi-platform scaling**—via **Continuous Gauge Non-Identifiability Theory** (machine-checked in Lean 4.15) and **Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$**.

## Repository Structure

- `PAPER_BLUEPRINT.md` — Complete manuscript blueprint with theorems, multi-seed benchmark tables, and figure captions.
- `audit_patient_collapse.md` — Phase 0 forensic audit of the 20,000× spatial variance collapse on GSE293065 (18 patients / 25 sections).
- `formal/GaugeIdentifiability.lean` — Lean 4.15 machine-checked proofs of Continuous Gauge Non-Identifiability ($\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$) and Exact Neutral Identifiability under Conditions C1 + C2 (0 errors, 0 warnings, 0 `sorry`).
- `src/smfvi_ft/` — Core PyTorch implementation of `SMFVI-GF` (`model_smfvi_gf.py`), continuous gauge orbit & $\Delta_{\text{ID}}$ auditor (`gauge_theory.py`), scale-resolved spatial-feature topology (`spatial_topology.py`), external baselines (`baselines.py`: SpatialGlue, MEFISTO, MultiVI, Spatial Ridge), and evaluation metrics (`metrics.py`).
- `scripts/` — Reproducible Phase 0–5 experiment, figure-generation, and HTML-explorer build scripts.
- `results/figures/` — Publication-grade vector figures (`fig1`–`fig5` in `.svg`, `.pdf`, and 300-DPI `.png`).
- `results/SMFVI_GF_Explorer.html` — Self-contained interactive results dashboard.
- `tests/test_smfvi_ft_integrity.py` — Automated integrity, zero-leakage, gauge-invariance, topology non-triviality, and seed-reproducibility test suite.

## Verification

```bash
# Machine-check formal identifiability theorems (Lean 4.15)
lean formal/GaugeIdentifiability.lean

# Run integrity, zero-leakage, and reproducibility test suite
pytest -v tests/test_smfvi_ft_integrity.py
```
