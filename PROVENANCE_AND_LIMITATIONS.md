# What the release establishes

This is the interpretation guide for the merged release. The [manuscript](submission_pack/MANUSCRIPT_DRAFT.md) and [figure map](submission_pack/FIGURE_MAP.md) use their own numbering. Earlier reports, artwork and raw labels remain part of the audit trail.

## What Lean checked

There is no separate `PhaseTransition.lean` in this checkout or its fetched history. The phase transition is a named theorem in the second source below. A file of that name would double count the work. We count the declarations audited with `#print axioms`, including the results they depend on only once if explicitly listed.

| Source | Source revision | Audited declarations | Scope |
|---|---|---:|---|
| [GaugeIdentifiability.lean](formal/GaugeIdentifiability.lean) | [077c38e](https://github.com/uskutsav-cpu/SMFVI/commit/077c38e480784641d2a38de70b17585a52d9786e) | 22 | Gauge actions, weighted centring, uniqueness, stability and downstream readouts |
| [IdentifiabilityResolution.lean](formal/IdentifiabilityResolution.lean) | [8be959f](https://github.com/uskutsav-cpu/SMFVI/commit/8be959f9780801bddf2c0619dc106d7185ab6755) | 21 | Observation fibres, two-world lower bounds, error budgets, dimension and coverage |

`SMFVI.Resolution.identifiability_resolution_phase_transition` assumes independent, ordered modes and a target prefix. With coarse dimension c, additional dimension m and requested dimension r, the sharp threshold is m ≥ max(0, r − c). See also `sharp_critical_overlap`, `square_block_threshold`, `linear_dimension_obstruction` and `redundant_overlap_fails`. A list of genes can be redundant. A graph computed from an observation cannot separate two worlds with identical observations.

The 43 results use Lean 4.15 core. Some identities are abstract algebraic results. The nonlinear stability and canonical projection certificates use integer arithmetic and total-weight scaling to avoid division. Interpreting a normalized average requires positive total mass. The bound controls the specified reference support. The proofs do not verify optimization, floating-point software, coverage of unobserved states, the correct biological reference, or any clinical endpoint.

```sh
export ELAN_TOOLCHAIN=leanprover/lean4:v4.15.0
lean --version
lean -DwarningAsError=true formal/GaugeIdentifiability.lean
lean -DwarningAsError=true formal/IdentifiabilityResolution.lean
```

## How the evidence was assembled

* **Frozen inputs.** [M4a's manifest](results/m4a/frozen.sha256) covers 198 files. [M5](results/m5/SHA256SUMS) covers 27 including Figure 8. [M5b](results/m5b/SHA256SUMS) and [M6](results/m6/SHA256SUMS) have their own manifests. These sets can overlap. The M4a scaling graphic now has repository number 10. Its plotted data are unchanged. The new header and metadata carry the new number. The guarded M4b graphic remains an archive.
* **Regimes and comparisons.** The M1 simulator includes local approximations. Its regime dependence is substantive. Ridge has lower mean biological error in the linear world. The benchmark using released implementations has its own [protocol](M2_PROTOCOL.md) and input adapters. It evaluates a specific masked prediction task. The [M4a companion](results/m4a/REPORT.md) was developed after observing a marker-retention failure. Its improved retention trades off against batch mixing. It is distinct from the original latent representation.
* **What was projected.** The historical M3 filter excluded two model labels. Of 276 rows labelled “unanchored external”, **258** use nine external representations and **18** use the local `Nuisance_SMFVI_DoubleZero`. The [release ledger](results/release_evidence.json) reports both subsets. The perturbation search gives a lower bound on the maximum attainable gap. The raw probe constrains observed pairs, whereas the projected probe constrains a reference grid on sampled states. The comparison changes support and gauge together. On the projected grid all 276 RMSEs were ≤0.015, nine exceeded the corresponding raw gap, and average biological RMSE increased on the linear simulations. The original generator also used a 1.25 multiplier for a field labelled 1.2. The release checks the unmultiplied budget row by row with [this script](release/release_evidence.py). There is no claim about unique internal representations of the external models.
* **M4b.** The [execution note](docs/RELEASE_PROTOCOL.md) specifies the quiet-window rule and the two exploratory real-data checks. [The original guarded matrix](results/m4b_atlas_scaling_stats.json), [first GF series](results/m4b_gf_replay.json) and [host stops](results/m4b_host_stops.json) stay separate from the [release replay](results/m4b_retime/m4b_atlas_scaling_stats.json). A quiet run is still a sample from one shared machine. Memory guards (G), host pressure (P) and process time limits (T) are censored outcomes. A guard is an allocation bound. A pressure stop reflects the whole host. Neither establishes a measured out-of-memory failure. The time limit applies only to external processes. On Darwin the kernel reports peak RSS in bytes. Divide the larger available worker and wait4 mark by 2³⁰. Linux marks require a factor of 1024 first. RSS excludes some machine-wide costs. The registered head added to the engine changes its source digest, so we also compare actual input and embedding hashes, numerical diagnostics and training counts.
* **External measurements.** The large Xenium fit passed its predefined finite-output, coverage and centring checks while its mean training objective increased from 1.383 to 1,642,688. This is a substantial optimization failure. The [post hoc loss audit](results/xenium_loss_audit.json) matched input, embedding, settings, training and centring exactly. The alignment term first exceeded 300 at epoch 8 and reached 1,642,389 at epoch 20, versus 297.59 for weighted KL and 1.44 for reconstruction MSE. These measurements localize the instability without establishing its cause. Treat this as an execution and centring test only. The two Xenium sections and the four protein sections reuse public data already in the project. RNA is available throughout the protein sections, including held-out spatial locations. The probe withholds proteins. The descriptive local shuffle check is sensitive to spatial autocorrelation. PCA and the coordinates-plus-depth control both beat the GF readout in spleen and tonsil. Single-section centring has only one level and is automatic. No histology registration or independent clinical validation follows from these checks.
* **Transfer boundary.** In [M5](results/m5/REPORT.md) 361/375 operators met the selected bound but 0/18,000 gene–design pairs met source feasibility. In [M5b](M5B_PROTOCOL.md) the corresponding source count was **0/25,200**, including 0/12,600 at each scale. Original SMFVI beat GF in spatial r in all six tissue-by-scale rows. GF trailed panel ridge in spleen at both scales. Every one of the 18 pooled-width spatial-r tests had Holm P = 0.1875 within its three-comparison family. The separate 36 width-specific tests all had study-wide Holm P = 1. M5b uses artificial coarsening of measured grids. The protocol and results entered Git together in `b6064ba`. This does not independently timestamp the plan before analysis.

## Graph weights and the clinical boundary

During GSE293065 discovery, the earlier graph implementation treated positive degrees ≤10⁻¹² as isolated. The canonical version keeps every positive degree. All 75 stabilized GF fits gave identical saved arrays on repeat. **Downstream patches changed in 11/25 sections** after 34 of 52,846 spots crossed the degree convention. Adjusted Rand agreement was 0.349. Only 11 of 24 signed markers survived. All 18 optimization pilot runs, including successes, were set aside. See [graph comparisons](results/m6/graph_sensitivity.csv), [affected sections](results/m6/graph_sections.csv), [retired weights](results/m6/retired_graph_weights.json) and [pilot diagnostics](results/m6/pilot_diagnostics.csv).

| GF discovery readout | Earlier convention | Canonical convention |
|---|---:|---:|
| Held-patient site AUC | 0.8125 | 0.9375 |
| Exact P for AUC | 0.0720 | 0.00298 |
| Six-method Holm P | 0.1988 | 0.0179 |
| Largest state shift | 35.3 percentage points | 14.4 percentage points |
| Within-method maxT P | 0.0101 | 0.3265 |

The change was made during discovery. These are repeated analyses of the same tissue. Only the canonical scores were carried forward. The [lock commit](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434) fixed the eight scores before external access. This is a retrospective analysis with a repository lock. Site discrimination depends on a graph choice and has a close PCA comparator (AUC 0.925).

The [clinical source audit](results/m6/CLINICAL_SOURCES.md) records the Xena HTTP 403 responses and prespecified GDC fallback. All 88 STAR files matched size and MD5. Two patients lacked survival outcomes. Three of 85 comparable times differed from the supplement. The analysis used the recorded GDC hierarchy. The annotation-only GEO request returned HTTP 404. The original GPL10295 platform table covered 48,701 probes. Results remain **null** for the primary GF score in TARGET-OS (HR 1.17 per SD, P = 0.395) and GSE21257 (HR 0.96, P = 0.870). Five-year metastasis AUC was 0.433 versus 0.704 for proliferation. The outcome-selected cohort includes metastasis already present at diagnosis. These data do not support prognosis or clinical use. Full results, null controls and sensitivity analyses are in the [M6 report](results/m6/REPORT.md).

## Distribution

The M4b branch carried a copyright notice with no software licence grant. This release adds the [MIT licence](LICENSE) for project software under the named copyright holder. Original data, third-party packages, weights and externally supplied material retain their own terms. The Git release candidate and the existing Python package version have separate identifiers. No package registry or manuscript submission is implied.
