# Milestone 2 · Official spatial multi-omics benchmarks

[Results](results/m2/REPORT.md) · [Offline explorer](results/m2/Explorer.html) · [Registry](baselines_registry.json) · [Cache index](results/m2/artifact_index.csv)

This benchmark asks how accurately a model predicts missing RNA, which biological structure it retains during integration and how it performs on spatial holdouts across heterogeneous patient sections. Each question has a separate experiment. No SMFVI-GF parameters are fitted or selected here.

| Experiment | Measurements | Summary unit |
|---|---|---|
| Paired reconstruction | 9 spatial CITE-seq sections, 4 DBiT sections and one Mux-seq embryo | Equal-weight sections |
| Fully observed integration | 4 DBiT sections, 14 serial osteosarcoma sections and 4 human organs | Cohort and seed |
| Patient reconstruction | Contiguous and tile holdouts on 25 sections from 18 donor groups | Equal-weight donors |

The explorer works fully offline. Its Figures tab displays and exports all four publication figures as SVG and PDF. The other views export comparison tables as CSV.

The frozen reference is the M1 tree at `a21f60ad967f173ff673bbc18fb0fa7d5e28a7dc`. The [reference hashes](results/m2/reference_hashes.json) identify the original scores, maps and patient manifest. The merged tree also contains an M3 audit appended to the M1 provenance JSON. The reference manifest hashes the full file. The registry verifies the original M1 digest after excluding only that addition. The reference contains run-level GF scores and selected out-of-fold maps. Full-panel GF predictions for every fold were unavailable. Direct comparisons use the available results without filling missing GF cells.

## Which observations can a model see?

1. The controller recovers the archived partitions and selects training RNA by row ID **before** computing library totals, gene ranks, scales or projections. Guard rows are excluded. Training transformations of the measured proteins or histone marks are applied to query rows.
2. A model process receives a numeric `Inputs` file with `n` training rows and `q` query rows. Counts, library sizes and any response matrix have exactly `n` rows. Coordinates, batch IDs and measured companions can have `n + q` rows. Neither held-out counts nor their library sizes are model inputs. The worker verifies the input digest before and after fitting.
3. The scoring path loads held-out RNA separately. Each prediction is checked against row IDs, panel genes, coordinates, configuration, input hash and implementation receipts. The process boundary controls which arrays reach the fitting functions. It does not sandbox the filesystem.
4. The [split verifier](scripts/m2_verify_inputs.py) reconstructs inputs after replacing every excluded RNA row, including guard and calibration rows. Model tensors must remain byte-identical. It checks all 65 protein partitions against archived training IDs, query IDs, ordered genes, training totals, tiles and held-out values. Five embryo partitions are checked against archived coordinates, training genes and held-out values. All 50 patient partitions must reproduce the support-mean errors on the reference scale. The example patient maps provide another score-only check.

The fully observed integration fits have no query set. They receive all measured modalities for their separate samples. Their evaluation labels are withheld from the algorithms. No joint model, embedding or preprocessing state initializes a reconstruction fit.

## Implementation and readout

Every external result uses installed upstream code. The [registry](baselines_registry.json) keeps each M1 record intact and identifies the official class, source revision, fit adapter, training parameters, prediction rule and limitations for each M2 method.

| Method | Fit | Readout and interpretation |
|---|---|---|
| [SpaMosaic](https://github.com/JinmiaoChenLab/SpaMosaic) | Weighted light GCN, 100 epochs, 10 neighbors, temperature 0.1 | The query is a separate mosaic batch with an absent RNA object. Only measured modalities can form cross-batch pairs. Official `infer_emb` and `impute` transfer training log expression from ten neighbors. |
| [SpatialGlue](https://github.com/JinmiaoChenLab/SpatialGlue) and [its three-view implementation](https://github.com/JinmiaoChenLab/SpatialGlue_3M) | Official attention encoders on paired support, 200 epochs, 16 latent coordinates per view | The observed branch runs on a separate query graph. Both histone branches are concatenated for the embryo. A fixed ridge readout converts measured-view embeddings to RNA. Joint experiments use the integrated output. |
| [MISO](https://github.com/kpcoleman/miso) | Upstream sparse fit, eight neighbors, 1,000 epochs per modality, reconstruction and spectral losses | Joint experiments use the full interaction embedding. Prediction uses the fitted observable MLP branches and the same ridge readout. An interaction with RNA would require the missing measurement. |
| [totalVI](https://docs.scvi-tools.org/en/latest/user_guide/models/totalvi.html) | Official TOTALVI on paired support, 80 epochs | Its documented missingness direction is missing protein. Conditioning on observed protein with every RNA input channel zeroed is a **reverse-direction stress test**. Interpret it separately from native RNA imputation. |
| [MultiVI](https://docs.scvi-tools.org/en/latest/user_guide/models/multivi.html) | Official MULTIVI, 80 epochs, paired support and an RNA-missing query | Two distinct sets of genomic bins encode H3K4me3 and H3K27me3 presence in the binary accessibility likelihood. This adapts a native missing-view model to histone assays. |
| [scVI](https://docs.scvi-tools.org/en/latest/user_guide/models/scvi.html) | Official SCVI on pooled support counts, section as batch, 60 epochs | No query counts enter this model. A fixed inverse-square eight-neighbor rule interpolates support posterior expression and latent means within each section. The spatial rule is external to scVI. |
| [MEFISTO](https://biofam.github.io/MOFA2/MEFISTO.html) via [mofapy2](https://github.com/bioFAM/mofapy2) | Six factors, 30 iterations, millimeter covariates and sparse GP | Conditional imputation uses missing RNA values and observed companion features. Independent patient fits see support rows only. Official `predict_factor` interpolates to new coordinates. Fitted weights map factors to expression. The adapter reverses the upstream coordinate sort before scoring. |

The common linear readout standardizes training embeddings and fits ridge with α = 10 using an SVD solver. It never sees query responses. Count models have a training-only remainder channel to retain the full library denominator. Their normalized expression estimates average 16 posterior draws. The remainder channel is excluded when scoring. For a narrower assay, pooled scVI zero-fills absent features and evaluation uses only assayed genes.

The [settings](src/smfvi_ft/m2/protocol.py) are fixed across sections. No model is selected by optimizing on query data. The [bootstrap](scripts/m2_bootstrap.py) creates isolated CPU environments from pinned Git revisions or PyPI distributions. The original checkouts stay unmodified. Runtime copies omit unused optional imports, use AnnData where only that class is needed, update positional indexing for pandas, constrain Annoy construction to one job and import the official pure-PyTorch scatter-add function. The scvi-tools initializer avoids optional external and criticism modules. [Source and runtime hashes](results/m2/installations.json) and [smoke receipts](results/m2/smoke_receipts.json) identify these changes. The fitting processes fail on missing or changed implementations. There is no local model fallback.

**SpaMosaic neighbor verification.** The first Apple Silicon build of Annoy 1.17.3 returned only one neighbor even when ten were requested. A reloaded model repeated that behavior, so checkpoint replay alone was insufficient. The affected graph and imputation results were excluded. We compiled the official Annoy source with its `ANNOY_COMPILER_ARGS` interface, disabled fast math, and repeated all 350 reconstruction and 15 integration fits using identical inputs and budgets. A [runtime check](src/smfvi_ft/m2/neighbors.py) verifies the shape, ten distinct neighbors, self retrieval and distances of the official search for 25 query vectors under both Manhattan and Euclidean metrics. The probe hash must match for smoke, production and replay. The [installation record](results/m2/installations.json) includes the compiled extension’s digest. All 350 released SpaMosaic RNA matrices vary across query locations.

## Splits and measurement scales

**Paired panels.** Each protein section uses 128 high-count genes selected on training rows. Spike-ins, mitochondrial and ribosomal genes are excluded from ranking. The embryo uses the 256 genes in each archived training panel. Re-ranking the retained genes by training variance recovers the exact order. The compact file’s global ranking is never used as a selection rule. Both supplied histone panels remain observed. RNA targets and measured protein features use log(1 + counts per 10,000). Protein isotypes are removed. Count-based encoders receive raw support counts.

**Locations.** The 10 × 10 native-grid tiles and one-spot Chebyshev exclusion reproduce the original paired splits. Each rotation visits all 25,807 paired spots once. Where only array coordinates were retained, the Phase 4 nearest-neighbor conversion gives nominal millimeters. We use 25 µm for [spatial CITE-seq](https://www.nature.com/articles/s41587-023-01676-0), 50/25/10/50 µm for DBiT [0702](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4189613), [0713](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4189614), [0719](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4189615) and [0725](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4096262), 50 µm for [GSE263333](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263333) and 100 µm for [GSE293065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293065). These nominal scales do not establish histological registration. Unregistered sections have disjoint spatial neighborhoods in joint fits.

**Matched analysis.** The 13 protein sections have five cached GF seeds on fold 0 and only seed 17 on folds 1–4. The embryo has five seeds on every fold. This yields 117 + 25 = 142 matched keys per external family. Each section averages its matched keys equally to reproduce M1. A sensitivity analysis uses seed 17 and equally weights all five folds. Deterministic ridge scores repeated by key carry no extra replication weight in the tests.

**Full rotations.** Each of five external families covers all folds at seeds 7, 17, 29, 43 and 59. This gives 1,750 external paired fits. Only 710 have matching GF keys. [All rotations](results/m2/official_runs.csv) include an explicit matching flag. [Matched rows](results/m2/paired_runs.csv) support direct comparisons. SpatialGlue uses 3M on the embryo. The scvi-tools route uses totalVI on protein sections and MultiVI on the embryo. The single-assay summaries expose each model separately.

## Scoring and uncertainty

**Spatial endpoints.** RMSE and gene-wise spatial Pearson correlations use the original log expression scale. Within-tile correlation subtracts each tile mean where at least three spots are available. Fixed fine and coarse endpoints use 16 support-fitted RNA PCs and the archived diffusion widths of 1.5 and 5.5 grid units for protein sections or 1.2 and 4.5 for the embryo. The fixed coupled-distance endpoint uses the original seed-17 subsample of up to 180 spots at seeds 7, 17 and 29 on fold 0 of the protein sections and all embryo folds. These 54 keys per family are the only persistence comparisons.

**Expression scale.** For each fit the score-only [calibration diagnostic](results/m2/paired_calibration.csv) separates mean squared error into the mean squared gene offset and the residual MSE after centering each gene across query spots. Both terms use raw predictions on the benchmark scale. We report the ratio of average offset MSE to average total MSE separately for protein and histone assays. No prediction is recalibrated.

**Paired inference.** The primary set comprises the 12 sections outside `humantonsil` and `mousespleen`. The 14-section result is descriptive. Differences are paired at section level. Percentile intervals use 10,000 bootstrap resamples with seed 2026. Exact two-sided sign-flip tests assume exchangeable signs under the null. Holm adjustment covers four reconstruction metrics by five external families. Statistical files report GF minus comparator. Figures reverse the error contrast where indicated so positive values favor GF. Several tissues share study or species origins, which limits population inference.

**Incomplete correlations.** All 1,750 paired fits have finite predictions. Three MEFISTO fits on human spleen have spatially constant predictions at the saved precision (fold 0 seed 7, fold 2 seed 29 and fold 3 seed 59). Their RMSE, energy and scheduled distance measurements remain in the tables. Spatial correlations are undefined. Only fold 0 seed 7 overlaps a GF key. Of 124 untouched keys per family, 123 remain for correlation contrasts between MEFISTO and GF. Both sides use the same keys for each [section-level difference](results/m2/paired_contrast_sections.csv). The balanced seed-17 comparison uses every fold, including a nearly constant human spleen prediction on fold 0 (maximum range 5.96 × 10⁻⁷). The descriptive means retain every defined value. [Rotation counts](results/m2/official_oof_by_seed.csv) give both the number of folds and the number with defined correlations. A small error or a finite correlation can coexist with negligible spatial variation.

**Integration.** The M1 samples, batch codes, six-cluster surrogate labels and unintegrated PCA controls are reproduced independently. The [local scIB-style metrics](src/smfvi_ft/metrics.py) retain the original definitions. A seed passes if biology reaches 90% of its PCA control and, across organs, marker R² reaches 85% of its control. The serial osteosarcoma cohort has RNA only. Its 501 common genes form two disjoint panels of 128 and 373 genes for the two-view methods. Its scVI fit receives all common genes. The diagnostics do not establish cell-type accuracy.

The primary comparison uses the same frozen `SMFVI_GF_C1_Guardrailed` configuration on all cohorts. The [M1 overlap rule](results/m2/integration_m1_policy.csv) is a separate retrospective sensitivity analysis. An overlap below 0.25 uses zero global HSIC penalty. The middle range uses C1. An overlap of at least 0.50 uses moderate HSIC. Both archived moderate settings (0.015 and 0.04) are reported with no selection using M2 scores.

**Patient scale.** Frozen contiguous assignments exclude calibration rows. Tile assignments follow the Phase 4 seed and buffer rule. Only support counts determine the per-section median scale. The 512-gene panel is fixed by the manifest. The platform mask limits scoring to assayed genes. The top-32-variable-gene Moran diagnostic uses truth only at scoring time. First average seeds 101, 202, 303, 404 and 505 within section, then serial sections within donor and the 18 donors equally. For each contrast, retain only section and seed pairs with a defined endpoint for both methods before averaging. Spatially constant predictions contribute to RMSE and have undefined within-gene correlation. The eight patient tests share their own Holm correction. The frozen GF model had additional external training data. These holdouts measure spatial interpolation within patients. Generalization to an unseen patient remains untested.

## Reproducing the experiments

Run from the repository root. A reader who has only the tracked results can use the [HTML](results/m2/Explorer.html), regenerate the report and figures, and run the M2 tests. The historical Phase 5 tests also expect the upstream nuisance source tree at `SMFVI_ATLAS_ROOT`, the original paired work directory at `SMFVI_PAIRED_WORK` (with `next/data.py` and `input/`) and a Lean 4.15 executable on PATH. Fitting, checkpoint replay and the archive comparisons additionally need the local inputs and environments below.

### Measurements and splits

Keep the two ZIP files read-only. Set `M2_PAIR` to `SMFVI-Paired-Full.zip` and `M2_KIT` to `SMFVI-Research-Kit.zip`. Their default locations are under `archives/`. The archives provide independent split and target checks. The protein cohorts also require `metadata.npz` and sparse `rna.npz` for each of the 13 sections under `data/m2_input/<section>/`. Set `M2_INPUT` to the directory containing those section directories when it is elsewhere. These are the prepared inputs from `prepare.py` and `dbit_prepare.py` in `SMFVI-Paired-Code.zip`. The Mux embryo and patient compacts live under `data/`.

The [archive digests](results/m2/archive_hashes.json), [measurement digests](results/m2/measurement_hashes.json) and [row assignments](results/m2/paired_assignments.npz) identify this exact release. The reference tree stores the M1 provenance audit and Phase 4 score files. The named root-level registry and holdout files were absent there. The verifier recovers the assignments from the original archives and compact data, and the registry builder retains the M1 audit records. The released `mux_splits.npz` supplies a compact fallback for inference when `M2_KIT` is unset and the original kit is absent. The independent archive check still needs both ZIPs.

### Commands

The tested host is macOS arm64 with CPython 3.13. A dedicated base environment can be prepared with `python -m pip install -r m2-requirements.txt`. Use that interpreter throughout. The bootstrap creates six child environments, links only named base distributions, installs model-specific dependencies separately and fetches the pinned Git revisions. The CPU build of Annoy needs a C++ compiler. There is no GPU or R dependency.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MPLBACKEND=Agg

python scripts/m2_bootstrap.py
python scripts/m2_verify_inputs.py
python scripts/m2_run.py --smoke
python scripts/m2_interpolate.py --smoke
python scripts/m2_run.py
python scripts/m2_interpolate.py
python scripts/m2_replay.py --all
python scripts/m2_evaluate.py
python scripts/m2_registry.py
python scripts/m2_figures.py
python scripts/m2_report.py
python scripts/m2_explorer.py
python scripts/phase5_build_html_explorer.py
lean formal/GaugeIdentifiability.lean
M2_REQUIRE_CACHE=1 python -m pytest -q
```

The two launchers accept model, dataset or section filters for smaller jobs. Rerun the unfiltered launchers to fill missing entries. A completed fit is reused only after its key, parameters, inputs and implementation match. `--matched-only` is a subset for direct GF comparison and cannot produce a complete release on its own. Smoke tests are isolated from production. The final scoring pass requires exactly 2,085 verified fits, including 75 fully observed integration fits, 10 pooled scVI fits and 250 section-specific GP fits.

### Reading saved predictions and checkpoints

`archives/m2/` is local and ignored by Git. A separate cache can be mounted by setting `M2_CACHE` before import. The [artifact index](results/m2/artifact_index.csv) lists one relative path and file SHA-256 per fitted model. It also records input, payload, implementation and adapter hashes. The [replay ledger](results/m2/checkpoint_replay.csv) verifies restored neural embeddings and deterministic predictions where applicable.

```python
from smfvi_ft.m2.cache import load, load_oof, load_patient_gp, load_patients, torch_state

meta, fold = load("humanspleen", 0, "SpatialGlue", 17)
network = torch_state(fold)              # State dict for the official two-view network
paired = load_oof("GSE263333_E13", "MultiVI", seed=17)
observed = paired["assayed"]            # Availability on the union of fold gene panels
_, section = load_patient_gp("contiguous", "GSM8875081", seed=101)
_, pooled = load("tile", 0, "scVI", 202)
matched = load_patients("tile", "scVI", 202)["GSM8875081"]  # Assayed genes only
_, integrated = load("DBiT", 0, "MISO", 29)
```

Each file is an NPZ readable with `allow_pickle=False`. `metadata` holds JSON. `query_id`, `gene`, `coords_mm`, `batch`, `prediction` and `latent` align by query row. The identifiers refer to source rows, including the original full array for Mux and concatenated manifest order for patients. Joint fits have zero query rows, a zero-row prediction array and training-aligned embeddings. `load_oof` sorts query IDs and aligns genes by name. It leaves unavailable fold-panel entries as NaN and returns the fold number. Each fold has its own learned latent basis. Comparisons across folds require alignment. For patient comparisons, `load_patients` accepts `"scVI"` or `"MEFISTO"` and returns section-local and pooled row identifiers with matching assayed gene axes. It checks the saved coordinates and panel before returning predictions.

Numeric `state/` arrays store inference parameters. They do not provide optimizer or restart states. Neural components are restored with the exact names and architectures in [replay.py](src/smfvi_ft/m2/replay.py). The stochastic scvi-tools expression draws remain frozen, and replay checks the posterior latent means. MEFISTO stores fitted loadings, support factors, inducing locations, GP parameters and expression scaling. [The scoring audit](src/smfvi_ft/m2/audit.py) verifies its expression readout from the cached conditional factors. Joint GP fits have no missing-view readout. No reference model is retrained during any of these checks.

### Moving the cache between machines

Run `python scripts/m2_cache_archive.py /path/to/SMFVI-M2-cache.zip` on the execution machine to create a private, verified ZIP. On a second machine, run `python scripts/m2_cache_archive.py --check /path/to/SMFVI-M2-cache.zip` against the same release, then extract it into the repository root. The archive contains exactly the 2,085 production NPZs and nine smoke NPZs below `archives/m2/`. The release index and smoke receipts in Git provide independent checks. No environments, temporary worker inputs, logs or raw measurement files are included. Keep the per-spot data and fitted weights out of Git.

### Independent smoke check

A second installation reproduced the inputs, parameters, predictions, embeddings and numeric states for [all nine smoke runs](results/m2/smoke_repeat.csv). The file hashes also include elapsed time and can differ between runs. The payload hashes exclude run metadata.

To repeat this same-host check, use a fresh directory, link the local data tree, and keep the original research kit path in `M2_KIT` for the Mux split. The variables in the subshell apply only to the second installation.

```bash
second=$(mktemp -d)
ln -s "$PWD/data" "$second/data"
(
  export M2_ROOT="$second" M2_CACHE="$second/archives/m2"
  python scripts/m2_bootstrap.py &&
  python scripts/m2_run.py --smoke &&
  python scripts/m2_interpolate.py --smoke
)
python scripts/m2_compare_smoke.py "$second"
```
