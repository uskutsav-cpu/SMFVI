# Reproducing M6

The [study report](results/m6/REPORT.md) explains the results. The [estimate appendix](results/m6/ESTIMATES.md) lists every score and specification. The [analysis plan](M6_PROTOCOL.md) specifies the decisions made before external data access. [Figure 9](results/figures/fig9_m6_osteosarcoma.pdf) and the [offline M6 explorer](results/m6/Explorer.html) can be inspected without installing any software. Save the HTML locally and open it in a browser with JavaScript enabled. The [combined explorer](results/SMFVI_GF_Explorer.html#m6) also contains the earlier milestones.

## Check the release offline

Use a full Git checkout so the record of the first commit containing the lock is available. The expected commit is [55c2f396663a4775958309fb1d97ec4212200434](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434). Run from the repository root. The tested analysis environment was CPython 3.13 on macOS arm64. [Engine versions](results/m6/engine.json) record the numerical libraries used. The [base requirements](m2-requirements.txt) provide the common scientific dependencies, including PyTorch, scikit-learn, Ripser, GUDHI and pytest.

```sh
export PYTHONPATH=src PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 GOTO_NUM_THREADS=1 RAYON_NUM_THREADS=1

lock_commit=$(git log --diff-filter=A --format=%H -- results/m6_locked_signatures.json | tail -1)
git show --no-patch --format=fuller "$lock_commit"
shasum -a 256 -c results/m6/SHA256SUMS
python -W error scripts/m6_freeze.py
python -W error scripts/m6_replay.py --refit-states
python -W error -m pytest -q -W error tests/test_m6*.py
```

The [release hashes](results/m6/SHA256SUMS) cover the M6 protocol, scripts, source, tests, aggregate evidence and Figure 9, including the standalone Explorer. The shared dashboard, README and manuscript can continue to change as later milestones are added. The freeze command verifies an existing lock in read-only mode. The [lock](results/m6_locked_signatures.json) contains each signed weight in discovery spelling, a digest per vector, the planned direction and cutpoints, and SHA-256 checksums for the source and measurement files. Its top-level digest hashes compact, sorted, ASCII-escaped JSON with the `sha256` field removed at the top level only. The [download record](results/m6_cohort_provenance.json) separately records the complete file hash and commit. A checksum detects changes. Git history and the external retrieval times document the sequence of work.

The [replay command](scripts/m6_replay.py) verifies both the Git object and the working files. It checks the official adapter receipts, donor aggregation, Holm families, connected patches, all state assignments and the two exact site randomization tests. With `--refit-states`, it repools the compact GSE293065 counts by patch and recomputes state centers, all patient holdouts, the pseudobulk contrast and marker directions. It does not need model weights or external patient records.

Clinical replay verifies the Cox intervals, directions, pairwise discrimination differences, log-rank statistics, KM risk sets, ROC area and null tails. It regenerates every random gene set from the recorded expression means, deciles and seeds. Fully independent recomputation of Cox coefficients from expression and vital status requires the next step.

## Recompute the clinical results

The clinical entry points verify the lock, original Git commit and all locked inputs before reading any external clinical files or issuing a request. Public source files are pinned by URL and SHA-256. A changed download fails verification. Clinical files and individual score tables stay under the ignored directories `data/m6_clinical/` and `data/m6_cache/`. Do not add either directory to version control.

Install `curl` and R with the `survival` package. [Validation checks](results/m6/validation_checks.json) record the R and package versions used in the original run. The pipeline uses [R Cox models](scripts/m6_cox.R) with Efron ties and an [independent Python engine](src/smfvi_ft/m6/survival.py) for the univariate cross-check and the 1,000 matched sets per eligible cohort and score.

```sh
python -W error scripts/m6_fetch.py --lock-commit "$lock_commit"
python -W error scripts/m6_validate.py --lock-commit "$lock_commit"
```

A separate software check uses [statsmodels PHReg](https://www.statsmodels.org/stable/generated/statsmodels.duration.hazard_regression.PHReg.html) with Efron ties and [lifelines concordance](https://lifelines.readthedocs.io/en/latest/lifelines.utils.html) on the same complete cases. For this optional check, use statsmodels 0.14.6, lifelines 0.30.3 and pandas 2.3.3 in an isolated analysis environment, then run `python -W error scripts/m6_confirm.py --lock-commit "$lock_commit"`. The [coefficient and concordance audit](results/m6/model_agreement.csv) contains absolute numerical differences only.

The [field definitions](results/m6/CLINICAL_SOURCES.md) were recorded after inspecting the source formats and before scoring. Xena returned HTTP 403, so the TARGET-OS inputs are the GDC case, follow-up, clinical supplement and expression records. NCBI returned HTTP 404 for the annotation-only endpoint, so GPL10295 symbols come from the original SOFT platform table. We used GDC survival fields in all patients, including the three with discrepant supplement times.

The fetcher reuses checksum-verified files. On a new checkout, it requests the successful URLs in the release record. It does not switch annotations on replay. The validator uses the diagnostic specimens and clinical fields documented in the report for TARGET-OS and the source-defined five-year grouping for GSE21257. Replaying the release writes `data/m6_cache/clinical/reproduction.json` and leaves the published tables intact. If a live endpoint has changed, restore the matching snapshot under the filenames listed in the manifest. The API responses are mutable. A URL alone cannot guarantee byte-for-byte recovery.

### Optional independent checks

Use the existing numerical base with an isolated environment for the checks below. The second environment supplies the compatible pandas version for lifelines without changing the benchmark or scoring environment. R needs `survival` and `jsonlite` (tested with 3.8.6 and 2.1.0). The XLSX audit uses openpyxl 3.1.5. On a fresh checkout, after the primary validation replay, run the following from the repository root.

```sh
python -m venv --system-site-packages .venv/m6
.venv/m6/bin/python -m pip install pandas==2.3.3 statsmodels==0.14.6 lifelines==0.30.3 openpyxl==3.1.5 reportlab==4.5.1
mkdir -p .venv/m6/r-library
export R_LIBS_USER="$PWD/.venv/m6/r-library"
Rscript --vanilla -e 'if (!requireNamespace("jsonlite", quietly=TRUE)) install.packages("jsonlite", repos="https://cloud.r-project.org")'
.venv/m6/bin/python -W error scripts/m6_confirm.py --lock-commit "$lock_commit"
.venv/m6/bin/python -W error scripts/m6_raw_audit.py --lock-commit "$lock_commit"
.venv/m6/bin/python -W error scripts/m6_resample_check.py --lock-commit "$lock_commit"
```

The [raw-data audit](scripts/m6_raw_audit.py) passes the recorded gene indices, reference values and supplementary site fields to a [separate R implementation](scripts/m6_raw_audit.R). It re-reads the raw files, forms the input-panel means, independently checks decile membership, rebuilds scores and checks every control statistic and tail count. The [agreement table](results/m6/raw_agreement.csv) reports the greatest absolute differences. Blank AUC fields are intentional for TARGET-OS. The [resampling audit](scripts/m6_resample_check.py) expands bootstrap multiplicities into patient rows, computes concordance with lifelines and AUC by ranks, and compares all 144 limits. These are post-analysis arithmetic checks. They do not change the recorded weights, estimates or prespecified tests.

## Reconstruct the spatial analysis

This step is only needed to train new M6 representations. No benchmark from an earlier milestone is required. The [compact tissue](data/gse293065_compact/manifest.json) and [workspace QC extract](results/m6/workspace_qc.csv) are tracked. The metadata command downloads the GSE293065 series matrix if absent. It checks all included and excluded sections and regenerates the label-free tensors. Supply `--reports` with the original scaling reports directory to additionally verify both source CSVs against the extracted fields.

The four official adapters require the pinned M2 environments in `.venv/m2/`. If they are absent, create them with [the existing bootstrap](scripts/m2_bootstrap.py) as described in the [M2 environment notes](M2_PROTOCOL.md#commands). This installs the dependencies. Do not run the M2 experiment commands. The source and installation digests, package versions, upstream entry points and SpaMosaic neighbor probe must match the attested M2 build. Cross-platform installs can differ. The M6 code stops on a mismatch.

```sh
python -W error scripts/m6_prepare.py
python -W error scripts/m6_field.py
sh scripts/m6_official.sh
python -W error scripts/m6_domains.py
python -W error scripts/m6_replay.py --refit-states --rebuilt-fits --refit-domains --check-graph
```

Every M6 worker sets CPU thread limits before numerical imports. Runs use a single thread per worker. The official runner dispatches the four methods sequentially and keeps training logs in `data/m6_cache/logs/`. It resumes only matching inputs, settings and sources. Each field and official model uses seeds 17, 29 and 43. PCA is deterministic. The [fit ledger](results/m6/fit_receipts.json) records exact model, input and checkpoint digests. Elapsed time contributes to the complete checkpoint file digest. Use `--rebuilt-fits` to compare numerical payloads and `--check-fits` to require the original archived bytes. Both paths replay all neural-field posterior means and check pointwise centering. The `--refit-domains` option bypasses the patch cache and checks each of the 400 spatial readouts, including all 25 PCA controls, and every canonical patch against its original spot indices. The `--check-graph` option also reconstructs the superseded graph cutoff on those same embeddings. Stochastic upstream software or changes in hardware, libraries and precision can change numerical payloads.

In the original discovery run the M6 preparation, field, official and domain commands ran before the lock existed. The one-time freeze assembled the evidence and wrote the lock with exclusive file creation. The lock was committed and pushed before the first external request. Subsequent runs verify it. Never remove a lock to regenerate a score after seeing outcomes.

## Rebuild the presentation

Figure 9 uses ReportLab 4.5.1, Matplotlib's DejaVu Sans fonts and Poppler's `pdftoppm`. The PDF and SVG share vector geometry and the PNG is rendered at 400 dpi. The explorers embed their measurements and do not call a web service. In **Figure & data**, use **File** to select the estimate appendix, raw numerical agreement tables or any of the three NumPy archives. The combined builder needs the other released milestone files.

```sh
python -W error scripts/m6_tables.py
.venv/m6/bin/python -W error scripts/m6_fig9.py
python -W error scripts/m6_explorer.py
python -W error scripts/phase5_build_html_explorer.py
```

## Table guide

| Question | Tracked evidence |
|---|---|
| Which sections and spots were kept? | [All 26 GEO sections](results/m6/sections.csv), [source checks](results/m6/discovery_provenance.json), [input digests](results/m6/input_manifest.csv), [gene panels](results/m6/gene_panels.json) |
| Did a model fit fail or change? | [Set-aside pilot](results/m6/pilot_diagnostics.csv), [repeat comparison](results/m6/runtime_recheck.json), [final settings](results/m6/engine.json), [375 fit receipts](results/m6/fit_receipts.json) |
| How well did embeddings recover held genes? | [All runs](results/m6/readout_runs.csv), [section diagnostics](results/m6/spatial_sections.csv), [patients](results/m6/readout_patients.csv), [paired differences](results/m6/readout_summary.csv) |
| Where is each state? | [Spot and patch assignments](results/m6/spatial_atlas.npz), [section fractions](results/m6/section_fractions.csv), [patient-site fractions](results/m6/patient_site.csv), [matched patient changes](results/m6/state_support.csv) |
| How sensitive were patches to the graph update? | [Graph comparison](results/m6/graph_sensitivity.csv), [affected sections](results/m6/graph_sections.csv), [retired discovery-only vectors](results/m6/retired_graph_weights.json) |
| How did site and marker tests work? | [State shifts](results/m6/state_contrasts.csv), [exact site tests](results/m6/site_tests.csv), [null arrays](results/m6/site_randomizations.npz), [centers](results/m6/centers.csv), [patient folds](results/m6/discovery_folds.json), [signed stability](results/m6/marker_stability.csv) |
| Which clinical estimates were obtained? | [Gene coverage](results/m6/coverage.csv), [all Cox models](results/m6/cox.csv), [log-rank tests](results/m6/logrank.csv), [KM steps and intervals](results/m6/km_curves.csv), [metastasis](results/m6/metastasis.csv), [ROC points](results/m6/roc.csv) |
| Did independent implementations agree? | [R and Python](results/m6/validation_checks.json), [complete-case Cox fits](results/m6/model_agreement.csv), [raw reconstruction and controls](results/m6/raw_agreement.csv) |
| How do the scores compare with controls? | [Paired C and AUC](results/m6/paired_discrimination.csv), [matched null results](results/m6/matched_null.csv), [gene draws and statistics](results/m6/matched_controls.npz) |

### Array conventions

Use `numpy.load(..., allow_pickle=False)`. In `spatial_atlas.npz`, `<GSM>_row` is the original zero-based compact spot index. The corresponding `<GSM>_<method>` gives the state code 0–5 for S1–S6, with −1 for unclassified spots. The suffix `_patch` gives the section-local connected component index. The coordinates are `array_col × 0.05` and `array_row × 0.05√3` in millimeters after subtracting section minima. State IDs are local to a method.

In `site_randomizations.npz`, `<method>_auc` and `<method>_max` are the 3,360 leave-one-patient-out AUCs and maximum absolute area shifts. Index zero is the observed assignment. The clinical control archive uses `<cohort>__universe`, `__mean` and `__bin` for eligible discovery symbols and their expression means and zero-based deciles. `<cohort>__<signature>__draws` indexes that universe. The columns correspond to represented signature genes in sorted discovery-symbol order. The suffix `__wald_z` or `__auc` gives each draw’s test statistic. These arrays do not contain clinical patient identifiers.
