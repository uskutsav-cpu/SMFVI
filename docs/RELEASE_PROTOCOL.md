# Release candidate checks

This prospective execution note fixes two **exploratory** additions to the
existing M4b measurements. These runs reuse earlier datasets. This note is
a repository record, not independent preregistration.

## Synthetic replay

Run a single controller on CPU with one worker at a time. Keep the original
pilot, guarded matrix and earlier stops unchanged. Use the full M4b plan,
including its exact HSIC comparator, 20 training visits per spot, seed 17,
fingerprints, 8 GiB group limit, host-pressure safeguard and 180 s external
deadline. The M5b addition to the source file changes its file digest.
Compare the input and embedding hashes as well as the full GF settings,
training summaries, C2-NL, Δ_ID and landmark homology to the guarded series.

```sh
python m4b_atlas_scaling_benchmark.py --retime-only --idle-seconds 10
```

Require ten consecutive one-second samples with no other active Python,
system CPU utilization ≤30%, one-minute load below the logical CPU count and
no critical host pressure. Select the **first** trial in each cell with
the existing M4b contention flag false. The flag tests launch load against
logical CPUs and other Python CPU use (≥0.05 CPU seconds per sampling
interval), not all background activity. Keep every flagged attempt in the
JSON, irrespective of timing or status. Retain unflagged preflight guards,
pressure stops and timeouts as outcomes. Resume a failed worker or interrupted
GF run with the same switches plus `--resume`. Keep any replaced rows.
Do not run other project computations during the timed trials. "Solo" means
no detected competition by these rules on a live Mac, never exclusive hardware.

## Real spatial checks

* **Scale.** Use the two public breast Xenium and Xenium MT native expression
  caches in the M5 input manifest. Verify all six file digests before
  analysis. Draw 125,000 cells without replacement from each (seed 17), align
  shared measured genes by name, preserve within-section distances and
  separate coordinate frames to prevent cross-section graph edges. Fit
  RNA alone with section as the two-level technical reference, 20 epochs,
  default M4b settings and full reconstruction. Report time, kernel RSS,
  visits, residual, technical contrast and Δ_ID. Pass requires finite outputs,
  full visits, nonzero contrast and a maximum absolute mean below 10⁻⁵ on
  every row. This checks a property of the fitted decoder. Section and
  biology may be confounded. There is no paired truth across these assays.
* **Orthogonal measurement.** Use all four M4a human spatial CITE-seq sections
  (skin, spleen, thymus and tonsil), with all protein channels excluded from
  feature selection, the graph and the field. Within each section use the
  500 highest total-count RNA genes after excluding ERCC, 20 epochs and
  the full observed RNA grid. This is a transductive RNA representation.
  A single-level C2-NL residual is zero by construction. The two-section
  check above is the nontrivial gauge test.
* **Alignment endpoint.** For each section use the archived M2 five-fold
  spatial tiles with a one-spot Chebyshev buffer. Predict log1p protein counts
  per 10,000 with linear ridge on the 16-dimensional embedding. Standardize
  predictors within training rows and set the ridge penalty to 0.05 times
  training size. Include identically scored RNA PCA (16 components) and a
  control with coordinates and log RNA depth. No held-out protein informs
  the readout. Remove means within each 10 × 10 tile from out-of-fold
  predictions and measured values. Average Pearson correlations equally
  across all channels, scoring constant vectors as zero.
* **Decision.** Require positive mean within-tile correlation above the
  empirical 95th percentile of 199 seeded shuffles of intact protein vectors
  within 5 × 5 subtiles, in **each** section. Report every section and both
  controls regardless of pass/fail. This is a descriptive alignment check,
  without a claim of exchangeability, superiority, external validation,
  matched histology, clinical utility or exact recovery. The cohorts have
  been used in prior experiments.
* Run both jobs separately with single-thread environment variables and
  PyTorch intra-op and inter-op threads set to one. Log fit and total wall
  time, raw high-water marks (Darwin bytes, Linux KiB), GiB and status.
  Only aggregate receipts and digests go into Git.
