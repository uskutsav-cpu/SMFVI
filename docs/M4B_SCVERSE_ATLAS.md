# SMFVI-GF for scverse and atlas-scale checks

[Combined Figure 11](../results/figures/fig11_m4b_atlas_scaling.pdf) · [Offline explorer](../results/SMFVI_GF_Explorer.html#tabM4b) · [Protocol](RELEASE_PROTOCOL.md) · [Replay CSV](../results/m4b_retime/m4b_atlas_scaling_runs.csv) · [Full replay and excluded attempts](../results/m4b_retime/m4b_atlas_scaling_stats.json)

## Three measurements at 250,000 synthetic spots

All three use the same seed, 500 genes, 32 proteins, 20 epochs, 5 million visits and 9,780 supported RFF-HSIC steps. The first two measurements at 250,000 spots were flagged for contention. The first unflagged replay at that size took 179.32 s at 1.232 GiB. Input and embedding hashes matched at all four GF sizes. Across six methods and four sizes, 11 workflows completed. The replay recorded 9 allocation guards, 1 host-pressure stop and 3 timeouts.

| Series | Wall time (s) | Peak RSS (GiB) | Launch load | Other active Python, peak | Flagged |
|---|---:|---:|---:|---:|---|
| Pilot | 224.33 | 0.834 | 4.86 | 3 | Yes |
| Guarded | 204.38 | 0.968 | 5.56 | 3 | Yes |
| Quiet replay | 179.32 | 1.232 | 1.87 | 0 | No |

The [pilot](../results/m4b_gf_replay.json), [guarded measurements](../results/m4b_atlas_scaling_stats.json) and [earlier stops](../results/m4b_host_stops.json) remain intact. A guard, timeout or interrupted job is never a completed runtime. The pilot SpaMosaic 250k manual interruption has no completed record. Across the guarded matrix 22 of 24 cells were flagged, including all GF cells. The guarded matrix had 11 completions, 9 G, 3 P and 1 T.

## Idle-gated replay

| Method | 5k | 25k | 100k | 250k |
|---|---:|---:|---:|---:|
| SMFVI-GF | 6.31 | 20.00 | 77.44 | 179.32 |
| Original SMFVI | 2.14 | G | G | G |
| MEFISTO | 50.45 | G | G | G |
| SpaMosaic | 13.23 | 67.22 | T | P |
| SpatialGlue | 10.35 | G | G | G |
| scVI | 25.87 | 125.89 | T | T |

Values are workflow seconds. **G** is an allocation preflight beyond 8 GiB. **P** marks system-wide memory pressure. **T** is the 180 s external process deadline. These reflect resource limits and different workloads. The [archived CSV](../results/m4b_atlas_scaling_runs.csv) retains the earlier trial flags. No stopped duration was used to estimate a speed advantage.

One worker ran at a time. The first unflagged outcome per cell was retained, including stops. The JSON includes the exact-HSIC oracle and 20 excluded attempts. Launch required ten quiet samples. Other Python CPU usage of at least 0.05 seconds per sampling interval or launch load at least eight triggered exclusion. This operational definition of solo cannot exclude all background tasks. Controller waiting time includes pauses between trials while preparing other release checks. Darwin kernel RSS is measured in bytes. At 250k the release worker recorded 1323122688 and wait4 recorded 1323122688. Divide their maximum by 2³⁰.

The benchmark worker remained byte-identical. Adding the M5b registered head changed the engine file digest. The [release audit](../results/release_audit.json) checks input and embedding bytes, epochs, visits, model settings, finite perturbation diagnostics, C2-NL and landmark persistence. The 250k runs used 512 landmarks with 511 finite H₀ and 323 finite H₁ bars.

## Measured tissue checks

[Two breast sections](../results/real_gate/xenium.json) supplied 125,000 cells each and 377 shared genes. An [earlier pressure stop](../results/real_gate/xenium_host_stop_01.json) occurred after 194.37 s at 0.692 GiB with warning pressure and 263.7 MiB recent host swap growth. The retry took 177.73 s (176.84 s fit, 183.39 s total process), 1.019 GiB, with contention. All 250,000 rows passed C2-NL, maximum 2.38 × 10⁻⁷, maximum technical effect 0.000185 and finite perturbation RMSE 0.01375.

**The fitted model was unstable.** The execution criterion passed, while the training loss rose from 1.38 to 1,642,688. A [post hoc repeat](../results/xenium_loss_audit.json) reproduced the input, embedding and training summary exactly. The alignment term jumped in epoch 8 and dominated epoch 20. No claim of convergence or biological accuracy follows. The first diagnostic instrumentation attempt exited before completing the first optimizer update because PyTorch wrapped that call. The corrected observer locates the training frame. The underlying training code remained unchanged.

[RNA-to-protein alignment](../results/real_gate/protein.json) took 19.01 s across four sections (40.67 s total process), peak 0.546 GiB, with contention. The criterion passed for all 282 channels considered together within each section. Single-level centring is trivial. RNA was available at test locations. The readout used spatially held-out protein labels and local shuffles.

| Section | GF | RNA PCA | Coordinates + depth | Shuffle 95% |
|---|---:|---:|---:|---:|
| Skin | 0.152 | 0.116 | 0.151 | 0.058 |
| Spleen | 0.069 | 0.129 | 0.155 | 0.029 |
| Thymus | 0.131 | 0.124 | 0.125 | 0.035 |
| Tonsil | 0.078 | 0.084 | 0.088 | 0.044 |

Reproduce using the local processed inputs referenced in the [M5 manifest](../results/m5/input_manifest.json). Use separate output paths. These commands do not fetch or redistribute measurements.

```sh
python release/release_real_gate.py --mode xenium --atlas "$ATLAS" --out scratch/tissue
python release/release_real_gate.py --mode protein --input data/m2_input --out scratch/tissue
python release/xenium_loss_audit.py --atlas "$ATLAS" --out scratch/loss.json
```

## Merged wheel

The [release receipt](../results/release_install_verification.json) supersedes the branch-only installation check below. The merged wheel SHA-256 is `93e697378af4e9214fd34ea32f42ea93359ab9fe012423918b3441f189395be1`. Both tutorials ran against the installed build. The distribution includes the M5 modules used by the registered head.

## Ten-line quickstart

Run `python -m pip install .` from the checkout with Python 3.10 or newer.
Use `python -m pip install '.[spatialdata]'` for the official SpatialData container.

```python
import smfvi_gf as gf
import anndata as ad
import numpy as np
from scipy.sparse import csr_matrix
rng = np.random.default_rng(8)
adata = ad.AnnData(csr_matrix(rng.poisson(0.3, (128, 40)), dtype=np.float32))
adata.obsm["spatial"] = rng.uniform(0, 100, (128, 2))
adata.obs["batch"] = np.arange(128) % 4
gf.fit_anndata(adata, batch_key="batch", epochs=2)
assert adata.uns["smfvi_gf"]["c2nl_max_abs_error"] < 1e-5
```

`fit_anndata` annotates and returns the input by default. Pass `copy=True` to
keep the original. Supply fully observed, in-memory CSR, CSC or dense data,
two spatial coordinates per row and an optional batch column. Select counts
with `layer="counts"`. Use `aux_key="protein"` for an `obsm` matrix or
`adata_aux=other` for an AnnData with identical observation names and order.
Without either, SMFVI-GF uses the primary view.

`gf.fit_spatialdata(sdata, table_key="table", batch_key="batch")` fits and
returns the selected AnnData in `sdata.tables`. The same call works with a
duck-typed container. Both entry points accept a custom `spatial_key`.

| AnnData field | Contents |
|---|---|
| `obsm["X_smfvi_gf"]` | Support-preserving embedding, 16 columns by default |
| `obsm["X_smfvi_gf_bio"]` | Biological posterior means |
| `layers["smfvi_gf_reconstructed"]` | Dense float32 fitted values on the input scale. Set `store_reconstructed=False` to omit this layer. |
| `uns["smfvi_gf"]` | Version, hyperparameters, C1 support, C2-NL residual, Δ_ID probe, visits, timings and peak RSS |

Nonnegative inputs use log1p counts per 10,000. Signed arrays retain
their input scale. The API reads sparse inputs in row blocks. A requested
250,000 × 500 float32 reconstruction alone occupies 0.466 GiB.

```sh
smfvi-gf info
smfvi-gf benchmark
smfvi-gf audit fitted.h5ad
smfvi-gf audit counts.h5ad --refit --batch-key batch --aux-key protein
```

The audit reads the stored report or fits an unannotated table in memory.
Use `--refit` after changing the data or fit settings. The command does not
write to the input file.

## Archived guarded scaling on a shared Mac

Each completed cell gives **wall seconds / peak GiB**. The last column gives
the log-log slopes for time (α) and RSS (β) from completed sizes only. Two
points give a descriptive slope and one point cannot identify a slope.

| Method | 5k | 25k | 100k | 250k | α / β |
|---|---:|---:|---:|---:|---:|
| **SMFVI-GF** | 7.269 / 0.619 | 34.461 / 0.632 | 82.781 / 0.753 | **204.385 / 0.968** | 0.830 / 0.110 |
| Original_SMFVI | 2.640 / 0.832 | G | G | G | — |
| MEFISTO | 117.287 / 1.572 | G | G | G | — |
| SpaMosaic | 21.780 / 0.539 | 83.179 / 1.003 | P | P | 0.833 / 0.386 |
| SpatialGlue | 20.828 / 0.734 | G | G | G | — |
| scVI | 62.805 / 0.533 | 155.150 / 0.585 | T | P | 0.562 / 0.058 |

**G** means `oom_guard` before a known allocation above 8 GiB. The dense
legacy ring and SpatialGlue each hold at least two float64 N × N matrices,
requiring 9.31, 149.01 and 931.32 GiB at the three larger sizes. MEFISTO's
six-factor `Sigma_Node_sparse` initializes six such matrices, requiring
27.94, 447.03 and 2,793.97 GiB. These are allocation bounds. No process
allocated those totals or exhausted 8 GiB of RSS.

**P** means `oom_guard` on host pressure. The watchdog stops on critical
macOS pressure or a warning with at least 256 MiB of system swap growth in
five sampling intervals. **T** means `timeout` at the 180 s external process
deadline. The following are interrupted attempts. Their elapsed times include
startup and input generation.

| Method | Spots | Stop | Signal at (s) | Peak GiB | Trigger |
|---|---:|:---:|---:|---:|---|
| SpaMosaic | 100k | P | 22.435 | 0.800 | 315.6 MiB swap growth |
| SpaMosaic | 250k | P | 25.395 | 1.493 | 295.8 MiB swap growth |
| scVI | 100k | T | 180.012 | 0.680 | Process deadline |
| scVI | 250k | P | 150.241 | 0.703 | 403.6 MiB swap growth |

**Contention.** Each cell gives launch load average over one minute / peak
number of other active Python processes. A dagger marks a trial with
`parallel_contention_detected=True`. The rule flags a launch load of at
least eight or another Python process consuming at least 0.05 CPU seconds
in a roughly one-second interval.

| Method | 5k | 25k | 100k | 250k |
|---|---:|---:|---:|---:|
| SMFVI-GF | 11.24 / 2† | 9.06 / 4† | 7.87 / 3† | 5.56 / 3† |
| Original_SMFVI | 8.43 / 0† | 7.66 / 0 | 7.21 / 0 | 6.87 / 2† |
| MEFISTO | 7.07 / 4† | 9.76 / 3† | 10.64 / 4† | 11.29 / 5† |
| SpaMosaic | 11.26 / 4† | 11.01 / 3† | 5.25 / 2† | 7.03 / 3† |
| SpatialGlue | 10.02 / 5† | 12.34 / 4† | 12.17 / 4† | 11.64 / 4† |
| scVI | 9.86 / 6† | 9.34 / 3† | 11.22 / 8† | 4.55 / 3† |

The 11 completed fits used different objectives and budgets. Compare feasibility
under load. The slopes do not establish asymptotic complexity or accuracy. Fixed costs and
macOS memory compression affect RSS. The O(N) and O(N²) reference lines
start at 0.373 GiB at 5k.

## What ran at 250,000 spots in the guarded series

| Phase | Seconds |
|---|---:|
| Prepare inputs, construct the sparse 20-neighbor graph and apply order-12 Chebyshev heat diffusion | 4.063 |
| Train in float32 for 20 epochs with C1 support and RFF-HSIC | 191.230 |
| Infer in batches, reconstruct all 500 genes and audit the gauge | 7.558 |
| Compute H₀/H₁ on 512 density-stratified landmarks with Ripser | 1.534 |
| **Total** | **204.385** |

- **Coverage.** Seed 17 generates four warped sections at a nominal 12 µm
  pitch with regional signals, islands and rings. Each spot has 500 RNA
  counts and 32 protein measurements. Every method received identical input
  hashes at each size. At 250k the CSR matrix had 12,820,717 nonzeros.
  Every row received exactly 20 training visits, for 5,000,000 visits and
  9,780 optimizer updates.
- **C1 and HSIC.** The paired model applies the M4a cosine overlap rule within
  shuffled blocks of at most 512 rows. All 9,780 updates used the supported-row RFF-HSIC
  penalty. A separate worker compared 128 random Fourier features with the
  exact normalized RBF statistic on all 5,000 biological embeddings at
  matching bandwidths. The estimates were 0.007959 and 0.008111,
  respectively, an absolute error of 0.000151. The 16-draw mean was 0.008111.
- **Gauge.** At fixed biological state, the technical decoder contrast
  subtracts its uniform mean over the four observed batch levels. Under
  `torch.inference_mode()` the largest absolute mean across all 250,000 rows
  and 500 genes was **4.7684 × 10⁻⁷**. The largest absolute contrast was 1.257.
  Separately, the Δ_ID search on 128 rows found a feasible RMSE gap of
  0.01328 at prediction drift 0.01346 within the 0.015 budget. This finite
  search gives a lower bound.
- **Topology.** Sixty-four landmarks from each octile of the 16th-neighbor
  radius yielded 511 finite H₀ bars and 323 finite H₁ bars using a coupled
  spatial and latent distance. Training and inference used every spot.

## Measurement and reproduction

The sequential CPU workers used one numerical thread and niceness +10 on
macOS 26.5.1. The parent sampled RSS with psutil about every 20 ms and
enforced the process-group cap. On Darwin, `ru_maxrss` is in bytes. The
250k SMFVI-GF worker and `wait4` both reported 1,039,548,416 bytes, or
0.9682 GiB after division by 2³⁰. The sampled peak was 0.9643 GiB. The fit
timer excludes imports and generation of the synthetic input. Total process
time was 223.887 s. The 180 s deadline applies only to comparators.

Original_SMFVI used the Phase 4 paired trainer for 20 epochs with an explicit
dense spatial ring. The quadratic cost comes from this ring implementation.
The official [M2 registry](../baselines_registry.json) supplied the adapter
and implementation hashes, versions and settings for MEFISTO (mofapy2 0.7.5,
30 iterations), SpaMosaic (`cc133675`, 100 epochs), SpatialGlue (`7c976d81`,
200 epochs) and scVI (scvi-tools 1.5.3, 60 epochs). The first three used
joint adapters. scVI used the 500 RNA genes in CSR with the M2 CPU settings.

A [repeatability check](../results/m4b_gf_replay.json) matched input and
embedding hashes, training summaries, C2-NL residuals and landmark results
at all four sizes. The first 250k fit took 224.328 s at 0.834 GiB. The comparison restarted
with the host-pressure safeguard after a manual stop during the first 250k
SpaMosaic attempt. Only system-interrupted trials were retried in the
guarded series. [Earlier stops](../results/m4b_host_stops.json) are separate
from the 24 reported observations.

### Historical wheel and current commands

The [pre-merge installation receipt](../results/m4b_install_verification.json) verifies
`smfvi_gf-1.0.0-py3-none-any.whl` in an isolated Python 3.13.13 environment
from `/tmp` with `PYTHONPATH` unset. CSR, CSC and dense float32 produced finite
128 × 16 embeddings and 128 × 40 reconstructions. H5AD round-trip, duck-typed and
official SpatialData 0.9.1, `pip check` and all three CLI commands passed.
The verifier removed the external environment and build products.

Pre-merge wheel SHA-256 was `53fd5bca21e373cfde8158951725975e1e282e354d4d2e1c77e05d3de1b7ce82`.

From a clean checkout, install the build requirements, then use the
existing verified M2 environments. The wheel build disables index access.
Pass `--wheelhouse /path/to/wheels` to the verifier for fully offline dependency
installation. The optional `sota` dependencies alone do not recreate the
four pinned M2 interpreters.

```sh
python -m pip install 'setuptools>=77' wheel
python m4b_verify_install.py --spatialdata
python -m pip install '.[dev,topology]'
export M4B_M2_ENV=/path/to/.venv/m2
python m4b_atlas_scaling_benchmark.py
python scripts/submission_figures.py
```

To replay the release selection, run the following on a quiet machine. Use a separate destination to preserve published evidence. Add `--resume` for interrupted work under the identical code and protocol. Back up temporary trial logs before starting a fresh controller.

```sh
python m4b_atlas_scaling_benchmark.py --retime-only --idle-seconds 10 --output-dir scratch/new_replay
```

The release uses `results/m4b_retime` by default. Historical measurements remain unchanged. Avoid regenerating the historical figure. Use `scripts/submission_figures.py` to plot the combined result.

### Verification on the M4b branch

On the checkout based on `1e6b968`, `python -m pytest -q -W error` passed
151 tests, including 17 M4b checks, with zero warnings. The full suite
uses the existing project inputs and Lean 4.15.0. The M3 provenance test
reads the official installations and source checkouts at `.venv/m2` and
`repos/m2` inside the checkout, independently of `M4B_M2_ENV`. Both Lean
files passed with warnings treated as errors (22 gauge and 21 resolution
theorems). The 198 frozen checksums and 27 additional M5 checksums matched.
