# M4a · C1 integration and sparse coupled diffusion

[Results](results/m4a/REPORT.md) · [Figure 10](results/figures/fig10_m4a_sparse_scaling.pdf) · [Offline explorer](results/SMFVI_GF_Explorer.html#tabM4a) · [M2 benchmark](M2_PROTOCOL.md)

## What changed

The public paired model is `smfvi_ft.SMFVI_GF`. `SMFVI_GF_C1_Guardrailed` and the older `SMFVIGF_Paired` name resolve to the same class. The default setting is `c1_guardrail=True`. The integration method returns two representations so the original M1 score remains reproducible. The [M4a integration table](results/m4a/integration_runs.csv) calls them `SMFVI_GF` and `M1_C1_latent`. Its `historical_model` column identifies the matching row in M1 when one exists.

| Use | Path | Data boundary |
|---|---|---|
| Integrate observed sections | `model.fit_integration(...).embedding` | All measured modalities on the integration rows, batch IDs and coordinates |
| Reproduce the archived C1 row | `model.fit_integration(...).latent` | Same fit, before the M4a readout |
| Test global batch HSIC | `SMFVI_GF(..., c1_guardrail=False)` | Same inputs, global HSIC weight 0.35 unless explicitly overridden |
| Predict missing RNA in one section | `smfvi_ft.paired.train_paired` | Training RNA, coordinates and measured companion covariates |
| Apply spatial heat | `model.coupled_features` with `diffusion="chebyshev"` | Observed companion and coordinates only |
| Estimate spectral dimension | `smfvi_ft.spatial_topology.coupled_spectral_dimension` | Sparse Chebyshev trace above 512 spots, exact small-graph reference by default |

The confounding model's C3 penalty relates biological and nuisance latents in a separate synthetic experiment. Its definition, the atlas model and all Lean statements retain their earlier meaning.

## Minimal API

Set the CPU policy before importing numerical libraries in every interpreter. Every executable under `scripts/` installs this policy. Multi-process launchers also apply it in the worker. The inter-op setter is guarded when several modules share one interpreter because PyTorch permits the setting only once.

```python
import os
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import numpy as np
from smfvi_ft import SMFVI_GF
from smfvi_ft.sparse_diffusion import build_coupled_graph

rng = np.random.default_rng(7)
xy = rng.uniform(0, 30, (1024, 2))
observed = rng.normal(size=(1024, 24))
graph = build_coupled_graph(xy, observed, sigma=2.2, k=20)
low = graph.heat(observed, time=2.0, order=24)
high = observed - low

# The public expert casts its final feature matrix to float32.
model = SMFVI_GF(24, 2, 128, diffusion="chebyshev")
expert = model.coupled_features(xy, observed, sigma=2.2, k=20, time=2.0, order=24)
np.testing.assert_array_equal(expert, low.astype(np.float32))
```

For fully observed integration, seed Torch **before** constructing the model. Supply one coordinate row, a measured companion row, a standardized RNA row and one batch label per spot. The C1 score defaults to the concatenated companion and RNA matrices. The historical human benchmark uses the original standardized protein panel in `support_features` before reducing the encoder input to 24 protein PCs. Use [the cohort builder](scripts/m4a_guardrail.py) for that exact comparison.

```python
# Continue in the same single-thread interpreter. Synthetic integration inputs only.
batch = np.repeat([0, 1], 512)
target = rng.normal(size=(1024, 128))
torch.manual_seed(7)
model = SMFVI_GF(24, 2, 128)
result = model.fit_integration(xy / 30.0, observed, target, batch, seed=7)
assert result.embedding.shape == result.latent.shape == (1024, 16)
```

The ordinary forward method remains a differentiable encoder and decoder. Its `z_bio` output is the latent. Fit integration to obtain the support-preserving embedding. A one-section fold has no cross-batch penalty, so toggling C1 cannot change that fold's predictions. The diffusion setting applies to `coupled_features` and the single-section trainer. Fully observed integration keeps the M1 companion inputs. It does not build a spatial graph between sections with unrelated coordinate systems.

## C1 and the preservation diagnostic

The [C1 implementation](src/smfvi_ft/c1.py) compares each spot's five closest cross-batch and within-batch cosine neighbors, excluding itself. Let $r_i$ be the ratio of the two mean similarities. The original weight is $w_i=\operatorname{clip}((r_i-0.52)/0.28,0,1)$. Missing support or a nonpositive within-batch reference gives zero weight. The search processes 256 rows at a time. Exact cosine search takes quadratic time in the number of integration rows. It is outside the spatial scaling experiment.

If the weights sum to less than one, the alignment penalty vanishes. Otherwise the alignment term is 0.65 times the weighted mean squared distance to the detached mean of up to three cross-batch anchors. The HSIC term applies only when at least 32 spots have $w_i>0.35$. It uses up to 192 of those spots, more than one batch, and coefficient $0.04\,\bar w$. Unsupported rows receive zero direct alignment gradient. Shared parameters still couple rows during optimization. Global HSIC on a random sample of up to 256 spots requires the explicit ablation setting.

The **M4a readout** was added after the archived C1 latent missed the marker criterion. For centered latent $Z$ and centered measured companion $M$, form

$$
A=\left[ Z,\ (1-\bar w)\frac{\lVert Z\rVert_F}{\lVert M\rVert_F}M\right].
$$

Use the leading 16 scores of $A$ for the 16-dimensional benchmark. At full overlap the readout returns the original latent. A constant companion contributes no variation. If only the latent is constant, the companion keeps its own scale before applying the unsupported fraction. The readout uses no marker identities, organ-specific coefficients or six-cluster labels. Earlier results in M1 and M2 refer to the original latent. The change is a response to an observed failure on this cohort, so the rerun is a diagnostic on known data.

All three [M2 cohorts](src/smfvi_ft/m2/integration.py) retain the same spot IDs, batches, gene panels, surrogate labels, reference PCs and five seeds. The shared biology score must reach **90%** of unintegrated PCA per seed. In the four human organs, mean five-fold ridge marker $R^2$ must also reach **85%** of its PCA reference. Marker expression and biology proxies come from this fully observed cohort. They do not provide independent validation on new organs. The primary comparisons retain the M1 hidden width of 96. We also fit all three cohorts with the public constructor and no optional arguments (hidden width 64). The human cross-organ controls include protein PCA alone and the identical readout applied to global HSIC. All representations have 16 columns. The 45 fits yield 70 scored representations across 15 cohort–seed pairs. We report iLISI, batch scores, ARI and NMI alongside preservation.

## Paired reconstruction and the optional loss

The [paired runner](scripts/m4a_paired.py) reads the 70 archived M2 fold fingerprints. It reconstructs the full coordinate and measured companion grid, including guard spots. Replacing all excluded RNA rows must leave every tensor in `PairedFold` byte-identical. Scoring receives the held-out targets through a separate object. The original [M2 verification](scripts/m2_verify_inputs.py) independently checks 70 paired and 50 patient partitions.

For a direct implementation comparison, [the reference runner](scripts/m4a_reference.py) loads the original model, preprocessing, training and scoring files from Git commit `fb74571e3d8b3d868fe1b6e49ca60f981162b3d6` into a temporary directory. It relocates only path constants and enables Torch's sparse tensor invariant checks. It uses the original paired workspace and the frozen neighbor gather. The new code independently reconstructs the M2 inputs. Each key must match the historical refit's prediction digest exactly and every defined endpoint within 10⁻¹⁰. Hashes include array shape, dtype and bytes.

The first comparison with the archived score CSV flagged five E13 fold 3 keys above 10⁻⁷. Repeating the old implementation under the same thread policy separates pre-existing differences from any change in this release. The [error ledger](results/m4a/replay_errors.csv) reports both comparisons. Tests retain every key, verify the precise set of discrepant archived rows and check 10⁻⁷ agreement of primary group means. The archived CSV remains the original record.

The separate [E13 marker maps](results/phase4/gse263333/gse263333_marker_maps.npz) contain seed 17 predictions for four genes. After prediction, match each held-out coordinate and observed marker to the archived array. The [fold ledger](results/m4a/paired_folds.csv) counts exact differences and reports the maximum absolute error and minimum per-gene correlation between the original and replayed predictions. All other sections leave the marker fields empty.

The two arms use the same seeds, initial weights, training RNA, folds, training duration, optimizer, gauge anchor and one-step expert. Protein sections use 90 epochs and the upgraded E13 Mux recipe uses 110. The comparator adds one fixed coefficient, 0.02, to a training-only consistency loss. No search over that coefficient uses the confirmation tissues. The default coefficient is zero.

Let $L=I-S$ be the normalized Laplacian built on **training coordinates and measured training companion rows only**, and let $V$ contain the leading 16 right singular vectors of standardized training RNA. For each column $j$ of $LXV$, define

$$
a_j(X)=\sqrt{\operatorname{mean}_i (LXV)_{ij}^2+10^{-6}},
\qquad
\mathcal L_{\rm extra}=\operatorname{mean}_j(a_j(\hat Y)-a_j(Y))^2.
$$

The loss matches high-frequency amplitude, which need not preserve loops. Actual coupled H₁ Wasserstein distance is scored independently on the original bounded samples. The two development tissues, `humantonsil` and `mousespleen`, stay separate. Each arm covers 142 matched keys, including 124 keys on the remaining 12 sections. The original topology mask selects 54 keys overall and 48 on those 12. Average keys within section first and then weight sections equally. Report Laplacian minus default with 10,000 section bootstrap resamples seeded at 2026.

The four primary endpoints reuse the five official M2 family results. The analysis pairs defined values before averaging. The spatially constant human spleen prediction removes one matched key from MEFISTO correlation contrasts only. The 20 exact two-sided section sign-flip tests share a Holm correction. The Laplacian, topology and integration comparisons are exploratory and outside that family.

## Graph definitions and computational cost

[The sparse engine](src/smfvi_ft/sparse_diffusion.py) queries a single-threaded spatial k-d tree for $k$ non-self neighbors. It computes affinities only on those edges in bounded blocks. The default feature bandwidth squared is the median squared feature distance on those edges, floored at $10^{-4}$.

$$
W^\to_{ij}=\mathbf{1}_{j\in\mathcal N_k(i)}
\exp\!\left(-\frac{\|s_i-s_j\|^2}{2\sigma^2}-\frac{\|m_i-m_j\|^2}{2\delta^2}\right).
$$

The original paired expert applies the directed row-normalized transition once in CSR. Rows with mass at most $10^{-8}$ use uniform non-self weights. This preserves the frozen training signal. For heat, use $W=(W^\to+(W^\to)^\top)/2$, $D=\operatorname{diag}(W\mathbf1)$ and $S=D^{-1/2}WD^{-1/2}$. Isolated spots stay fixed under heat. The normalized Laplacian spectrum lies in $[0,2]$, so $S$ has spectrum in $[-1,1]$.

For $H_t=\exp[-t(I-S)]$, stream $T_0=X$, $T_1=SX$, $T_{j+1}=2ST_j-T_{j-1}$. Weight the first term by $e^{-t}I_0(t)$ and subsequent terms by $2e^{-t}I_j(t)$ using scaled modified Bessel functions. The omitted coefficient sum bounds $\|\hat H_t X-H_t X\|_F/\|X\|_F$ up to roundoff. The default heat readout applies $D^{-1/2}H_tD^{1/2}X$ to preserve constants. The directed one-step expert and reversible heat encode distinct smoothing assumptions. A degree-24 heat run at $t=2$ is a computational benchmark. Paired accuracy remains attributed to the validated directed expert.

For $N$ spots, $d$ channels and degree $p$, filtering costs $O(p\,Nkd)$ work and $O(Nk+Nd)$ inference storage with two recurrence states and an accumulator. For fixed $p,d$ the filtering cost is $O(Nk)$. A normalized CSR graph has at most $2Nk+N$ entries. The edge-search stage has its own cost, typically $O(N\log N+Nk)$ in these two-dimensional examples. The sparse claim covers diffusion and fixed-probe trace estimation. It excludes exact C1 search, dense validation oracles, persistent homology and a complete training run.

## Numerical gates

- [Dense references](scripts/m4a_equivalence.py) use full spatial and feature distances, verify the k-neighbor mask, build the kernel independently and apply `scipy.linalg.expm`. Synthetic graphs cover jitter, irregular sampling and disconnected components. The fifth graph uses real measured E13 histone features. Five graphs, six times from 0.125 to 8 and eight degrees give 240 convergence rows.
- At degree 32, absolute and relative float64 heat errors, the independent one-step reference, conservation of constants and the signal gradient must meet $10^{-10}$. The float32 decoder comparison uses $10^{-6}$. Each of the 70 paired grids also has an independent historical gather-and-sum comparison.
- Each scaling worker separately checks **every spot and all 24 channels** against the Taylor action `scipy.sparse.linalg.expm_multiply` on the same sparse Laplacian. The oracle runs after recording the five-stage peak. It must pass both absolute and relative $10^{-10}$ bounds. The four-channel Torch adjoint is checked against an independent SciPy sparse recurrence.
- The [independent 100,000-spot check](results/m4a/full_heat.csv) starts afresh from the seed 7 grid and promotes the 24-channel input to float64. It rebuilds the spatial edges and both Gaussian factors, then normalizes the symmetric weights by row. It applies `expm_multiply` to $t(P-I)$ for $P=D^{-1}W$, independently of the symmetric heat routine. All six times check the random-walk output, constant preservation and degree-weighted mean to $10^{-10}$. The public expert must match the float32 cast exactly and the independent reference within $10^{-6}$. This verification runs outside the timing sweep.
- The earlier spectral dimension uses the positive part of the lazy walk, $P(\tau)=N^{-1}\sum_i [1-\rho+\rho\lambda_i(S)]_+^\tau$ and $D_s=-2\,d\log P/d\log\tau$. For up to 512 spots the default retains exact eigenscores. At larger sizes the code projects the clipped powers by a cosine transform and reuses Chebyshev moments across nine times. Degree 64 and 32 seeded Rademacher probes in blocks of eight are the defaults.
- Full-basis checks on small graphs separate polynomial truncation from probe noise. At $\rho=0.5$ the integer powers are polynomials. At $\rho=0.8$ the clipping kink leaves truncation error. Probe standard errors address the trace sampling step only. They exclude polynomial bias and uncertainty in the log derivative. Neither those estimates nor H₁ distances inherit the heat tolerance.

## Profiling design

[The benchmark](scripts/m4a_scaling.py) runs one fresh CPU worker at a time. Each seed permutes the grid order. There are five seeds (7, 17, 29, 43, 59), eight sizes (1,000 to 100,000 spots at $k=20$) and three additional widths ($k=5,10,40$ at 25,000 spots). Jittered two-dimensional lattices and 24 spatially varying channels provide fixed-density inputs. Every worker verifies the environment and Torch thread counts before and after profiling, checks the numerical pools visible to `threadpoolctl`, and rejects dense graph conversions and eigensolvers.

| Recorded stage | Timed work |
|---|---|
| `build` | Spatial neighbor search, coupled weights, symmetrization and normalization |
| `heat` | Degree-24 random-walk heat at time 2 on all 24 channels |
| `readout` | Fixed, randomly initialized GF forward pass on every row, 128 outputs in batches of 2,048 |
| `trace` | Nine return estimates and spectral dimensions, degree 64, 32 probes |
| `adjoint` | Sparse Torch conversion, forward, backward and four-channel reference |
| `oracle` | Independent exponential action after the five-stage measurement |

The raw rows include wall and process CPU time. `core` sums build and heat. `total` sums the first five stages only. Process startup, fixture generation, the 256-spot warm-up, cleanup and the oracle are separate. Peak RSS comes from the process high-water mark, including the interpreter. `additional_peak_mib` subtracts the post-warm-up high-water mark with inputs resident. RSS may vary with compression and host load. Graph bytes count actual CSR buffers and the degree vector. MiB means $2^{20}$ bytes. Each main regression uses all configuration medians on its axis. The ordinary linear regression has a free intercept, and the power-law exponent is the slope on log–log axes. To check sensitivity to run order, the report also fits a separate size exponent for each seed and gives their range.

The regression tests check the published data for near-linear time growth. For heat, construction plus heat and the five-stage wall time, the measured size exponent must lie within 0.1 of one. Linear fits with an intercept must reach R² of 0.99 against both size and neighborhood width. These descriptive checks were added after measurement. Times on other hosts can differ. Fixed overhead is substantial when varying only the neighborhood width. The complexity argument follows from the stored edges and sparse multiplication count.

## Reproduce

Use the same Python environment as [M2](m2-requirements.txt) and Lean 4.15.0. Run from the repository root. The compact E13 data, frozen scores and figure source tables are tracked. A full paired or integration refit requires the prepared `M2_INPUT` tree from the [M2 measurement procedure](M2_PROTOCOL.md). The original input checks additionally require the two private source archives. The full cache gate needs all 2,085 local official fit files under `archives/m2` or `M2_CACHE`.

For the original M1 tests in the unified suite, set `SMFVI_ATLAS_ROOT` to the original atlas project containing `smfvi/nuisance.py` and `SMFVI_PAIRED_WORK` to the paired workspace containing `next/data.py` and `input/`. The M4a tests and numerical benchmarks can run directly from a checkout without these two workspaces.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONHASHSEED=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
shasum -a 256 -c results/m4a/frozen.sha256
lean -DwarningAsError=true formal/GaugeIdentifiability.lean
python -m pytest -q -W error tests/test_m4a_*.py

# Rebuild the publication assets from the checked-in measurements
python -W error scripts/m4a_report.py
python -W error scripts/m4a_figures.py
python -W error scripts/phase5_build_html_explorer.py

# Regenerate numerical checks and run a new timing experiment separately
python -W error scripts/m4a_equivalence.py --full-size --output /tmp/smfvi-check
python -W error scripts/m4a_scaling.py --output /tmp/smfvi-profile

# With prepared M2 inputs, reproduce the biological comparisons
python -W error scripts/m4a_guardrail.py --output /tmp/smfvi-replay
python -W error scripts/m4a_paired.py --output /tmp/smfvi-replay

# With Git history and SMFVI_PAIRED_WORK, refit both versions on the same host
python -W error scripts/m4a_reference.py --output /tmp/smfvi-reference
python -W error scripts/m4a_paired.py --output /tmp/smfvi-replay \
  --reference /tmp/smfvi-reference/reference_runs.csv
M2_REQUIRE_CACHE=1 python -m pytest -q -W error
```

The timing, equivalence and comparison commands default to `results/m4a` when `--output` is omitted. Bitwise comparisons are sensitive to CPU, numerical libraries and training environment. The paired runner uses the published reference by default. A new same-host reference requires the original `extension/results/rotations/` in the paired workspace and the full Git history. The paired script also accepts `--cache` for optional local prediction files. Keep those files private.

The tracked [frozen manifest](results/m4a/frozen.sha256) covers 198 inputs, results, earlier figures, data, verification tests and source files from the unified base `fb74571`. The historical M2 model measurements and M3 Nicheformer results remain in their original locations.
