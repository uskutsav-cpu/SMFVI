# M5 · Identifiability at a requested spatial resolution

[Results](results/m5/REPORT.md) · [Formal proofs](formal/IdentifiabilityResolution.lean) · [Numerical certificate](src/smfvi_ft/transferability.py) · [Input fingerprints](results/m5/input_manifest.json)

A target gene can have a plausible coarse map and still have an undetermined fine pattern. We ask two separate questions. Does the observation operator determine the requested field in a specified model class? How well do predictions agree with measurements withheld from a real assay?

## 1. What the certificate establishes

Write $O$ for all allowed observations, $t$ for the requested field, and $s$ for an unknown state. Identifiability means

$$
O(s)=O(s') \quad\Longrightarrow\quad t(s)=t(s').
$$

This holds exactly when a decoder on the range of $O$ exists. With a coarse and an overlap measurement, the two states must agree on **both**. Revealing more information cannot break identifiability of a fixed target. Computing a graph or embedding from those same observations cannot separate two states that already agree. For any nested observation family that eventually succeeds, there is a unique first resolving budget. Finer requests can only increase that threshold or leave it unchanged. Changing the gene panel, normalization and fitted model together need not be an information refinement.

For linear measurements $A$ and requested output $T$, the criterion becomes

$$
\ker A\subseteq\ker T
\quad\Longleftrightarrow\quad
T = T P A \quad \text{for any }P\text{ satisfying }A P A=A.
$$

The left side follows by applying the definition to a difference. On the right, $x$ and $P A x$ have the same observations. Conversely, $T P$ is a decoder. A missing direction $h$ gives indistinguishable states $h$ and $-h$. Every estimator incurs at least half the target separation in one of the two worlds. The argument applies to each requested band, regardless of how much global energy that band carries.

### Sharp dimension law

If $r$ target coordinates can be varied independently, fewer than $r$ scalar linear observations cannot identify all of them. The Lean proof eliminates one observation at a time, retaining independent target directions. It permits arbitrary linear mixtures. In the nested case the coarse operator observes the first $c$ independent modes and the shared panel contributes the next $m$. The request covers the first $r$. Then

$$
\mathrm{Resolved}(c,m,r) \quad\Longleftrightarrow\quad m\ge m_\star=(r-c)_+ .
$$

Equality suffices in this model. For a $q\times q$ block with one known aggregate, the other $q^2-1$ independent contrasts suffice. Any smaller linear budget fails. Even arbitrarily many duplicate sums leave the difference of two pixels undetermined. The threshold counts independent measurements. It cannot be inferred from a gene count or a diameter-to-pitch ratio alone.

### Sharp finite-noise threshold for a complete block

For the whole vector $x$ in a Euclidean ball of radius $R$, assume observations $y=A x+e$ with $\|e\|\le\epsilon$. Define $s=\min_{\|v\|=1}\|A v\|$, including zero for a nontrivial kernel. With zero drift, the best worst-case error over **all decoders** is

$$
b_\star=\inf_D\ \sup_{\|x\|\le R,\,\|e\|\le\epsilon}
\|D(Ax+e)-x\|=
\begin{cases}
R & s=0,\\
\min(R,\epsilon/s) & s>0.
\end{cases}
$$

Choose a unit direction $v$ attaining $s$. Both $+b_\star v$ and $-b_\star v$ can produce the zero observation. Their distance is $2b_\star$, so one error must be at least $b_\star$. The constant zero decoder attains the radius bound. For $s>0$, least squares attains $\epsilon/s$ since $s\|A^+y-x\|\le\|y-Ax\|$. Thus a tolerance $\tau<R$ is achievable exactly when $s>0$ and $\epsilon\le s\tau$. Independent but attenuated measurements can identify every noiseless field and still fail this test.

The Lean theorem `sharp_noisy_block_threshold` derives the equivalence from the weakest direction, the least-squares inequality and metric laws. It leaves the singular-value decomposition to the numerical implementation. `TransferOperator.full_field_minimax` evaluates this formula with the numerical rank. The result is specific to full-vector recovery. The general readout below has a one-sided bound.

### Stability before fitting

Suppose $y=A w+e$ and the desired field is $T w+d$. Choose an inverse $P_k$ retaining the first $k$ singular directions. For $D=T P_k$, the triangle inequality gives

$$
\|D y-(T w+d)\|\le
\underbrace{\|T-D A\|_2}_{\text{defect}} R+
\underbrace{\|D\|_2}_{\text{noise gain}}\epsilon+\eta,
\qquad
\|w\|\le R,\quad \|e\|\le\epsilon,\quad \|d\|\le\eta.
$$

The same argument works with Euclidean norms for one gene or Frobenius norms for multiple genes. The proof `linear_operator_error_budget` takes the uniform gain and residual inequalities as hypotheses. Lean checks the logical implication and the dimension obstruction. Floating-point SVDs, the specified field class and the clinical or biological validity of a shared readout remain empirical matters.

The [implementation](src/smfvi_ft/transferability.py) uses a thin SVD $U\Sigma V^\top$ of the source design. It computes the two gains from $T-(T V_k)V_k^\top$ and $(T V_k)\Sigma_k^{-1}$. There is no dense matrix mapping every target location to every source location. Numerical rank uses $\max(n,p)\epsilon_{\mathrm{machine}}$ times the leading singular value of the $n\times p$ design. The reported `identifiable` flag tests the relative untruncated null residual at 32 times that relative tolerance. An additional user cutoff affects `retained_rank` and the error budget, never the numerical identifiability test. A failed tolerance check is inconclusive about typical error.

```python
from smfvi_ft.transferability import transferability_certificate

check = transferability_certificate(
    [[0.5, 0.5]], [[1.0, -1.0]],  # an average cannot determine a difference
    noise=0.05, radius=1.0, drift=0.0, tolerance=0.25,
)
assert not check.identifiable

# Supply an independent contrast. Noise can still make it unusable.
for gain, passes in [(1.0, True), (0.01, False)]:
    result = transferability_certificate(
        [[0.5, 0.5], [gain, -gain]], [[1.0, -1.0]],
        noise=0.05, radius=1.0, drift=0.0, tolerance=0.25,
    )
    assert result.identifiable and result.certified == passes
```

`TransferOperator.blind_direction` returns a numerical witness if one exists. `resolution_frontier` processes ordered requests and reports the worst per-band bound over every prefix. A failed band stays in every finer prefix.

### Check a new panel without a training run

The count-level interface builds the same sparse graphs and A-only projection used below. The demo runs on the included simulator without an atlas, trained model, or external baseline environment.

```bash
python scripts/m5_certificate.py --demo
python scripts/m5_certificate.py --input visible.npz --radius 1 --noise 0.05 --drift 0 --tolerance 0.25 --out certificate.json
```

The input is a NumPy archive with one field per row of this table. Use raw counts and release just the overlap columns before calculating any statistics. The loader rejects other fields, including B labels or library sizes. Both count matrices must already follow the specified gene order. The caller is responsible for the physical calibration and column identities.

| Key | Contents |
|---|---|
| `overlap`, `hidden` | Disjoint one-dimensional Unicode arrays of distinct gene names |
| `a_x`, `b_x` | Source and target raw count arrays, one row per site and one column per overlap gene |
| `a_xy`, `b_xy` | Corresponding physical coordinates with two columns in µm |
| `a_pitch`, `b_pitch` | Positive scalars giving center spacing in µm |
| `a_y` | Optional source counts in hidden-gene order |
| `a_sections` | Optional numeric section ID per source row, for separately normalized graphs |

`certified` and `fine_certified` are **conditional operator tests**. With `a_y` supplied, inspect `source_check` before using either. A gene with `feasible=false` contradicts the assumed source noise or coefficient radius. A gene with `operator_and_source=true` also needs a defensible target drift assumption for the whole-field bound. The field `least_compatible_bound` substitutes the smallest feasible A noise for that gene at the supplied radius, drift and fixed inverse. If even this number exceeds tolerance, changing the noise budget alone cannot make both checks pass. It gives no lower bound on actual prediction error. The demo defaults illustrate the calculation and do not establish these assumptions for a biological assay.

## 2. Synthetic studies

### Linear block experiment

For each $q=1,\ldots,8$, the first row of a two-dimensional orthonormal cosine basis measures a scaled mean. Remaining rows follow radial frequency order. We test 0 through 64 additional scalar measurements, five field seeds, 32 fields per draw and additive noise of norm 0, 0.01, 0.05 or 0.15. Each field has unit norm. The requested output is the entire block.

* Independent measurements reveal the next contrasts. Surplus rows repeat the mean.
* Duplicated measurements reveal each contrast twice.
* Attenuated measurements multiply row $j$ by $0.02^{j/(q^2-1)}$ for $q>1$.
* The blind panel omits the final contrast. A one-pixel block is already resolved.

The 1,280 unit-norm fields are reused across widths, loading patterns and noise levels, giving 1,331,200 field evaluations. All 41,600 conditions run through the same numerical certificate. The program checks rank against the known boundary, validates the null witness and the antipodal pair at the sharp minimax radius, and tests the inverse bound for every field with an absolute floating-point slack of $10^{-10}$. These paired evaluations share draws and do not count as independent replicates.

### Spatial counts and the learned field

The second experiment uses the sparse real-data pipeline. Eight latent programs each combine three sinusoidal waves. Their wavelengths are 800, 600, 420, 260, 160, 100, 70 and 42 µm. A circular 55 µm source aperture on a 100 µm lattice and a square target aperture at 12, 16, 25 or 55 µm average the latent waves before a log link and Poisson sampling. The disk response is $2J_1(u)/u$ with $u=\pi\,55\|f\|$, and the square response is the product of the two normalized sinc factors. A and B use independently oriented fields. Target exposure is 2 or 20, with ten times that exposure in A.

There are 16 held-out genes. Overlap widths are 4, 8, 16, 32 and 64. The shared condition uses all eight programs. The blind condition sets the last four overlap loadings to zero, so reversing those target programs leaves every observed B rate unchanged. Both conditions use the same target counts. The simulator also records an **oracle** log-rate diagnostic using the known loadings and a two-world lower bound in log-rate RMS units. The fitted methods receive neither the loadings nor the hidden B counts. This is a separate 400-condition experiment.

## 3. Physical measurements and blinding

[The six-tumor dataset](https://pmc.ncbi.nlm.nih.gov/articles/PMC12888464/) provides multiple platforms and segmentation outputs per specimen. We use the local native CSR caches for [Visium, CytAssist and HD](https://doi.org/10.5281/zenodo.17999961), [Xenium](https://doi.org/10.5281/zenodo.17986017) and [Xenium MT and 5K](https://doi.org/10.5281/zenodo.18000256). The input audit verifies each prepared file against its cache receipt and checks the original archive digest recorded there against the upstream manifest. No re-download is required. The [upstream adapter](https://github.com/jefferyUstc/SMFVI/blob/679b82166a407a78896a7b9c312c61b15b5d32fd/smfvi/real_data.py) retains native gene-expression counts and aligns barcodes to locations.

* A uses [55 µm Visium-family capture spots with 100 µm center spacing](https://www.10xgenomics.com/support/software/space-ranger/latest/getting-started/space-ranger-glossary). We calibrate the full coordinate set by median nearest-neighbor spacing before any region selection.
* HD uses [16 µm square bins](https://www.10xgenomics.com/support/software/space-ranger/latest/tutorials/outputs/output-overview) with each slide's measured microns per pixel.
* [Xenium centroids](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/outputs/xoa-output-understanding-outputs) are already in microns. A fixed 12 µm square grid sums the cells whose centroids fall in each occupied bin. This is an analysis grid. It makes no assertion about a uniform cell pitch.

The [pair list](src/smfvi_ft/m5/cohorts.py) has 15 fine assay outputs, nine distinct coarse sources and six tissue specimens. A and B are paired by tissue without image registration or coordinate matching. Four nonoverlapping regions of 1,024 positions are selected around the marginal coordinate quartiles on each B assay. We retain contiguous neighborhoods so nearest-neighbor spacing is meaningful. The three fine targets from the earlier MultiPlat holdout also have a whole-section sensitivity analysis. The original coarse ovarian and lymphoma slides serve as sources where the pair list specifies them. The analysis measures same-specimen cross-assay panel expansion, without testing generalization to unseen patients across platforms.

### What crosses the boundary

1. Determine the assay vocabulary from gene names. Exclude ambiguous names, ERCC, mitochondrial and ribosomal prefixes. Rank candidates by A abundance only. In the crossover, partition the top 304 available source genes by seeded permutation into 48 fixed hidden genes and 256 ordered overlap genes. Each seed fixes both that partition and the model initialization. Smaller panels are prefixes of length 16, 32, 64 and 128.
2. Determine B positions using coordinates alone. The first B count operation after row indexing is a **positive slice to overlap columns**. Even aggregation of Xenium cells into bins occurs after this slice. No full B library, protein, chromatin, histology, target statistic or dropout mask enters the estimator. An independent test removes the hidden columns completely and reverses the surviving column order. It checks the exact visible inputs and graph-design fingerprints against the masked assay. All B overlap locations are visible together, which makes the task transductive.
3. Compute overlap-only log CP10K and within-section z-scores with a 0.1 standard deviation floor. The denominator is at least one. Zero-depth positions stay in the evaluation. Fit up to 32 PCA axes on A, divide by source component scales floored at 0.5, and project B using these same axes.
4. Apply the M4a [symmetric sparse coupled graph](src/smfvi_ft/sparse_diffusion.py) separately per section. The Gaussian uses 12 neighbors, a spatial scale of 1.6 times pitch and a feature scale from median squared edge distance. Heat times are 1.25 and 4, with Chebyshev order 16. The sparse recurrence takes $O(p N k d)$ work for degree $p$, neighborhood $k$ and width $d$. Tree search, feature-space SVDs and neural training are separate costs.
5. Compute the preflight on $A=[1,Z_A,H_A Z_A]/\sqrt{n_A}$ and $T=[1,Z_B,H_B Z_B]/\sqrt{n_B}$, where $H$ is the local heat filter. Also test the high-pass request on the coupled B graph. The 2.5% truncated SVD uses the illustrative unit-radius scenario $\epsilon=0.05$, $\eta=0$ and tolerance 0.25. The support diagnostic reports how often B's first eight scores have an A neighbor within the 95th percentile of A leave-one-out distances. This is a diagnostic, not proof of shared biological support.
6. Train only on A labels. Freeze all predictions before opening B target columns in the scorer. The [canary](tests/test_m5_transferability.py) overwrites even structural zeros using nonfinite values and extreme counts before slicing, then repeats the release, PCA, sparse graphs, certificate, training and inference. It checks hashes of graph buffers, parameters and predictions as well as exact zero maximum difference. The external adapter has a separate byte-for-byte masked-payload test and repeats all 15 official fits at seed 101 with poisoned inputs. The program check repeats all four ranks and all five widths at seed 101 on all 15 assays.

### How the overlap enters the spatial operator

Let $x_i$ be the site coordinates in µm and $z_i$ the scores from the overlap-only projection. On the directed spatial neighbor list $\mathcal N_k(i)$, form

$$
K_{ij}=\mathbf 1\{j\in\mathcal N_k(i)\}
\exp\left(-\frac{\|x_i-x_j\|^2}{2\sigma_B^2}
          -\frac{\|z_i-z_j\|^2}{2\delta^2}\right).
$$

Set $W=(K+K^\top)/2$, $D=\mathrm{diag}(W\mathbf1)$ and $P_{\sigma_B,\delta}(m_{\rm ov})=D^{-1}W$ on positive-degree rows. Isolated rows keep their own value. The feature denominator uses $\delta^2=\max(10^{-4},\mathrm{median}_{i,j\in\mathcal N_k(i)}\|z_i-z_j\|^2)$. The heat and Jackson polynomials operate on the symmetric matrix $D^{-1/2}WD^{-1/2}$ and transform back to signal coordinates. The bandwidth $\sigma_B$ equals 1.6 times the analysis pitch. Although the panel prefixes are nested, changing width can change all these scores and edge weights. A monotone threshold for the underlying observations need not give a monotone neural accuracy curve.

The per-slide certificate concerns **the specified linear readout and explicitly supplied error budgets**. Zero drift and bounded source residuals cannot be established from B overlap alone. The certificate makes no accuracy guarantee for the neural field, for the official comparator or for a new biological target outside the class.

### Can the source labels satisfy the assumptions?

Before trusting a numerical pass for a particular gene, check a necessary condition using A alone. For the source label vector $y$ in RMS units, compute

$$
\epsilon_{\min}(y,R)=\min_{\|w\|_2\le R}\|A w-y\|_2.
$$

Use the entire numerical column space, including directions the regularized predictor discards. The unrestricted residual is the norm of the projection onto the orthogonal complement. If the least-squares solution lies outside the ball, the constrained coefficients in right-singular coordinates are $s_j (U^\top y)_j/(s_j^2+\lambda)$. The multiplier is found by bisection to put the solution on the radius. A residual above $\epsilon$ rules out the scenario for this gene, even if the operator passes. Because the gain is nonnegative, substituting the minimum residual gives the smallest possible value of this certificate across all A-compatible noise budgets. A smaller residual cannot establish the assumed target drift. This validation uses no B labels and never changes a panel, a predictor or an evaluation set. The whole-section check reuses the identical source panels from the regional run.

### Independent program check on the real panels

A second, exploratory model varies the *assumed* latent dimension on the same 75 assay–seed pairs. Order the A genes as 256 overlap names followed by 48 hidden names. Compute the leading $r\in\{8,16,32,64\}$ loading vectors $W$ from standardized log1p A counts for all 304 genes. Fix these vectors across widths. For each prefix use $A_m=W_{1:m}/\sqrt{m}$ and $T=W_{257:304}/\sqrt{48}$. This operator is determined before reading B counts. Each position has its own unrestricted vector of latent program activities. Missing directions persist through a fixed spatial filter with a nonzero column, by the Lean theorem `spatial_band_iff`. A spatial prior that constrains those activities would define a different class.

Check every width from 1 through 256. Score the minimum-norm inverse at the five benchmark widths. It receives only the released B genes, standardized one gene at a time without a library denominator. Divide the transposed matrix by $\sqrt{m n_B}$ for the inverse, then multiply the predicted field by $\sqrt{48 n_B}$. This is a separate sensitivity analysis. We never select the best rank or tune the neural field with it.

The illustrative Frobenius radius is $\sqrt{304}$, the RMS upper scale of the complete standardized A matrix. It need not hold on B. The noise, drift and tolerance values remain 0.05, 0 and 0.25. The constrained minimum residual is computed now on **observed B overlap alone**, using one multiplier for the whole matrix. A positive result on both tests still leaves the drift assumption open. The exact kernel criterion is monotone on nested prefixes. RMS noise scaling and the tolerance test need not be. This model uses all 304 A genes at every width, while the primary readout uses just the selected overlap and A labels.

## 4. Controls and estimators

**Guarded coarsening.** Use the five frozen spatial folds of the E13 mouse embryo ([GSE263333](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263333), native 50 µm), human tonsil and human spleen (native 25 µm). A contains exact sums over available training rows in $2\times2$, $3\times3$ or $4\times4$ blocks. Drop any source block intersecting the query and retain a one-position spatial guard. No query count contributes to A. The E13 candidates are the archived training-only gene list for that fold. Each control uses 128 overlap and 48 hidden genes with Myh3, IGKC, IGHG1 or CD74 forced into the indicated hidden panel. Only RNA is used. Folds visit each query spot once per factor. The native truth validates fine-scale predictions on held-out blocks, without treating a coarse measurement of the query itself as an input.

**Donor control.** Pool at most 160 central positions per source section from the other 17 donor groups in [GSE293065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293065). All sections from the query donor are excluded. Rescale the hexagonal array axes by 50 and $50\sqrt{3}$ µm. The historical Protocol C draw of 154 names from 512 at seed 20261230 intersects the 501 genes present in every section, leaving 151 hidden and 350 visible. The mask applies to the entire target section. Score the stored evaluation indices for all 25 sections and aggregate by the 18 donor groups. This is a same-pitch expression control.

**Methods.** A labels are log1p raw counts standardized within each source section with a 0.1 scale floor. The canonical `SMFVI_GF` receives focal, local and broad overlap scores. The spatial expert uses broad context because coordinate origins differ. The C1 guardrail remains enabled, with no supervised B batch or cross-batch alignment penalty. The technical dimension is zero and predictions use the neutral decoder. The no-graph ablation uses the same focal values in all three streams. Both fit for 60 epochs with AdamW, learning rate and weight decay 0.003, MSE plus 0.01 times KL, and gradient norm capped at 3.

Other methods are the explicit truncated inverse, ridge on overlap PCs (penalty 0.05 times source size), ridge after shuffling source labels, ridge on overlap depth, and the zero prediction in standardized units. At width 256 the [M2 SpaMosaic adapter](src/smfvi_ft/m2/native.py) uses the original two-batch missing-view interface. Only A has the target view. Both batches have the same source-derived overlap PCs. Its pinned implementation, compatibility edits, 100-epoch WLGCN configuration and individual prediction hashes are in [the provenance audit](results/m5/baseline_provenance_audit.json).

## 5. Scores and inference

Per-gene spatial Pearson correlation uses log1p raw target counts. Truth is fixed across overlap widths. Standardized RMSE compares predicted source-standardized values with B z-scores calculated solely in the scorer. No prediction is fitted or rescaled on B labels. Genes constant on the evaluation rows carry a validity flag and are excluded from all method means on the same rows. A constant prediction receives zero correlation. RMSE is averaged over genes after taking each gene's root.

* **Partial r** removes a linear effect of log1p observed overlap depth from both truth and prediction.
* **Within-block r** removes local means in 55 µm squares for the crossover, source-pitch squares for coarsening, and 200 µm squares for the donor control.
* **Fine r** applies the order-24 Jackson-damped high-pass filter above normalized Laplacian frequency 0.5. **Coarse r** uses heat time 4. The scoring graph uses coordinates alone, identically for all methods. These graph frequencies are dimensionless. They differ from the 55 µm physical contrast.
* **Fine amplitude** measures the ratio of predicted to observed high-pass norms. Preserving amplitude does not imply localization.

Average seeds within each assay, then assays within each specimen, then the six specimen means equally. Treat repeated segmentations and seeds as repeated measurements. For donor controls, average sections before donors. For coarsening, average folds before tissues and keep each factor separate. Primary paired differences compare SMFVI-GF with panel ridge and SpaMosaic at width 256. We use equal specimen weights, percentile intervals from 20,000 paired cluster resamples, exact two-sided sign flips, and Holm adjustment across the two comparisons and four endpoints (raw, partial, within-block and fine r). With six specimens the analysis is exploratory. A sign-flip calculation assumes sign exchangeability.

## 6. Reproduction

Use the tested M2 CPU environment, M2 prepared measurements and archived repositories described in [M2_PROTOCOL.md](M2_PROTOCOL.md). The source tree for the native cache is the pinned upstream checkout in the input manifest. `ATLAS` names its `data/processed/full_smfvi_81` directory and `UPSTREAM` its repository root. The RNA data and historical fitted models are not duplicated in this release.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts" PYTHONHASHSEED=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export ELAN_TOOLCHAIN=leanprover/lean4:v4.15.0
lean -DwarningAsError=true formal/GaugeIdentifiability.lean
lean -DwarningAsError=true formal/IdentifiabilityResolution.lean
python scripts/m5_inputs.py --atlas "$ATLAS" --upstream "$UPSTREAM"
python scripts/m5_phase_diagram.py
python scripts/m5_physical_sweep.py
python scripts/m5_benchmark.py --atlas "$ATLAS" --study coarsen cross donor whole
python scripts/m5_spamosaic.py --atlas "$ATLAS"
python scripts/m5_spamosaic.py --atlas "$ATLAS" --poison-replay --seeds 101
python scripts/m5_benchmark.py --atlas "$ATLAS" --study official
python scripts/m5_programs.py --atlas "$ATLAS"
python scripts/m5_source_audit.py --atlas "$ATLAS"
python scripts/m5_report.py
python scripts/m5_figure8.py
python scripts/phase5_build_html_explorer.py
python scripts/m5_manifest.py
M2_REQUIRE_CACHE=1 python -m pytest -q -W error
```

The [published checksums](results/m5/SHA256SUMS) cover the formal file, this protocol, M5 result files and the three figure formats. Check them using `shasum -a 256 -c results/m5/SHA256SUMS` at the repository root. Exact bytes depend on the pinned numerical and plotting environment. After intentionally regenerating and reviewing a new release, use `python scripts/m5_manifest.py --write` to refresh its checksums.

The default local checkpoint directory is `archives/m5/`. Use a fresh cache for changed model code. For changes to the visible input or the sparse engine, `--verify` on the physical and benchmark scripts rebuilds preprocessing and checks every cached design. The `--refresh` flag reruns stale designs. The official worker checks upstream and installed file hashes, verifies Annoy neighbor retrieval, and receives only serialized permitted inputs. Local model scripts fix the numerical thread counts before importing the numerical stack. The experiment requires no GPU.
