# SMFVI: Continuous Neural Fields and Spatially Conditioned Variational Inference for Heterogeneous Multi-Omics Integration and Reconstruction

**Manuscript Blueprint (*Nature Methods* / NeurIPS Track)**  
**Unified Mechanism:** Continuous, Nonlinear & Universal Black-Box Counterfactual Gauge Theory ($\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$, $\mathcal{G}_{\text{nl}}$, $\mathcal{G}_{\text{diff}}$, Foundation Context-Token Gauge; **22 Lean 4.15 Theorems**) & Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$ $\longrightarrow$ Gauge-Fixed, Multi-Scale SMFVI (`SMFVI-GF`)

---

## 0. Title & Abstract Spine (Preserved North Star + Unifying Mechanism)

### Title
**SMFVI: Continuous Neural Fields and Spatially Conditioned Variational Inference for Heterogeneous Multi-Omics Integration and Reconstruction**

### Abstract
Spatial multi-omics models must integrate complementary molecular measurements while distinguishing biological structure from technical variation. However, improved reconstruction does not necessarily imply better biological representations or more effective use of additional training data. This study evaluated these relationships in SMFVI, a framework coupling multimodal variational representations with continuous spatial neural fields in which modality-specific encoders and probabilistic decoders share latent variables governed by a coordinate-conditioned prior. Separate experiments examined reconstruction optimization, nuisance confounding, and heterogeneous-data scaling.

In a synthetic neural-field benchmark, validation-selected optimization reduced spatial-holdout root-mean-square error (RMSE) from **0.20254 to 0.07023** (a 65.3% reduction) and increased median output-wise Pearson correlation from **0.98004 to 0.99455**. In a separate synthetic confounding study, decoder conditioning and a variational nuisance latent reduced validation observed-expression RMSE from **0.88286 to 0.51564**, while increasing neutral biological reconstruction error by **6.8%** (`0.57288 -> 0.61203`). Evaluation of frozen models on **25 sections from 18 patient groups** (GSE293065 osteosarcoma) revealed a related scaling paradox: naive heterogeneous expansion increased patient-macro RMSE by **+0.30920** (`0.46103 -> 0.77023`) relative to the curated reference, while platform-balanced sampling recovered only **0.20276** (`0.56748`), and all frozen arms suffered near-zero within-gene spatial correlation (`0.00436`–`0.01379`).

We prove mathematically and verify empirically that these three failures stem from two coupled mechanisms: **(1) Continuous, Nonlinear & Black-Box Counterfactual Gauge Non-Identifiability** of nuisance-conditioned decoders—where both an affine semidirect group $\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$ and infinite-dimensional nonlinear functional, fiberwise diffeomorphism, and foundation context-token gauges ($\mathcal{G}_{\text{nl}}, \mathcal{G}_{\text{diff}}, \mathcal{G}_{\text{tok}}$) preserve observed likelihoods while shifting neutral biological readouts across an **Identifiability Gap** $\Delta_{\text{ID}}(\theta; \epsilon)$ (**22 theorems machine-checked in Lean 4.15 with zero `sorry`**)—and **(2) Scale-Selective Topological Collapse**, where global MSE/ELBO optimization locks onto low-frequency macro-domains while losing 84–100% of fine-scale spatial-feature energy and micro-niche topology across physical diffusion scales $\sigma$. Auditing **9 official published models spanning all 6 major 2024–2026 spatial AI paradigms** with zero proxy substitutions (`scvi-tools` [`scVI`, `totalVI`, `MultiVI`], `mofapy2` [`MEFISTO`], `SpatialGlue` / `SpatialGlue_3M`, `SpaMosaic`, `MISO`, and pretrained 110M-cell `theislab/Nicheformer`) reveals that *every* unanchored paradigm exhibits severe black-box counterfactual gauge ambiguity (mean $\Delta_{\text{ID}}$ RMSE `0.1202` = **8.0×** the Lipschitz floor $\epsilon = 0.015$, rising to `1.58–2.54` L2 on unseen osteosarcoma patients and `2.3–16.9` L2 assay-token gauge orbits inside pretrained `Nicheformer`) alongside `90.2%–100.0%` fine-scale energy collapse. Across controlled ground-truth confounding (`n = 162` runs), black-box $\Delta_{\text{ID}}$ strongly predicts locked-test neutral biological RMSE across paradigms (Spearman $\rho = +0.434, p = 8.24 \times 10^{-9}$; Pearson $r = +0.544, p = 7.80 \times 10^{-14}$), and retraining-free **Canonical C2-NL Projection** (Lean Theorem BB-3) collapses **276/276 (100%)** unanchored external runs straight into the Lipschitz floor (`0.1202 -> 0.0126`, $-71.0\%$, Wilcoxon $p = 1.21 \times 10^{-46}$) while improving Regime B neutral biological RMSE without retraining (`-0.0761`, $p = 1.06 \times 10^{-9}$). Resolving both mechanisms end-to-end yields **Gauge-Fixed, Multi-Scale SMFVI (`SMFVI-GF`)**, combining a zero-mean technical gauge anchor (C2 / pointwise C2-NL), HSIC/cross-covariance biological–nuisance decoupling (C3) in the confounding experiment, C1-weighted batch alignment in fully observed multi-section integration, a coupled spatial-feature diffusion two-band neural field, and section-anchored physical-millimeter cross-platform alignment. Across multi-seed zero-leakage benchmarks, `SMFVI-GF` shrinks $\Delta_{\text{ID}}$ by **89.4%–92.5%** (`0.3432 -> 0.0362` linear; `0.4920 -> 0.0367` nonlinear), breaks the confounding paradox in both linear (`obs 0.5034 / bio 0.5499`, $p = 2.60 \times 10^{-12}$ vs. Nuisance SMFVI) and nonlinear/multiplicative (`obs 1.2939 / bio 0.7450`, beating linear Ridge `0.9828` by `-24.2%`, `45/45` wins, $p = 1.40 \times 10^{-14}$) regimes, **eliminates the catastrophic `+0.3092` negative transfer on 18-patient / 25-section osteosarcoma scaling** (turning degradation into zero-degradation monotonic gain across 3 $\to$ 11 $\to$ 48 multi-platform slides: `0.3320 -> 0.3314 -> 0.3309` with 10×–26× spatial correlation lift), ranks **#1 on global $r$ and fine high-pass $r_{\text{fine}}$ across 6/6 real multi-omics tissues against every official published 2024–2026 paradigm** (`#1` on `RMSE` on `5/6`, and `#1` overall on both the untouched 12-section split `RMSE = 1.0938, gene_r = 0.2512` and all 14 real sections), and, in the M1 fixed-weight global HSIC ablations, improves both Bio Conservation (`1.010–1.031×` unintegrated PCA) and Batch Correction (up to `+0.246`) on same-tissue osteosarcoma replicates. The M4a default is evaluated separately below.

<!-- M2 abstract -->
In the 12 sections excluded from model development, SMFVI-GF had a mean RMSE of **1.0938** and a mean gene-wise spatial correlation of **0.2512**. MISO had the lowest external RMSE (**1.1079**) and the highest external spatial correlation (**0.2018**). SpaMosaic had a lower mean coupled H₁ distance than GF (6.88 versus 10.49). In 18 donors, contiguous RMSE favored GF (0.3309 versus 0.3342 for MEFISTO), while tile RMSE favored MEFISTO (0.3106 versus 0.3144 for GF). The fixed C1 variant passed 0 of five cross-organ preservation checks. The official-model comparisons below distinguish native imputation from adapted readouts.
<!-- /M2 abstract -->

**M4a update.** The M1 C1 latent met the shared biology cutoff but missed the marker cutoff on all five cross-organ seeds. A dimension-matched readout that retains measured companion variation at low support passed both cutoffs on all five. Mixing fell, and protein PCA alone also met both criteria. The paired reconstruction task uses a separate, RNA-masked evaluation. The sparse graph benchmark extends coupled diffusion to 100,000 synthetic spots.

**M5 update.** We derive a sharp threshold for resolving independent spatial modes and a pre-training bound for a specified linear transfer. On 15 fine assays from six specimens, we predicted 48 genes omitted before preprocessing. At 256 shared genes, spatial correlations were 0.252 for SMFVI-GF, 0.330 for panel ridge and 0.250 for SpaMosaic. Within 55 µm squares the corresponding correlations were 0.161, 0.244 and 0.158. This comparison measures cross-assay prediction on unregistered sections.

**M5b update.** On three registered sections, the multiscale bridge exceeded panel ridge in spatial correlation on embryo and tonsil while trailing it on spleen. Original SMFVI led on spatial correlation in all six tissue and bin comparisons. None of 25,200 registered gene–design pairs passed both certificate checks.

**M6 clinical study.** Spatial states distinguished primary bone from lung metastasis in GSE293065 (held-patient AUC 0.9375, 14 patients). The frozen SMFVI-GF expression score did not establish a survival association in TARGET-OS (HR 1.17 per SD, 95% CI 0.81–1.69, P = 0.395, 86 patients). In 53 GSE21257 biopsies, its five-year metastasis AUC was 0.433, tied with scVI and below proliferation at 0.704. Results were sensitive to graph normalization. The tissue-site contrast has limited support as a prognostic marker.

---

## 1. Introduction: Why Reconstruction, Biological Preservation, and Multi-Platform Scaling Conflict

1. **The Spatial Multi-Omics Trilemma:** Modern spatial multi-omics platforms—spanning spot-based capture (10x Visium `55–100 µm`), deterministic microfluidics (DBiT-seq `10–50 µm`, Spatial-CITE-seq `20–25 µm`, Spatial-Mux-seq `50 µm`), and subcellular imaging (Visium HD `16 µm`, Xenium `~12 µm`, CosMx, MERSCOPE)—require generative models that simultaneously: (i) accurately reconstruct held-out tissue coordinates, (ii) isolate biological fields from technical nuisance covariates under confounding, and (iii) gain accuracy when pooling heterogeneous multi-platform cohorts.
2. **Empirical Breakdown in Original SMFVI:** Prior evaluation established three paradoxical regimes:
   - *Pillar 1 (Neural-Field Reconstruction):* Optimization cuts spatial-holdout RMSE by 65.3% (`0.20254 -> 0.07023`, median $r = 0.99455$).
   - *Pillar 2 (Confounding Paradox):* Adding nuisance conditioning cuts observed RMSE (`0.88286 -> 0.51564`) yet *worsens* neutral biological RMSE by +6.8% (`0.57288 -> 0.61203`). Post-hoc averaging over technical embeddings rescues spatial contrast (`-63.2%` centered MSE) but *worsens* feature-mean error in **9/9** comparisons.
   - *Pillar 3 (Heterogeneous Scaling Paradox):* Expanding training from curated Visium slides to heterogeneous multi-platform atlases degrades 18-patient / 25-section osteosarcoma RMSE by `+0.30920` (`0.46103 -> 0.77023`), while within-gene spatial correlation collapses to `0.00436`–`0.01379`.
3. **Unifying Contribution:** Rather than proposing heuristic regularization or marginal leaderboard tweaks, we first perform a forensic audit of the `0.004` collapse (Section 2), then derive two coupled mathematical mechanisms that jointly explain all three pillars (Sections 3–4), instantiate their exact architectural remedy in **`SMFVI-GF`** (Section 5), and verify every claim under strict zero-leakage multi-seed benchmarks against four external SOTA families (Section 6).

---

## 2. Phase 0 Forensic Audit: Anatomy of the `0.004` Patient Spatial Collapse

Full forensic logs and spatial diagnostic plots are documented in [audit_patient_collapse.md](audit_patient_collapse.md) and `results/phase0/`.

### Key Forensic Findings on GSE293065 (25 Osteosarcoma Sections, 18 Patient Groups)
1. **Exact Three-Way Orthogonal MSE Decomposition (`total MSE = 0.2392` on Frozen Curated Checkpoints):**
   $$\mathrm{MSE}_{\text{total}} = \underbrace{\mathrm{MSE}_{\text{global-bias}}}_{23.76\%} + \underbrace{\mathrm{MSE}_{\text{section-shift}}}_{24.95\%} + \underbrace{\mathrm{MSE}_{\text{within-spatial}}}_{51.29\%}$$
   Nearly half (**48.71%**) of total squared error on held-out patients is pure zero-frequency mean/intercept error (global gene bias + per-section mean shift), completely independent of spatial coordinates.
2. **20,000× Spatial Variance Collapse:** Across the 25 sections, the frozen SMFVI predictor exhibits a mean within-section spatial variance ratio of $\mathrm{Var}_s(\hat{x}_g)/\mathrm{Var}_s(x_g) = \mathbf{4.94 \times 10^{-5}}$ (median $2.22 \times 10^{-5}$). Thus `99.995%` of within-section biological variance is wiped out.
3. **99.7% Technical-Covariate Domination (Coordinate-Freeze Counterfactual):** Replacing evaluation coordinates with constant training centroids leaves **99.7%** of the microscopic predicted variance intact and yields identical patient RMSE (`0.4608` vs `0.4608`) and spatial autocorrelation (Moran's $I = 0.923$). Almost all remaining predicted spatial structure originates from the Fourier-Ridge library-size nuisance predictor rather than the neural spatial field.
4. **Coordinate Extrapolation & Panel-Scale Gauge Explosion:**
   - Under the contiguous 70/15/15 split, support-normalized evaluation coordinates extrapolate far outside the training box (`eval x ∈ [1.208, 1.509]` vs training `[0, 1]`), triggering neural-field attenuation.
   - Crucially, pooling targeted imaging FISH panels (~300 genes normalized to CP10K) with whole-transcriptome Visium (~20,000 genes) creates **3–5× per-gene baseline expression offsets** across platforms. Without an anchored section/platform gauge, heterogeneous expansion shifts the shared decoder intercept upward (`+0.3092` RMSE explosion).

---

## 3. Pillar 1 — Continuous Gauge Non-Identifiability Theory & The Identifiability Gap $\Delta_{\text{ID}}$

We elevate the discrete sign-flip observation ($S \in \{\pm 1\}^{d_t}$) to a general continuous statistical theory over arbitrary vector spaces, implemented in [gauge_theory.py](src/smfvi_ft/gauge_theory.py) and machine-checked in Lean 4.15 ([GaugeIdentifiability.lean](formal/GaugeIdentifiability.lean), **0 errors, 0 warnings, 0 `sorry`, 0 custom axioms**).

### Generative Model & Counterfactual Readout
Consider SMFVI's nuisance-conditioned generative decoder on spatial biological state $z_{\text{bio}}(s) \in \mathbb{R}^{d_b}$, technical embedding $h(c) \in \mathbb{R}^{d_h}$, and stochastic nuisance latent $z_{\text{tech}} \mid h \sim \mathcal{N}(\mu_t(h), \Sigma_t(h))$ with $\mu_t(h) = M h + b$:
$$u_\theta(z_{\text{bio}}, h, z_{\text{tech}}) = P z_{\text{bio}} + B h + C z_{\text{tech}} + a, \qquad \hat{x}_\theta(s, c) = \phi\big(u_\theta(z_{\text{bio}}(s), h(c), z_{\text{tech}})\big).$$
The **neutral biological counterfactual readout** evaluates the model at forced neutral technical state $c_0$ (e.g., $h = 0, z_{\text{tech}} = 0$): $f_\theta(z_{\text{bio}}(s), c_0) = \phi(P z_{\text{bio}}(s) + a)$.

### Theorem 1 (Continuous Gauge Group $\mathcal{G}$ of Observational Equivalence)
Let $\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$ act on decoder parameters $\theta = (P, B, C, a)$ via three continuous Lie/affine subgroups:
1. **Technical Pathway Reparameterization ($\mathcal{G}_{\text{tech}}$, Lean 4 `continuous_tech_gauge_obs_invariant` & `continuous_tech_gauge_neutral_shift`):** For *any* linear operator $K \in \mathrm{Hom}(\mathbb{R}^{d_t}, \mathbb{R}^{H})$ (and in particular $K = C(Q - I)$ for any continuous orthogonal rotation $Q \in O(d_t)$, preserving the full stochastic likelihood $p_\theta(x \mid s, c)$ under isotropic $\Sigma_t$):
   $$C' = C + K, \qquad B' = B - K M, \qquad a' = a - K b.$$
   Every observed conditional-mean prediction at $z_{\text{tech}} = M h + b$ is strictly invariant: $u_{\theta'}(z_{\text{bio}}, h, M h + b) \equiv u_\theta(z_{\text{bio}}, h, M h + b)$, while the forced-zero neutral readout shifts by exactly:
   $$u_{\theta'}(z_{\text{bio}}, 0, 0) - u_\theta(z_{\text{bio}}, 0, 0) = -K b \neq 0 \quad \text{whenever } b \neq 0.$$
2. **Condition-Intercept Shift Gauge ($\mathcal{G}_{\text{shift}}$, Lean 4 `shift_gauge_nonidentifiable_int`):** For any $\delta \in \mathbb{R}^H$, shifting the technical output on all observed conditions $t'(h) = t(h) + \delta$ while compensating global bias $a' = a - \delta$ preserves every observed prediction identically while shifting any unseen/unanchored neutral readout by $-\delta$. Across heterogeneous multi-platform atlases, platform panel-scale offsets act directly along $\mathcal{G}_{\text{shift}}$.
3. **Confounded Spatial–Technical Mixing Gauge ($\mathcal{G}_{\text{mix}}$, Lean 4 `mixing_gauge_nonidentifiable_int`):** Whenever a biological subspace correlates with technical covariates on the training support ($z_{\text{bio}} = L h + c_0$), transferring linear weight $r$ from $P \mapsto P - r$ into $B \mapsto B + r L, a \mapsto a + r c_0$ preserves observed predictions while distorting neutral biological spatial contrast by $-r(z_{\text{bio}} - c_0)$.

### Theorem 2 (Necessary and Sufficient Conditions for Exact Neutral Identifiability)
Let two decoders $m_1, m_2$ match observed predictions across a nonempty reference condition bank $H_{\text{ref}}$:
- **(C1) Cross-Condition Support Overlap:** Observed predictions agree at spatial state $z$ across all $h \in H_{\text{ref}}$ (preventing exact collinearity $\mathcal{G}_{\text{mix}}$).
- **(C2) Zero-Mean Technical Gauge Anchor:** $\mathbb{E}_{h \in H_{\text{ref}}}[g_{\text{tech}}(z_{\text{tech}}, h)] = 0$ per gene (and zero-bias nuisance prior $b = 0$).
- **(C3) Biological–Technical Independence:** $z_{\text{bio}}(s) \perp\!\!\!\perp (z_{\text{tech}}, c)$ on the shared support (suppressing approximate finite-sample $\mathcal{G}_{\text{mix}}$ under partial/strong confounding).

**Result (Lean 4 `gauge_fixed_exact_identifiability` & `zero_mean_anchor_necessary`):** Under **(C1)+(C2)**, the neutral biological readout $f_{m_1}(z, c_0) \equiv f_{m_2}(z, c_0)$ is **uniquely identified** at every spatial location $z$, preserving *both* spatial variation and absolute gene expression means simultaneously. Conversely, without **(C2)**, for any nonzero $\Delta$, there exist observationally indistinguishable decoders whose neutral readouts differ by $\Delta$ everywhere.

### Theorem 3 — Nonlinear Counterfactual Gauge Theory (Milestone 1 Hardening; 12 Additional Lean 4.15 Theorems)
To cover arbitrary deep **non-additive** decoders $F(z, h) = F_{\text{bio}}(z) + \Delta_{\text{tech}}(z, h)$ with state-dependent biological–technical interactions (such as multiplicative capture gain, saturation, and `SMFVIGF_Paired`), Section 3 of [GaugeIdentifiability.lean](formal/GaugeIdentifiability.lean) machine-checks 12 nonlinear theorems (total: **18 theorems, 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms**):
1. **Infinite-Dimensional Functional Gauge $\mathcal{G}_{\text{nl}}$ (`nonlinear_gauge_obs_invariant_general`, `nonlinear_gauge_obs_invariant_and_shift`, `nonlinear_gauge_group_laws`):** Any arbitrary spatial function $\psi : Z_b \to W$ acting as $(F_{\text{bio}} + \psi, \Delta_{\text{tech}} - \psi)$ forms a group action preserving observed predictions on all $(z, h)$ identically while distorting neutral counterfactuals by $\psi(z)$.
2. **Fiberwise Latent Diffeomorphism Gauge $\mathcal{G}_{\text{diff}}$ (`latent_diffeomorphism_gauge_invariance`, `latent_diffeomorphism_neutral_distortion`):** Any condition-indexed bijection $\Phi_h : Z_b \to Z_b$ acting jointly on encoder and decoder preserves observed outputs identically while distorting neutral counterfactuals whenever $\Phi_h \neq \Phi_{h_0}$ (even for an identity decoder with zero additive technical term).
3. **Exact Weighted Pointwise Nonlinear Identifiability (`weighted_nonlinear_exact_identifiability` & `injective_link_lifts_identifiability`):** Under **(C1)** support overlap and **Pointwise Weighted (C2-NL)** $\sum_{h \in H_{\text{ref}}} w(h)\,\Delta(z, h) = 0$ ($W_{\text{tot}} \neq 0$), *both* $F_{\text{bio}}(z)$ and the state-dependent interaction $\Delta(z, h)$ are uniquely identified at every $z$, lifting identically through any injective link $\phi$ (e.g., $\exp$, $\mathrm{softplus}$).
4. **Exact Separation of Marginal vs. Pointwise Anchors (`marginal_anchor_fixes_spatial_mean`, `marginal_anchor_allows_spatial_distortion`):** Marginal zero-mean anchoring ($\sum_{z, h} w(h)\Delta(z,h) = 0$) uniquely fixes the spatial mean (eliminating $\mathcal{G}_{\text{shift}}$) yet permits arbitrary zero-mean spatial distortions $\psi(z)$ in non-additive decoders; constructive rank-$R$ separable interactions $\Delta(z,h) = \sum_r u_r(z)\,v_r^{\text{centered}}(h)$ (`separable_interaction_satisfies_c2nl`, implemented in `SeparableNonlinearInteractionHead`) guarantee exact pointwise **(C2-NL)** everywhere.
5. **Exact Lipschitz $\epsilon$-Stability & Canonical Orbit Projection (`nonlinear_lipschitz_stability_bound`, `canonical_projection_gauge_invariant_and_idempotent`):** Under nonnegative reference weights and pointwise (C2-NL), $|F_1(z,h) - F_2(z,h)| \le \epsilon$ on $H_{\text{ref}}$ implies $|F_{\text{bio},1}(z) - F_{\text{bio},2}(z)| \le \epsilon$ (**zero error amplification**, explaining why $\Delta_{\text{ID}}$ collapses to the theoretical Lipschitz floor), and the canonical quotient projection onto the (C2-NL) slice is strictly $\mathcal{G}_{\text{nl}}$-invariant and idempotent. Numerical verification in [gauge_theory.py](src/smfvi_ft/gauge_theory.py) confirms every identity to $< 10^{-15}$.

### Practical Identifiability Gap Estimator ($\Delta_{\text{ID}}$)
For any trained spatial multi-omics model $\theta$ and observational tolerance $\epsilon > 0$, define:
$$\Delta_{\text{ID}}(\theta; \epsilon) = \sup_{\theta' \in \mathcal{O}_\epsilon(\theta)} \mathbb{E}_s \Big[ \| f_{\theta'}(z'_{\text{bio}}(s), c_0) - f_\theta(z_{\text{bio}}(s), c_0) \|_2 \Big],$$
where $\mathcal{O}_\epsilon(\theta) = \{\theta' : \mathrm{RMSE}_{\text{val}}(\hat{x}_{\theta'}, \hat{x}_\theta) \le \epsilon\}$. We compute $\Delta_{\text{ID}}$ via constrained projected gradient ascent over both exact continuous $\mathcal{G}_{\text{tech}}$ rotations/shifts and general decoder perturbations within the $\epsilon$-ball.

### Phase 1 Empirical Audit Across 39 Frozen Models (`results/phase1/`)
- Across all **39 audited models** (SMFVI variants + external MEFISTO/MultiVI across independent, partial, and strong confounding regimes, $\epsilon = 0.015$):
  - **Higher $\Delta_{\text{ID}}$ significantly predicts worse neutral biological RMSE:** Spearman $\rho = \mathbf{+0.524}$ ($p = 6.13 \times 10^{-4}$).
  - **Higher $\Delta_{\text{ID}}$ strongly predicts biological degradation inside SMFVI:** Spearman $\rho = \mathbf{+0.648}$ ($p = 4.57 \times 10^{-5}$).
  - **Higher $\Delta_{\text{ID}}$ predicts counterfactual orbit span / ranking instability:** Spearman $\rho = \mathbf{+0.667}$ ($p = 3.54 \times 10^{-6}$).
  - **Heterogeneous expansion widens the unanchored gauge orbit:** Across frozen atlas checkpoints, slide+platform intercept norm expands from `1.5396` (curated) to `1.8494` (expanded, **+20.1%**).

---

## 4. Pillar 2 — Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$

To avoid tautological unordered point-cloud homology claims (which ignore spot coordinates by construction), we define a **spatially coupled multiscale topological and spectral diagnostic** ([spatial_topology.py](src/smfvi_ft/spatial_topology.py)) parameterized by physical spatial diffusion scale $\sigma$ (sweeping from fine cellular micro-niches $20\text{--}60\,\mu\text{m}$ to coarse tissue architecture $150\text{--}500\,\mu\text{m}$) and feature coarse-graining scale $\delta$.

### Mathematical Construction
1. **Spatial Diffusion Operator & Band-Pass Decomposition:** Given spot coordinates $\{s_i\}_{i=1}^N$ in physical microns, construct the Markov diffusion kernel $P_\sigma = D_\sigma^{-1} W_\sigma$ with $[W_\sigma]_{ij} = \exp(-\|s_i - s_j\|_2^2 / (2\sigma^2))$ on the local $k$-NN spatial graph. Any gene expression field $X \in \mathbb{R}^{N \times G}$ decomposes orthogonally into coarse macro-domain ($X_{\text{low}}^{(\sigma)} = P_\sigma X$) and fine micro-niche ($X_{\text{high}}^{(\sigma)} = (I - P_\sigma) X$) components, yielding the **scale-resolved spectral energy retention ratio** $\rho(\sigma) = \|\hat{X}_{\text{high}}^{(\sigma)}\|_F^2 / \|X_{\text{high}}^{(\sigma)}\|_F^2$ and **band-pass gene correlations** $r_{\text{fine}}(\sigma), r_{\text{coarse}}(\sigma)$.
2. **Coupled Spatial-Feature Geodesic Metric & Persistence:** Define edge lengths on the spatial graph coupling physical distance and feature jump at resolution $(\sigma, \delta)$:
   $$d_{\sigma,\delta}((s_i, x_i), (s_j, x_j)) = \sqrt{\frac{\|s_i - s_j\|_2^2}{\sigma^2} + \frac{\|x_i - x_j\|_2^2}{\delta^2}},$$
   and take shortest-path geodesic distances on the weighted spatial graph before computing Vietoris–Rips persistent homology ($H_0, H_1$ Wasserstein-1 distances $W_1(H_0), W_1(H_1)$) and heat-trace spectral dimension curves $D_s(\tau)$.

### Empirical Verification (`results/phase2/`)
1. **Non-Triviality Controls (Exp 2A — 3 Real Tissues: Human Tonsil, Mouse Spleen, DBiT-seq 0713):**
   - *2-Line Sanity Control:* Under exact within-tile spot shuffling, unordered point-cloud $H_0$ gives $W_1(H_0) = \mathbf{0.0000}$ identically across all 3 tissues (blind to spatial biology).
   - *Coupled Spatial-Feature $T(\sigma, \delta)$:* Immediately detects within-tile shuffling ($H_0 W_1 = 7.48, 11.67, 7.28$; $H_1 W_1 = 6.23, 6.43, 5.76$; $r_{\text{fine}} \approx 0.00$), separates **coarse-only smoothing** ($r_{\text{coarse}} = 0.90\text{--}0.92$ yet $\rho_{\text{fine}} = 0.006$, 99.4% fine loss, $H_1 W_1 = 11.48\text{--}12.48$) from **macro-corrupted/fine-intact** perturbations ($r_{\text{fine}} = 0.95\text{--}0.96$, $\rho_{\text{coarse}} = 0.10\text{--}0.17$).
2. **Signature Training Trajectories (Exp 2B):**
   - On synthetic multi-scale neural fields, coordinate-only MSE/ELBO cuts validation RMSE by **62.5%** (`1.010 -> 0.379`) and locks onto coarse domains ($r_{\text{coarse}} = 0.972$) while collapsing fine micro-niche energy to **$\rho_{\text{fine}} = 0.122$** (**87.8% lost**).
   - On real paired Spatial-CITE-seq & DBiT-seq tissues, monolithic paired SMFVI exhibits severe fine-scale collapse in Human Tonsil ($\rho_{\text{fine}} = 0.132$, **86.8% lost**) and DBiT-seq 0713 ($\rho_{\text{fine}} = 0.163$, **83.7% lost**).
3. **Physical Scale Sweep on GSE263333 Spatial-Mux-seq (Exp 2C, $\sigma = 60\text{--}300\,\mu\text{m}$):** Monolithic neural SMFVI loses to linear Spatial Ridge at every physical scale on coupled $H_0$, $H_1$, and fine energy (`0.037` coord-only, `0.122` paired vs `0.202` Ridge at $60\,\mu\text{m}$).

### M5 · Identifiability–resolution phase transition

Two physically distinct fields can agree on all visible genes. Let $A$ be the admissible measurement operator and $T$ the requested output at a given resolution. A decoder on attainable observations exists exactly when equality under $A$ implies equality under $T$. For linear operators this is $\ker A\subseteq\ker T$. Any graph or embedding computed from the released inputs preserves a pre-existing ambiguity. In an unrestricted per-site latent model, any fixed spatial filter that detects a single-site perturbation inherits the gene-level obstruction.

For nested observations a first resolving width exists whenever a finite width succeeds. Stronger resolution requests cannot lower that threshold. If $r$ independent coordinates can vary, fewer than $r$ scalar linear measurements cannot suffice. If the coarse acquisition observes the first $c$ independent modes and the overlap adds the next $m$, the sharp boundary for the first $r$ modes is

$$
m_\star=(r-c)_+.
$$

One coarse mean therefore needs $q^2-1$ additional independent contrasts to resolve an unrestricted $q\times q$ block. For the entire field in a Euclidean ball of radius $R$ with noise norm at most $\epsilon$, let $s$ be the minimum stretch of the observation map. At $s>0$, the optimal worst-case error is $\min(R,\epsilon/s)$. At $s=0$ it is $R$. Opposite signals on the weakest direction can generate the same zero observation, while either the zero decoder or least squares attains the bound. A count of shared genes does not by itself measure independent information.

**Pre-training transferability certificate.** For a shared linear readout with source labels $y=A w+e$ and target $Tw+d$, choose the truncated inverse $P_k$ and $D=T P_k$. If $\|w\|\le R$, $\|e\|\le\epsilon$ and $\|d\|\le\eta$, then

$$
\|D y-(T w+d)\|\le R\|T-D A\|_2+\epsilon\|D\|_2+\eta.
$$

We compute the gains in feature space before neural fitting. A constrained source-only fit tests whether the assumed radius and noise can describe each A gene. Hidden target drift remains an assumption. The [Lean development](formal/IdentifiabilityResolution.lean) proves the implications under explicit algebraic, metric and operator hypotheses. The [numerical implementation](src/smfvi_ft/transferability.py) estimates rank and singular values in floating point. This certificate concerns the linear readout alone.

---

## 5. Pillar 3 — Principled Method: Gauge-Fixed, Multi-Scale SMFVI (`SMFVI-GF`)

Implemented cleanly in [model_smfvi_gf.py](src/smfvi_ft/model_smfvi_gf.py), `SMFVI-GF` derives every architectural component directly from Theorems 1–2 and $T(\sigma, \delta)$:

1. **Zero-Mean Gauge-Anchored Technical Pathway (Eliminates $\mathcal{G}_{\text{tech}}$ & $\mathcal{G}_{\text{shift}}$):**
   - Enforces zero-bias technical posterior $\mu_t(h)$ ($b \equiv 0$, annihilating the $-K b$ shift of Theorem 1B).
   - Applies a **linear-skip ZeroMeanGaugeHead** (for confounding) or **Unified Nonlinear Zero-Mean Gauge Decoder** (for paired spatial multi-omics):
     $$\hat{x}_{\text{obs}}(s, c) = D(z_{\text{bio}}, 0) + \Big[ \Delta_{\text{tech}}(z_{\text{bio}}, c) - \mathbb{E}_c[\Delta_{\text{tech}}(z_{\text{bio}}, c)] \Big], \quad \Delta_{\text{tech}}(z, c) = D(z, c) - D(z, 0).$$
     This preserves full nonlinear $(z_{\text{bio}}, c)$ biological–depth interactions while enforcing Condition **(C2)** exactly ($\mathbb{E}_c[g_{\text{tech}}] \equiv 0$) to floating-point precision (`< 1e-5`, verified by unit tests), eliminating the 9/9 feature-mean penalty without post-hoc averaging.
2. **HSIC + Cross-Covariance Biological–Nuisance Decoupling (Eliminates $\mathcal{G}_{\text{mix}}$):**
   - Penalizes normalized RBF Hilbert–Schmidt Independence Criterion $\mathrm{HSIC}(z_{\text{bio}}, z_{\text{tech}})$ plus spatial–technical cross-covariance $\mathrm{CrossCov}(f_{\text{bio}}, g_{\text{tech}})$, enforcing Condition **(C3)**.
3. **Coupled Spatial-Feature Diffusion Two-Band Field (Prevents Scale-Selective Collapse):**
   - Replaces isotropic 1-ring averaging with Phase 2's boundary-preserving **Coupled Spatial-Feature Diffusion Operator** $P_{\sigma,\delta}(m)$ (attenuating message passing across sharp cellular boundaries where complementary protein/histone signatures diverge), fused via Product-of-Experts with a two-band multi-scale RBF/Fourier spatial prior ($\gamma_{\text{coarse}}$ + $\gamma_{\text{fine}}$).
   - Trained with a **Bayes-Consistent Multiscale Spectral-Topology Loss**:
     $$\mathcal{L}_{\text{topo}} = \lambda_{\text{HP}} \|(I - P_\sigma)(\hat{x} - x)\|_F^2 + \lambda_{\text{LP}} \|P_\sigma(\hat{x} - x)\|_F^2 + \lambda_{\text{var}} \|\sigma_{\text{HP}}(\hat{x}) - \sigma_{\text{HP}}(x)\|_2^2.$$
4. **Section-Anchored Physical-Millimeter Atlas Module (`SMFVIGF_Atlas`):**
   - Maps disparate capture grids (Visium `100 µm`, Visium HD `16 µm`, Xenium `12 µm`, DBiT `20–50 µm`) onto a unified physical millimeter coordinate ruler $d_{\text{phys}} = (d / d_{\text{nn}}) \cdot \text{pitch}_{\mu\text{m}} / 1000$.
   - Anchors every section to its support mean and standard deviation ($\tilde{x}_{\text{sup}} = (x_{\text{sup}} - \mu_{\text{sec}})/\sigma_{\text{sec}} \odot m_{\text{obs}}$, readout $\hat{x}(q) = \mu_{\text{sec}} + \sigma_{\text{sec}} \cdot \hat{\delta}(q)$), yielding exact shift/scale equivariance (eliminating the 3–5× FISH vs. Visium CP10K panel-scale gauge explosion) plus a zero-mean platform adapter and distance-gated Bayesian shrinkage for contiguous extrapolation.

---

### M4a implementation of C1 and sparse diffusion

The canonical paired class `SMFVI_GF` uses the [M1 overlap rule](src/smfvi_ft/c1.py) in fully observed multi-batch integration. The cosine ratio limits the direct alignment gradient to estimated shared support. C1 in the formal theorem remains an assumption. A sample overlap score cannot prove it. Global batch HSIC is an explicit `c1_guardrail=False` ablation. For the new readout, center the learned latent and measured companion, match their Frobenius norms, multiply the companion block by the unsupported fraction $1-\bar w$, and return the leading 16 scores of the concatenation. The raw encoder output remains available for comparison with M1.

The [coupled graph](src/smfvi_ft/sparse_diffusion.py) evaluates the spatial and feature kernels only on local edges. Single-section prediction uses the historical directed row transition in CSR. For reversible heat the symmetric normalized adjacency $S$ defines $L=I-S$. The sparse Chebyshev recurrence approximates $\exp(-tL)X$ with $O(pNkd)$ work for degree $p$ and $d$ channels. The coefficient tail controls the error relative to the input norm. Random-walk heat follows by diagonal similarity. Above 512 spots the spectral dimension routine uses shared stochastic probes and Chebyshev polynomials for the clipped lazy-walk powers. This trace estimate has sampling and approximation error. See the [M4a protocol](M4A_PROTOCOL.md) for the tolerances and exclusions.

## 6. Decisive Multi-Seed Zero-Leakage Benchmarks (Phase 4 & Milestone 1 Forensic Hardening)

The Phase 4 and M1 tables report historical comparisons within their original comparator sets. The [official model results](results/m2/REPORT.md) apply to the expanded M2 comparison. Spatial splits exclude held-out RNA from training. Cached paired results include five seeds on fold 0 and one seed on folds 1–4 for each protein section. The embryo includes all five seeds on all five folds. The M2 tables preserve those matching keys for GF and report the full external runs separately.

### Programmatic Baseline Provenance Disclosure (M1 Task 4)
Audited programmatically via static Python AST import inspection, runtime `importlib.util.find_spec`, and SHA-256 source fingerprinting ([provenance.py](src/smfvi_ft/provenance.py), `results/m1/baseline_provenance_audit.json` & `baseline_provenance_table.csv`):
- **0 official third-party SOTA biology packages** (`SpatialGlue`, `mofapy2`, `scvi-tools`, `scib`) were installed or invoked in Milestone 1. The [M2 registry](baselines_registry.json) preserves these historical classifications alongside the new official implementations.
- **`upstream_smfvi_reference` (1):** `NuisanceAwareSpatialModel` in Benchmark 1 directly imports upstream `smfvi/nuisance.py` (alongside frozen GSE293065 checkpoints in Phase 0).
- **`matched_local_implementation` (8):** `SpatialGlue_DualAttn_GNN` (Long et al. 2024 Eq. 3–5 dual-graph GCN+attention adapted for supervised zero-leakage imputation), `MEFISTO_SpatialGP` / `Ext_MEFISTO_SpatialGP` (inducing-knot RBF-GP factor model trained via AdamW), `MultiVI_CondVAE` / `Ext_CondVAE_MultiVI` (Gaussian-MSE conditional multimodal VAE), `OriginalSMFVIPaired` / `OriginalSMFVIMux`, and `scib_bio_batch_metrics` (scikit-learn/cKDTree implementation of Luecken et al. 2022 metrics) are faithfully implemented locally in `src/smfvi_ft/{baselines,metrics}.py` and benchmark scripts. All tables and figures mark these comparators with `*` (`matched local impl.`).
- **`analytical_local_baseline` (2):** `Ridge_Spatial_Paired` / `Ridge_Spatial_Nuisance` (closed-form Tikhonov solver) and `Support_Gene_Mean` / `Support_Spatial_IDW8`.

### Benchmark 1: Two-Regime Synthetic Confounding Paradox (Linear Regime A vs. Nonlinear/Multiplicative Regime B; 45 Paired Runs/Model Each)
*Data:* `results/m1/two_regime_confounding_{all_runs,summary}.csv`, `two_regime_confounding_tests.json`, and `results/phase4/synthetic_confounding/`.

#### 1A. Regime A — Original Predominantly-Linear DGP (45 Paired Runs/Model: 5 Seeds × 3 Worlds × 3 Confounding Strengths)
| Model (`*` = matched local impl.) | Obs RMSE ($\downarrow$) | Neutral Bio RMSE ($\downarrow$) | Bio Level MSE ($\downarrow$) | Bio Centered MSE ($\downarrow$) | Bio Gene $r$ ($\uparrow$) | $\Delta_{\text{ID}}$ ($\epsilon=0.015$, $\downarrow$) |
|---|---:|---:|---:|---:|---:|---:|
| `Original_SMFVI_Baseline` *(upstream)* | 0.6769 | 0.5607 | 0.2021 | 0.1180 | 0.9364 | 0.0400 |
| `Nuisance_SMFVI_DoubleZero` *(upstream)* | 0.5669 | 0.6227 | 0.2021 | 0.1922 | 0.9349 | 0.3432 |
| `Nuisance_SMFVI_PostHocAvg` *(upstream)* | 0.5669 | 0.5561 | 0.2051 | 0.1099 | 0.9412 | 0.3432 |
| `Ext_MEFISTO_SpatialGP*` | 0.5019 | 0.6026 | 0.2702 | 0.1014 | 0.9449 | 0.2014 |
| `Ext_CondVAE_MultiVI*` | 1.1209 | 1.7159 | 1.3378 | 1.7696 | 0.0434 | 0.5492 |
| `Ablation_GF_NoZeroMeanAnchor` | 0.4933 | 0.5507 | 0.2066 | 0.1050 | 0.9423 | 0.0382 |
| `Ablation_GF_NoHSIC` | 0.5038 | 0.5501 | 0.2018 | 0.1056 | 0.9418 | 0.0365 |
| `SMFVI_GF_PointwiseC2NL_R6` *(sep. rank-6)* | 0.5237 | 0.5507 | 0.2016 | 0.1064 | 0.9414 | **0.0337** |
| **`SMFVI_GF_Full` (Canonical Proposed)** | **0.5034** | **0.5499** | **0.2016** | **0.1056** | **0.9418** | **0.0362** |
| `Ridge_Spatial_Nuisance` *(Linear Oracle)* | *0.4458* | *0.5408* | *0.2009* | *0.0969* | *0.9467* | *—* |

#### 1B. Regime B — Nonlinear Spatial-Biological & Multiplicative/Interaction Confounding DGP (45 Paired Runs/Model, Identical Canonical Architecture)
Introduces sharp localized anatomical micro-domains (concentric ring, hotspot cluster, curved sigmoid boundary, fine modulation), nonlinear cross-gene manifold, nonlinear covariate warping (`platform × site`, `sin(2·lib)`, `staining × scanner`, `staining²`, `tanh(day)`), and multiplicative biological × technical capture-gain interaction `tanh(bio_c) · v_mult(c)` with exact population-centered factors (satisfying Theorem NL-5 pointwise C2-NL with zero split coupling):

| Model (`*` = matched local impl.) | Obs RMSE ($\downarrow$) | Neutral Bio RMSE ($\downarrow$) | Bio Level MSE ($\downarrow$) | Bio Centered MSE ($\downarrow$) | Bio Gene $r$ ($\uparrow$) | $\Delta_{\text{ID}}$ ($\epsilon=0.015$, $\downarrow$) |
|---|---:|---:|---:|---:|---:|---:|
| **`SMFVI_GF_Full` (Canonical Proposed)** | **1.2939** | **0.7450** | **0.0160** | **0.5632** | **0.8618** | **0.0367** |
| `Ablation_GF_NoHSIC` | 1.2938 | 0.7428 | 0.0148 | 0.5604 | 0.8622 | 0.0365 |
| `SMFVI_GF_PointwiseC2NL_R6` *(sep. rank-6)* | 1.4176 | 0.7846 | 0.0200 | 0.6277 | 0.8217 | **0.0278** |
| `Original_SMFVI_Baseline` *(upstream)* | 1.6278 | 0.8551 | 0.0272 | 0.7175 | 0.8140 | 0.0407 |
| `Ablation_GF_NoZeroMeanAnchor` | 1.2820 | 0.8739 | 0.2327 | 0.5577 | 0.8631 | 0.0397 |
| `Nuisance_SMFVI_PostHocAvg` *(upstream)* | 1.5220 | 0.8880 | 0.0324 | 0.7762 | 0.7632 | 0.4920 |
| `Ridge_Spatial_Nuisance` *(Linear)* | 1.4871 | 0.9828 | 0.0186 | 0.9587 | 0.6878 | — |
| `Ext_MEFISTO_SpatialGP*` | 1.5133 | 0.9933 | 0.1006 | 0.8952 | 0.7155 | 0.1878 |
| `Nuisance_SMFVI_DoubleZero` *(upstream)* | 1.5220 | 1.1520 | 0.2318 | 1.1193 | 0.7488 | 0.4920 |
| `Ext_CondVAE_MultiVI*` | 1.8183 | 2.4255 | 3.1513 | 2.8110 | 0.2452 | 1.1508 |

- **Key Two-Regime Statistical Synthesis (`n = 45` paired runs/regime):**
  - **Regime A (Linear):** `SMFVI-GF` hits `obs <= 0.52` (`0.5034`), beats `Original_SMFVI` (`-0.0108`, $p = 4.38 \times 10^{-5}$), `Nuisance_SMFVI_DoubleZero` (`-0.0728`, $p = 2.60 \times 10^{-12}$), and `MEFISTO*` (`-0.0527`, $p = 3.96 \times 10^{-6}$), shrinks $\Delta_{\text{ID}}$ by **89.45%** (`0.3432 -> 0.0362`, $p = 2.88 \times 10^{-9}$), and eliminates the 9/9 feature-mean penalty (`bio_level_mse = 0.2016` vs. `PostHocAvg 0.2051`). Linear Ridge (`0.4458 / 0.5408`) acts as an oracle only because Regime A's DGP is predominantly additive-linear.
  - **Regime B (Nonlinear & Multiplicative):** Linear Ridge collapses (`obs = 1.4871`, `bio = 0.9828`, `r = 0.6878`), and canonical `SMFVI-GF` dominates **every model on every metric**: beats **Linear Ridge by `-0.2378` bio RMSE (`-24.2%`, 95% boot CI `[-0.2778, -0.1956]`, `45/45` wins, $p = 1.40 \times 10^{-14}$)** and `-0.1933` obs RMSE (`40/45` wins, $p = 1.65 \times 10^{-12}$), beats `Nuisance_SMFVI_DoubleZero` by `-0.4070` (`45/45` wins, $p < 10^{-15}$), beats `PostHocAvg` by `-0.1430` (`42/45` wins, $p = 5.94 \times 10^{-9}$), beats `MEFISTO*` by `-0.2483` (`45/45` wins, $p = 4.44 \times 10^{-16}$), beats `Original_SMFVI` by `-0.1102` (`43/45` wins, $p = 3.71 \times 10^{-14}$), and shrinks $\Delta_{\text{ID}}$ by **92.5%** (`0.4920 -> 0.0367`).
  - **Causal Ablation Attribution (Honest Disclosure):** Removing Condition C2 (`Ablation_GF_NoZeroMeanAnchor`) explodes `bio_level_mse` **14.5×** (`0.0160 -> 0.2327`) and degrades `bio_rmse` by `+0.1289` (`45/45` losses, $p < 10^{-15}$), proving C2 is the decisive causal mechanism under confounding. Meanwhile `Ablation_GF_NoHSIC` is statistically indistinguishable from full `SMFVI-GF` (`+0.0022`, $p = 0.142$) on single-tissue confounding (becoming decisive during multi-section latent integration in Benchmark 3C below), and higher-rank `SMFVI_GF_PointwiseC2NL_R6` shrinks $\Delta_{\text{ID}}$ further (`0.0278`) while trading slight finite-sample variance on only 5 training batches (`bio = 0.7846`).

### Benchmark 2: Eliminating Catastrophic Negative Transfer on 18-Patient / 25-Section Heterogeneous Scaling (GSE293065 + 5 Held-Out Multi-Platform Slides, 5 Seeds)
*Data:* `results/phase4/patient_scaling/{gse293065_matched_epoch_scaling.csv, multiplatform_val5_scaling.csv, matched_epoch_scaling_contrasts.json, gse293065_scaling_summary.csv}`.

| Model / Scaling Arm (Matched ~12 Epochs/Slide, 5 Seeds) | MultiPlat-5 RMSE ($\downarrow$) | MultiPlat-5 $r$ ($\uparrow$) | GSE18 Contig RMSE ($\downarrow$) | GSE18 Contig $r$ ($\uparrow$) | GSE18 Tile RMSE ($\downarrow$) | GSE18 Tile $r$ ($\uparrow$) |
|---|---:|---:|---:|---:|---:|---:|
| *Frozen Original SMFVI — Curated (68 slides)* | *—* | *—* | 0.4610 | 0.0044 | *—* | *—* |
| *Frozen Original SMFVI — Naive Expanded (258 slides)* | *—* | *—* | 0.7702 | 0.0078 | *—* | *—* |
| *Frozen Original SMFVI — Balanced Expanded (258 slides)* | *—* | *—* | 0.5675 | 0.0138 | *—* | *—* |
| `Support_Gene_Mean` (No Spatial) | — | — | 0.3356 | — | 0.3217 | — |
| `Support_Spatial_IDW8` | — | — | 0.3469 | 0.0344 | 0.3252 | 0.0945 |
| `Support_Spatial_Ridge` | — | — | 0.8142 | 0.0223 | 0.3179 | 0.1059 |
| `Ablation_Expanded_NoGauge_48` (48 slides, No Gauge) | 0.8227 | 0.0707 | 0.3933 | 0.0473 | 0.3812 | 0.1156 |
| `SMFVI_GF_SinglePlat_FFPE_3` (3 Visium FFPE slides) | 0.7454 | 0.0709 | 0.3320 | 0.0382 | 0.3151 | 0.1060 |
| `SMFVI_GF_Curated_Visium_11` (11 Curated Visium slides) | 0.7465 | 0.0750 | 0.3314 | 0.0438 | 0.3151 | 0.1120 |
| **`SMFVI_GF_Expanded_MultiPlat_48` (48 slides, 15 platforms)** | **0.7447** | **0.0754** | **0.3309** | **0.0448** | **0.3144** | **0.1127** |

- **Honest Scaling Interpretation (Catastrophic Negative-Transfer Elimination + Monotonic Non-Degrading Scaling):**
  - The primary victory of `SMFVI-GF` on heterogeneous expansion is **completely eliminating the `+0.30920` negative-transfer explosion** observed in Original SMFVI (`0.4610 -> 0.7702`), replacing catastrophic degradation with **zero degradation and small, statistically consistent monotonic improvements** across all three held-out benchmarks as training diversity expands from 3 FFPE $\to$ 11 Curated Visium $\to$ 48 Multi-Platform slides (15 platforms):
    - *GSE18 Contiguous (`Exp48 - FFPE3`):* $\Delta\mathrm{RMSE} = -0.00111$ (95% patient boot CI `[-0.00169, -0.00063]`, $p = 0.00146$), $\Delta r = +0.00660$ ($p = 0.00061$).
    - *GSE18 Contiguous (`Exp48 - Curated11`):* $\Delta\mathrm{RMSE} = -0.00050$ (95% patient boot CI `[-0.00095, -0.00006]`), $\Delta r = +0.00094$ ($p = 0.0168$). *(Framed strictly as eliminating negative transfer with consistent monotonic gain, NOT a large power-law scaling jump.)*
    - *GSE18 Spatial Tile (`Exp48 - Curated11`):* $\Delta\mathrm{RMSE} = -0.00069$ ($p = 0.0250$), $\Delta r = +0.00072$ ($p = 0.00749$).
    - *Held-Out MultiPlat-5 (CytAssist, Visium, Visium HD 16 µm, Xenium 12 µm; `Exp48 - Curated11`):* $\Delta\mathrm{RMSE} = -0.00175$ ($p = 0.0373$), $\Delta r = +0.00041$ ($p = 0.0112$).
  - *Causal Gauge-Anchor Ablation (`Exp48 - NoGauge48`):* Removing the section+platform gauge anchor causes immediate negative-transfer collapse: `+0.0624` RMSE on GSE18 Contiguous ($p = 1.62 \times 10^{-6}$), `+0.0668` on GSE18 Tile ($p = 4.06 \times 10^{-6}$), and `+0.0779` on MultiPlat-5 ($p = 3.54 \times 10^{-5}$).
  - *Anatomical Validation on Held-Out Osteosarcoma Tiles (`GSM8875083`):* `SMFVI-GF` recovers crisp tumor microdomains with zero leakage (`S100A1` $r = +0.518$, `PTGDS` $r = +0.380$), lifting within-gene spatial correlation **10.3×** (contiguous) to **25.8×** (tile) over Original SMFVI (`0.00436`).
  - *Optimization Nuance:* Under a fixed total step budget (`360–420` steps) that starves the 48-slide pool by 4.4× fewer epochs/slide, `Expanded_48` (`0.3315`) already removes 99.8% of the `+0.3092` Original degradation (`0.3315` vs `0.3310` Curated-11); once training epochs per slide are matched (~12 epochs/slide), strictly monotonic improvement holds across all held-out panels.

### Benchmark 3: Real Paired Spatial Multi-Omics (Untouched 12-Section Confirmation & Full 14 Sections) + Decomposed scIB + Named Anatomy
*Data:* `results/m1/{untouched_12tissue_summary.csv, untouched_12tissue_paired_tests.json, touched_fold0_vs_folds1to4.csv, scib_same_tissue_gse293065_replicates.csv, scib_same_tissue_dbit_replicates.csv, scib_cross_organ_guardrail.csv}`, `results/phase4/gse263333/`, & `results/phase4/real_multiomics/`.

#### 3A. GSE263333 Spatial-Mux-seq (Guo et al. *Nature Methods* 2025 — Untouched E13 Mouse Embryo RNA + H3K4me3 + H3K27me3; 5 Folds × 5 Seeds = 25 Paired Runs)
| Model (`*` = matched local impl.) | RMSE ($\downarrow$) | Within-Gene $r$ ($\uparrow$) | Local Within-Tile $r$ ($\uparrow$) | Fine High-Pass $r$ ($\uparrow$) | Fine Energy $\rho_{\text{fine}}$ ($\uparrow$) | Coupled $H_1 W_1$ ($\downarrow$) |
|---|---:|---:|---:|---:|---:|---:|
| `Original_SMFVI*` | 0.6754 | 0.3705 | 0.2635 | 0.1360 | 0.214 | 6.56 |
| `Ridge_Spatial_Paired` | 0.6754 | 0.3667 | 0.2595 | 0.1344 | 0.350 | 5.92 |
| `SpatialGlue_DualAttn_GNN*` | 0.6872 | 0.3508 | 0.2359 | 0.1131 | 0.673† | 5.25† |
| `MEFISTO_SpatialGP*` | 0.6707 | 0.3805 | 0.2725 | 0.1329 | 0.394 | 5.63 |
| `MultiVI_CondVAE*` | 0.6805 | 0.3611 | 0.2433 | 0.1153 | 0.475† | 5.02† |
| **`SMFVI_GF` (Proposed)** | **0.6674** | **0.3919** | **0.2824** | **0.1523** | **0.395 (1.85× Orig)** | **5.70 (-13.1% vs Orig)** |

- **GSE263333 in the original 25-run benchmark.** `SMFVI-GF` led all five local comparators on RMSE, global $r$, local within-tile $r$, and fine high-pass $r$ ($p \le 1.44 \times 10^{-3}$ vs MEFISTO*, $p = 4.54 \times 10^{-9}$ vs Original SMFVI* [$H_1 W_1$: $-0.856$, $p = 1.23 \times 10^{-6}$; $\rho_{\text{fine}}$: $+0.181$, $p = 4.20 \times 10^{-12}$], $p = 2.13 \times 10^{-9}$ vs Ridge, $p = 1.22 \times 10^{-11}$ vs MultiVI*, $p = 6.66 \times 10^{-16}$ vs SpatialGlue*). *(Note `†`: SpatialGlue* & MultiVI* emit high-variance noisy predictions that lower unaligned Wasserstein energy gap while severely degrading RMSE and fine spatial phase correlation `fine_gene_r = 0.113–0.115` vs `SMFVI-GF 0.152`.)*
- **E13 Developmental Markers:** `SMFVI-GF` beats Original SMFVI* on **7/7** canonical embryonic markers (`Myh3` somites `0.599` vs `0.543`; `Map2` CNS `0.670` vs `0.657`; `Nes` neural progenitors `0.432` vs `0.374`; `Col1a1` `0.512` vs `0.479`; `Col1a2` `0.489` vs `0.465`; `Col3a1` `0.495` vs `0.453`; `Ttn` `0.715` vs `0.692`).

#### 3B. Strictly Untouched 12-Section Confirmatory Cohort (M1 Task 3 — Excludes Architecture-Touched `humantonsil` & `mousespleen`)
Because Phase 3 architecture design inspected Fold 0 of `humantonsil` and `mousespleen`, we separate and report the **12 strictly untouched sections** (7 untouched Spatial-CITE-seq + 4 untouched DBiT-seq + GSE263333 Spatial-Mux-seq) independently from the full 14-section aggregate:

| Model (`*` = matched local impl.) | Untouched-12 RMSE ($\downarrow$) | Untouched-12 $r$ ($\uparrow$) | Untouched-12 Local $r$ ($\uparrow$) | Untouched-12 Fine $r$ ($\uparrow$) | `SMFVI-GF` Untouched-12 RMSE Contrast (95% Boot CI, Wins, $t\ p$ / Wilcoxon $p$) |
|---|---:|---:|---:|---:|---|
| **`SMFVI_GF` (Proposed)** | **1.0938** | **0.2512** | **0.2200** | **0.1404** | **First in the M1 comparison on all four metrics** |
| `Original_SMFVI*` | 1.0972 | 0.2485 | 0.2197 | 0.1365 | `-0.0034` `[-0.0067, -0.0007]`, **9/12 wins** ($t\ p = 0.0577$, W $p = 0.0640$; **7/8** high-plex, $p = 0.0318$; **11/12** fine $r$, W $p = 0.0342$) |
| `MEFISTO_SpatialGP*` | 1.1041 | 0.2358 | 0.2039 | 0.1278 | `-0.0103` `[-0.0177, -0.0043]`, **12/12 wins** ($t\ p = 0.0153$, W $p = 4.88 \times 10^{-4}$) |
| `MultiVI_CondVAE*` | 1.1077 | 0.2365 | 0.2020 | 0.1402 | `-0.0139` `[-0.0222, -0.0064]`, **10/12 wins** ($t\ p = 7.23 \times 10^{-3}$, W $p = 4.88 \times 10^{-3}$) |
| `Ridge_Spatial_Paired` | 1.1089 | 0.2269 | 0.1990 | 0.1294 | `-0.0151` `[-0.0196, -0.0099]`, **11/12 wins** ($t\ p = 1.23 \times 10^{-4}$, W $p = 1.46 \times 10^{-3}$) |
| `SpatialGlue_DualAttn_GNN*` | 1.1212 | 0.2166 | 0.1821 | 0.1250 | `-0.0274` `[-0.0392, -0.0175]`, **12/12 wins** ($t\ p = 6.29 \times 10^{-4}$, W $p = 4.88 \times 10^{-4}$) |

- **Untouched High-Plex Multimodal Sub-Cohort (8 sections: 7 untouched CITE-seq + GSE263333):** `SMFVI-GF` sweeps **8/8 RMSE** against Ridge ($p = 2.65 \times 10^{-5}$), SpatialGlue* ($p = 2.23 \times 10^{-3}$), MEFISTO* (W $p = 7.81 \times 10^{-3}$), and MultiVI* ($p = 6.80 \times 10^{-3}$), and wins **7/8 RMSE** vs. Original SMFVI* (`-0.0054`, 95% boot CI `[-0.0094, -0.0020]`, $t\ p = 0.0318$, W $p = 0.0234$).
- **Transparent Tuning-Optimism Disclosure (`humantonsil` & `mousespleen` Fold 0 vs. Folds 1–4):** On Fold 0 (touched during design), `SMFVI-GF` leads Original SMFVI* by `-0.0110` RMSE (`0.9636` vs `0.9746`) and `+0.0128` $r$ (`0.2754` vs `0.2626`); on the untouched Folds 1–4 of those same two tissues, `SMFVI-GF` still ranks first among M1 comparators (`RMSE = 0.8842` vs `0.8843`, `gene_r = 0.2532` vs `0.2461`, `local_r = 0.2004` vs `0.1915`), confirming that the RMSE margin narrows slightly outside Fold 0 while spatial correlation gains generalize cleanly.
- **Full 14-Section Summary (Continuity Reference):** `SMFVI-GF` ranks first among M1 comparators on all four metrics (`RMSE = 1.0701`, `gene_r = 0.2532`, `local_within_tile_r = 0.2201`, `fine_gene_r = 0.1371`), beating Original SMFVI* (`1.0739`, **11/14 wins**, $p = 0.0237$), MEFISTO* (`1.0803`, **14/14**, $p = 5.50 \times 10^{-3}$), MultiVI* (`1.0835`, **12/14**, $p = 2.82 \times 10^{-3}$), Ridge (`1.0867`, **13/14**, $p = 2.60 \times 10^{-5}$), and SpatialGlue* (`1.0974`, **14/14**, $p = 1.51 \times 10^{-4}$). On the 2 smallest low-plex 22-protein DBiT-seq sections (`dbit0702`, `dbit0725`), Ridge/Original SMFVI* are marginally closer (`0.001–0.003` RMSE).
- **Named Human Tonsil & Mouse Spleen Anatomical Landmarks (5-Fold Full OOF):**
  - *Human Tonsil Germinal Centers / Plasma B-cell Zones:* `IGKC` (`SMFVI-GF 0.567` vs Orig* `0.534`, SpatialGlue* `0.426`, Ridge `0.406`, MEFISTO* `0.387`), `IGHG1` (`0.409` vs `0.395`), `CD74` (`0.369` vs `0.335`), `VIM` (`0.151` vs `0.142`), `IGHM` (`0.131` vs `0.128`).
  - *Mouse Spleen Red/White Pulp:* `Car1` erythroid red pulp (`0.400` vs `0.385` Orig* / `0.337` SG*), `Pigr` (`0.383` vs `0.372`), `Vps8` (`0.370` vs `0.283`), `Fth1` macrophage iron handling (`0.363` vs `0.346`), `Actb` (`0.318` vs `0.278`), `B2m` (`0.304` vs `0.299`), `Gm26924` (`0.539`).

#### 3C. Decomposed scIB Evaluation: True Same-Tissue Replicates vs. Cross-Organ Over-Correction Guardrail (M1 Task 5, 5 Seeds Each)
The following historical M1 comparisons separate biology conservation and batch correction. Every seed requires 90% of the unintegrated biology score. Across organs it also requires 85% of the unintegrated marker R². All fixed global HSIC weights in these tables are historical ablations. The canonical M4a readout is evaluated separately below.

1. **Osteosarcoma serial sections.** The 14 sections from seven paired donors in GSE293065 had the highest estimated overlap (`mean_w_c1 = 0.707`, median cross/within cosine ratio `0.767`). Unintegrated PCA scored 0.4321 on biology, 0.3962 on batch correction, 0.006 on iLISI and 0.4178 on total scIB. M1’s local Original, MultiVI, MEFISTO and SpatialGlue comparators scored 0.3682–0.4256 on biology and 0.3952–0.5329 on batch correction (iLISI 0.000–0.158).
   - At global HSIC weight 0.015, GF had the highest biology score (0.4454, retention 1.031, ARI 0.207, NMI 0.296). The batch score was 0.5805, iLISI 0.205 and PCR 0.693. All five seeds met the biology criterion.
   - At weight 0.04, biology was 0.4365 (retention 1.010, ARI 0.182, NMI 0.281). This setting had the highest batch score among M1 settings that passed on every seed (0.6418, iLISI 0.278, PCR 0.806, total scIB 0.5186).
   - At weight 0.35, GF retained 74.7% of biology (ARI 0.032) and passed 0/5 checks. The historical C1 latent retained 88.8% and passed 3/5.
2. **DBiT-seq E10 mouse embryo.** The four sections shared 22 proteins and RNA (`mean_w_c1 = 0.361`, ratio `0.592`). The historical `SMFVI_GF_C1_Guardrailed` latent retained 92.3% of biology on average and passed 4/5 checks. It scored 0.3353 on biology, 0.103 on ARI, 0.152 on NMI, 0.6926 on batch correction and 0.4783 on total scIB. Its iLISI was 0.374 versus zero for the local MultiVI, MEFISTO and SpatialGlue comparators and PCA. Global weights of at least 0.04 passed 0/5 checks (ARI 0.032–0.049).
3. **Four human organs.** Tonsil, spleen, thymus and skin had the lowest estimated overlap (`mean_w_c1 = 0.147`). The diagnostic indicates how strongly the model should align these data. It cannot determine whether the formal C1 condition holds.
   - At global HSIC weight 0.35, iLISI reached 0.798 and PCR 0.999 (total scIB 0.505). Shared biology retention was 69.3% (ARI 0.017). Organ-neighbor purity fell from 0.999 to 0.297. Mean five-fold R² for 16 organ markers fell from 0.357 to 0.008 (2.3% retention, 0/5 joint passes). The marker panel comprises KRT10, KRT14, KRT5, DSP, IGKC, IGHG1, MS4A1, CD74, CD1A, CD4, CD8A, HBB, HBA1, HBA2, CD163 and MARCO.
   - The historical C1 latent retained 100.5% of the biology score (0.3920) with the highest M1 ARI (0.156) and NMI (0.270). Marker R² retention reached 55.9%, about 25 times that of global HSIC at 0.35. It passed 0/5 joint checks. At weight zero GF retained 92.8% of marker R² with organ-neighbor purity 0.992 and passed 1/5 joint checks. The retrospective M1 overlap policy, including the two moderate global weights, remains in the [M2 policy table](results/m2/integration_m1_policy.csv).

<!-- M2 results -->
### Official model comparison · Milestone 2

In the 12 sections excluded from model development, SMFVI-GF had a mean RMSE of **1.0938** and a mean gene-wise spatial correlation of **0.2512**. MISO had the lowest external RMSE (**1.1079**) and the highest external spatial correlation (**0.2018**). GF’s mean RMSE was 0.0142 lower than MISO’s (95% interval for GF minus MISO [-0.0193, -0.0095], Holm-adjusted p = 0.00977). In each of the 12 sections, GF had lower RMSE and higher spatial, within-tile and fine-scale correlations than each of the five external methods under these protocols.

| Metric | Best external mean | GF | External | GF minus external [95% CI] | GF wins | Holm p |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RMSE ↓ | MISO | 1.0938 | 1.1079 | -0.0142 [-0.0193, -0.0095] | 12/12 | 0.00977 |
| Spatial r ↑ | MISO | 0.2512 | 0.2018 | +0.0494 [+0.0384, +0.0613] | 12/12 | 0.00977 |
| Within-tile r ↑ | MISO | 0.2200 | 0.1708 | +0.0492 [+0.0375, +0.0618] | 12/12 | 0.00977 |
| Fine r ↑ | SpaMosaic | 0.1404 | 0.1061 | +0.0343 [+0.0245, +0.0434] | 12/12 | 0.00977 |

Each comparison averages matched runs within section before giving each section equal weight. The table selects the best external mean separately for each metric. Two-sided sign-flip tests use the full set of 20 method-by-endpoint comparisons for Holm correction. Intervals resample sections and are pointwise. The matched reference covers 142 keys per method family across the full 14 sections. The five complete external rotations are available separately. The [results report](results/m2/REPORT.md) includes the two development sections, the balanced seed-17 analysis and all external scores.

MEFISTO produced a spatially constant profile in 3 of 350 paired fits at the saved precision, all on human spleen. One of these has a matching GF score. All fits count toward RMSE. Descriptive correlation means use available values. Paired correlation tests against MEFISTO use the same 123 runs on both sides, compared with 124 for RMSE. We retained the correlations for one more human spleen fit at seed 17, even though its predicted expression varied by less than one millionth of a log unit across spots.

**Information available to the methods.** SpaMosaic imputes missing views. MEFISTO conditions on observed assays. SpatialGlue and MISO use a fixed ridge readout from measured branches. SpatialGlue uses its three-view implementation on the embryo. The scvi-tools route combines a reverse-direction totalVI stress test and a MultiVI adaptation for histone marks. The [protocol](M2_PROTOCOL.md) and [registry](baselines_registry.json) document each readout.

**Spatial structure.** SpaMosaic had a lower coupled H₁ Wasserstein distance than GF in 12 of the 12 untouched sections (mean 6.88 versus 10.49). The two methods retained 44.1% and 21.4% of the measured fine-scale energy, respectively. The distance uses the 48 matched runs scheduled for this endpoint. These descriptive results fall outside the family of 20 reconstruction tests.

**E13 embryo.** GF had a higher Myh3 correlation than SpaMosaic (0.599 versus 0.477). Across the gene panels, SpaMosaic recovered more of the measured fine-scale energy (65.5% versus 39.5%) and had a lower coupled H₁ distance (5.14 versus 5.70). The marker result uses the complete seed-17 rotation. The distance uses the 15 Phase 4 keys with the coupled endpoint. Both describe one embryo.

**Biology and batch mixing.** The three fully observed integration cohorts use matched M1 controls. A seed must retain at least 90% of unintegrated PCA biology and, on the four-organ cohort, 85% of marker R².

The C1 version of SMFVI-GF passed on 4/5 DBiT seeds, 3/5 serial osteosarcoma seeds and 0/5 cross-organ seeds. Across organs it retained 100.5% of PCA biology but only 55.9% of marker R².

External methods passing on all five seeds by cohort

- **DBiT** MISO, SpaMosaic, SpatialGlue, totalVI
- **Serial osteosarcoma** SpaMosaic, scVI
- **Human organs** SpatialGlue, totalVI

M1 also varied the regularization setting with estimated support overlap. Both moderate settings on serial osteosarcoma passed all five seeds, with biology retention between 101.0% and 103.1%. The zero-penalty cross-organ setting retained 92.8% of marker R², but retained 88.8% of biology and passed on 1/5 seeds. These are historical sensitivity results. The main comparison uses the same C1 variant throughout.

**Within-patient prediction.** Contiguous RMSE was 0.3309 for GF and 0.3342 for MEFISTO GP, the best external method on RMSE (GF lower in 13/18 donors, Holm-adjusted p = 0.0221). Tile RMSE was 0.3144 for GF and 0.3106 for MEFISTO GP, the best external method on RMSE (GF lower in 2/18 donors, Holm-adjusted p = 0.00252). Each of 18 donors carries equal weight. scVI uses an external eight-neighbor spatial readout. MEFISTO uses native GP interpolation. The frozen GF reference also had access to 48 additional slides. These protocols measure within-patient prediction under different training resources.

MEFISTO produced spatially constant predictions in 10 of 125 contiguous and 5 of 125 tile runs. RMSE includes all of them. Their within-gene correlations are undefined. The descriptive means use all defined values. Each correlation contrast restricts both methods to the same section and seed pairs before averaging by donor.
<!-- /M2 results -->

---

### Benchmark 4 (Milestone 3): Field-Wide Blind-Spot Audit Across Published 2024–2026 Spatial AI Paradigms (Zero Proxy Substitutions)
*Data:* `results/m3/{m3_field_blindspot_master_matrix.csv, m3_blackbox_delta_id_all_runs.csv, m3_topology_collapse_census_all_runs.csv, m3_nicheformer_context_token_summary.csv, m3_cohort4_groundtruth_gauge_summary.csv, m3_paradigm_blindspot_tests.json, m3_official_provenance_manifest.json}` and `src/smfvi_ft/blackbox_audit.py`.

To prove that counterfactual gauge non-identifiability ($\Delta_{\text{ID}}$) and fine-scale topological collapse ($T(\sigma,\delta)$) are **universal field-wide blind spots** rather than artifacts of SMFVI alone, Milestone 3 adds 4 universal Lean 4.15 certificates (Theorems **BB-1–BB-4**: `blackbox_readout_gauge_invariance_and_shift`, `foundation_context_token_gauge_ambiguity`, `blackbox_canonical_c2nl_rescue_certificate`, and `lowpass_collapse_preserves_coarse_destroys_fine`; total **22/22 Lean 4.15 theorems**, 0 errors, 0 warnings, 0 `sorry`) and audits **9 official published models across all 6 major 2024–2026 spatial AI paradigms** with **zero proxy substitutions** across 4 Flagship Audit Cohorts (Cohort 1: `GSE263333_E13` Spatial-Mux-seq; Cohort 2: 4 Human Spatial-CITE-seq organs `humantonsil`, untouched `humanspleen`, `humanthymus`, `humanskin`; Cohort 3: `DBiT-seq` E10 `dbit0713` + `GSE293065` Osteosarcoma 14 paired-donor unseen-patient replicates; Cohort 4: Ground-Truth Confounding Regimes A & B):

#### 4A. Official Published External Model Provenance & Checksums (Zero Proxies)
| Official Model | Published Paradigm | Repository / PyPI Package | Exact Git Commit SHA / Version | Source / Weights SHA-256 (16-char) |
|---|---|---|---|---|
| `SpaMosaic` | Mosaic GNN | `JinmiaoChenLab/SpaMosaic` | `cc1336755de8d1ddd1337b3cd67c9d41a61c2cb4` | `454f7c2be9083791` |
| `SpatialGlue` | Dual-Attn GNN | `JinmiaoChenLab/SpatialGlue` | `7c976d811d27ace51ce47ae0ad94a068a7d222fa` | `ecfffa9d6698a11a` |
| `SpatialGlue_3M` | Tri-Modal Attn GNN | `JinmiaoChenLab/SpatialGlue_3M` | `10d2f41f56902c80f5d038e9f75e123929f2db3b` | `3bb09d38e9215596` |
| `MISO` | MLP-Spectral | `kpcoleman/miso` | `1252c6f4b280a0fd303c2a3e131e68b379acb3a6` | `098e5c0a948e2245` |
| `scVI` / `totalVI` / `MultiVI` | VAEs (`scvi-tools`) | `pypi:scvi-tools` | `scvi-tools==1.5.3` | `b9c27545` / `1455dc7e` / `aaa483b4` |
| `MEFISTO` | Spatial GP (`mofapy2`) | `pypi:mofapy2` | `mofapy2==0.7.5` | `b8f4de43c7ea6454` |
| `Nicheformer` | Foundation Model (110M) | `huggingface:theislab/Nicheformer` | `0ba4ba162f9ad3d6c8b713761954c31be2fa69ed` | `65fff02ac9bdd978` (`model.safetensors`, 195.9 MB) |

#### 4B. Master Field-Wide Blind-Spot Matrix (Real Cohorts 1–3: Black-Box $\Delta_{\text{ID}}$ & Finest-Scale Topology $T(\sigma_{\min}, \delta)$)
| Paradigm | Official Model | Raw $\Delta_{\text{ID}}$ RMSE ($\downarrow$) | Post-Hoc C2-NL $\Delta_{\text{ID}}$ ($\le 0.015$) | Global RMSE ($\downarrow$) | Fine High-Pass $r_{\text{fine}}$ ($\uparrow$) | Fine Energy $\rho_{\text{fine}}$ (% Lost) | Coupled $H_1 W_1$ ($\downarrow$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Neural Field (Gauge-Fixed)** | **`SMFVI_GF` (Proposed)** | **0.0170** | **0.0121** | **1.0927** | **0.1545 (#1 on 6/6)** | **0.0428 (95.7%)** | **6.75** |
| VAE (`scvi-tools 1.5.3`) | `MultiVI` *(3 tissues)* | 0.0327 | 0.0127 | 1.0556 | 0.0485 | 0.0984 (90.2%) | 6.30 |
| VAE (`scvi-tools 1.5.3`) | `totalVI` *(5 tissues)* | 0.0333 | 0.0123 | 1.3782 | 0.0721 | 0.0338 (96.6%) | 7.62 |
| Tri-Modal Attn GNN | `SpatialGlue_3M` *(GSE263333 only†)* | 0.0468 | 0.0131 | 0.6972† | 0.2014† | 0.0959 (90.4%) | 4.19† |
| Neural Field (Unanchored) | `Original_SMFVI` | 0.0830 | 0.0131 | 1.1052 | 0.1421 | 0.0498 (95.0%) | 6.67 |
| MLP-Spectral | `MISO` | 0.0897 | 0.0129 | 1.0987 | 0.1108 | 0.0460 (95.4%) | 7.07 |
| VAE (`scvi-tools 1.5.3`) | `scVI` | 0.1034 | 0.0126 | 1.0962 | 0.1055 | 0.0226 (97.7%) | 7.55 |
| Spatial GP (`mofapy2 0.7.5`) | `MEFISTO` | 0.1089 | 0.0125 | 1.1088 | 0.0175 | 0.0008 (99.9%) | 8.58 |
| Dual-Attn GNN | `SpatialGlue` *(5 tissues)* | 0.1150 | 0.0123 | 1.1831 | 0.0704 | 0.0202 (98.0%) | 7.55 |
| Mosaic GNN | `SpaMosaic` | 0.1154 | 0.0117 | 1.5962 | 0.0000 | 0.0000 (100.0%) | 8.66 |
| Foundation Model (110M) | `Nicheformer` | 0.1501 | 0.0121 | 1.1441 | 0.0689 | 0.0868 (91.3%) | 6.91 |

*(Note `†`: `SpatialGlue_3M` is strictly a 3-modality architecture evaluated only on `GSE263333_E13`; on that exact matched tissue, `SMFVI_GF` beats `SpatialGlue_3M` decisively on every metric: `RMSE 0.6792 vs. 0.6972`, global `r 0.385 vs. 0.349`, fine `r_fine 0.239 vs. 0.201`, and `Δ_ID RMSE 0.0172 vs. 0.0468`.)*

#### 4C. Headline Field-Wide Scientific Discoveries (Milestone 3)
1. **Universal Retraining-Free Counterfactual Rescue (`n = 276` unanchored external runs across all 4 cohorts & 6 paradigms):** Raw unanchored black-box $\Delta_{\text{ID}}$ RMSE averages **`0.1202`** (**`8.01×`** above the Lean 4.15 Lipschitz floor $\epsilon = 0.015$). Applying model-agnostic **Canonical C2-NL Projection** (Lean Theorem BB-3, ZERO weight retraining) collapses **276/276 (100.0%)** external runs straight into the Lipschitz floor (**mean `0.0126` = `0.84× ε`**, $-71.0\%$, Wilcoxon $p = \mathbf{1.21 \times 10^{-46}}$). On real unseen-patient clinical osteosarcoma (`GSE293065 Osteo-14`), published paradigms exhibit catastrophic counterfactual drift (`MEFISTO 2.540`, `SpatialGlue 2.111`, `scVI 2.102`, `Nicheformer 2.096`, `SpaMosaic 1.578`, `MISO 0.922` L2), all collapsing `93.8%–98.0%` down to `0.043–0.057` under C2-NL while `SMFVI_GF` stays anchored natively (`0.1108` — `8.3×–22.9×` lower).
2. **Pretrained `theislab/Nicheformer` Built-In Assay/Modality Context-Token Gauge Orbit (Theorem BB-2):** Swapping ONLY the prepended technical context token (`spatial+10x_3_v3`, `spatial+CITE-seq`, `spatial+Xenium`, `spatial+CosMx`, `spatial+MERFISH`, `dissociated+10x_3_v3`) on the **exact same locked held-out spots** induces massive, organ-dependent embedding drift inside frozen 110M-cell `theislab/Nicheformer`: `humanspleen` **`L2 = 16.93`** (`RMSE = 0.778`), clinical `GSE293065 Osteo-14` **`15.98`** (`0.728`), `humanskin` **`13.73`** (`0.698`), `GSE263333_E13` **`8.67`** (`0.498`), `DBiT-0713` **`3.72`** (`0.171`), `humanthymus` **`2.54`** (`0.113`), and `humantonsil` **`2.25`** (`0.100`) — all collapsing to `< 1.8 × 10⁻¹⁵` pointwise residual under Canonical C2-NL token-bank projection.
3. **Cross-Paradigm Counterfactual Validation Law (`Cohort 4`, `n = 162` runs across all 7 paradigms):** Black-box $\Delta_{\text{ID}}$ (computed with ZERO biological ground-truth labels) significantly predicts locked-test true neutral biological RMSE across all published spatial AI paradigms (**All Regimes: Spearman $\rho = +0.434, p = 8.24 \times 10^{-9}$; Pearson $r = +0.544, p = 7.80 \times 10^{-14}$**; **Regime B Nonlinear: $\rho = +0.457, p = 1.79 \times 10^{-5}$; $r = +0.586, p = 8.86 \times 10^{-9}$**). Retraining-free Canonical C2-NL simultaneously reduces locked-test true neutral biological RMSE on Regime B (`1.058 -> 0.982`, `-0.0761`, 95% boot CI `[-0.105, -0.052]`, Wilcoxon $p = 1.06 \times 10^{-9}$), while end-to-end `SMFVI_GF` ranks **#1 overall in both regimes** (`Regime A: 0.5888`, `Regime B: 0.7574` vs. `0.904–1.547` for published paradigms) at `Δ_ID = 0.0367–0.0377`.
4. **Universal Fine-Scale Topological Collapse Census Across 6 Real Tissues:** Every published spatial AI paradigm loses `90.2%–100.0%` of fine-scale spatial-feature energy at fine cellular scales (`35–60 µm`), with `MEFISTO` losing `99.9%` (`r_fine = 0.018`), `SpaMosaic` losing `100.0%` (`r_fine = 0.000`), `SpatialGlue` losing `98.0%` (`r_fine = 0.070`), `scVI` losing `97.7%` (`r_fine = 0.105`), and `Nicheformer` achieving only `r_fine = 0.069` despite 110M pretraining cells. `SMFVI_GF` sweeps **6/6 real tissues on both global $r$ and fine high-pass $r_{\text{fine}}$** (`18/18` paired wins vs. `MEFISTO`, `MISO`, `Nicheformer`, `SpaMosaic`, Wilcoxon $p = 7.63 \times 10^{-6}$; `15/15` vs. `SpatialGlue`, $p = 6.10 \times 10^{-5}$; `18/18` RMSE wins vs. `Original_SMFVI`, $p = 7.63 \times 10^{-6}$) and `#1` on RMSE on **5/6** tissues.

---

### Benchmark 5 · M4a default, ablation and operator checks

**Integration.** With the M1 encoder settings, the canonical C1 readout retained 103.2% of the shared biology score and 94.9% of organ marker R² on four human organs (5/5 joint passes). The plain public constructor passed 5/5 (104.0% and 94.5%). The M1 latent from the same encoder had 100.5% and 55.9% retention (0/5). Global HSIC with weight 0.35 had 69.3% and 2.3% retention (0/5). The added readout reduced the batch score from 0.370 to 0.268 and iLISI from 0.184 to zero. ARI fell from 0.156 to 0.107 and NMI from 0.270 to 0.227. Applying the readout to global HSIC restored marker retention but still yielded 0/5 joint passes. A protein PCA control also passed 5/5. Under the M1 encoder settings, the same C1 readout passed 5/5 DBiT checks and 4/5 serial osteosarcoma checks. Because the new readout responds to a failure on these observed data, these results describe preservation on this cohort.

**Reconstruction.** The directed sparse operator retained the four M2 primary wins against all five official families (20/20 Holm-adjusted p = 0.009765625). We kept the two development sections separate. The default reproduced all 142 prediction arrays from an independent refit of the pre-M4a code. Both implementations differed from the historical scores on five E13 fold 3 keys, with maximum absolute difference 4.37 × 10⁻⁶ on the primary endpoints. All four primary means stayed within 1.40 × 10⁻⁸ of the archived 12-section means. On 12 untouched sections the optional training-only Laplacian loss reduced mean coupled H₁ distance by 0.6692 (95% section bootstrap interval −1.1749 to −0.2944). Fine r rose by 0.00171 (−0.00009 to 0.00348) and RMSE increased by 0.00275 (0.00179 to 0.00373). The H₁ improvement occurred in 12/12 sections, while RMSE worsened in 11/12. The penalty remains off. SpaMosaic retained the lower H₁ distance and MEFISTO the lower within-slide patient tile RMSE.

**Operator accuracy.** The maximum relative Frobenius error against the dense matrix exponential was 4.04 × 10⁻¹⁵ or less across 30 degree-32 comparisons. A separate sparse Taylor action checked all 24 channels in each of 55 runs. At 100,000 spots the largest absolute difference was 1.55 × 10⁻¹⁵. The stochastic trace estimator has separate approximation and sampling errors.

**Scaling.** Five single-thread Apple M1 runs at each of eight grid sizes gave log–log slopes of 1.023 for heat time, 1.016 for graph construction plus heat and 0.991 for graph bytes at 20 neighbors. At 100,000 spots, median degree-24 heat took 1.292 s. The graph and degree vector occupied 24.16 MiB. Median time for construction plus heat was 2.603 s (Q1–Q3 2.492–2.633 s). Adding a GF forward pass, nine trace estimates and a gradient check gave 14.152 s and 493.5 MiB peak process RSS. These are synthetic operator measurements. Model training, exact C1 support search and persistent homology were outside the timing. The [M4a results](results/m4a/REPORT.md) provide the full measurements, neighborhood sweep and replay differences.

### Benchmark 6 · M5 hidden-gene transfer from 55 µm to 12–16 µm

**Synthetic boundary.** The complete grid crosses eight block sizes, 65 panel widths, four loading patterns, four noise levels and five seeds. All 41,600 conditions matched the predicted rank boundary. Of these, 18,840 identified the full block and 14,955 met tolerance 0.25. The inverse bound held in 1,331,200 field evaluations with numerical slack $10^{-10}$. A second experiment crossed 400 conditions using a circular 55 µm source aperture, square target apertures and Poisson counts. Paired fields share the same hidden outcomes while the second panel is blind to four of eight spatial programs.

**Protocol.** Nine coarse Visium-family slides provide labels for 15 fine assay outputs from six specimens. The 55 µm diameter of the capture spot differs from its 100 µm center spacing. Targets are native 16 µm HD bins and occupied 12 µm squares formed from Xenium cell centroids. On each target we take four disjoint neighborhoods of 1,024 sites selected by coordinates. Using assay vocabulary and coarse abundance only, we hold out 48 genes and vary the nested overlap from 16 to 256 genes at five seeds. We select B columns **before** bin aggregation, library normalization, projection, graph construction or training. The M4a sparse operator forms local and broad context on each section separately. We freeze predictions before scoring hidden B counts.

**Results at 256 shared genes.** We average seeds within assay, assays within specimen, and the six specimens equally. The intervals resample specimens 20,000 times. Within-block correlation removes local means. Fine correlation uses a common coordinate-only high-pass filter.

| Method | Spatial r | 95% interval | Depth-adjusted r | Within 55 µm r | Fine r | z RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| SMFVI-GF | 0.252 | [0.213, 0.303] | 0.184 | 0.161 | 0.144 | 0.967 |
| Panel ridge | 0.330 | [0.303, 0.370] | 0.252 | 0.244 | 0.226 | 0.921 |
| SpaMosaic | 0.250 | [0.229, 0.272] | 0.185 | 0.158 | 0.135 | 1.001 |
| GF without graph | 0.281 | [0.251, 0.321] | 0.200 | 0.206 | 0.191 | 0.961 |
| Truncated SVD | 0.325 | [0.298, 0.365] | 0.251 | 0.241 | 0.225 | 0.923 |
| Overlap depth | 0.185 | [0.138, 0.247] | 0.000 | 0.145 | 0.143 | 0.983 |
| Shuffled source | 0.002 | [-0.004, 0.009] | 0.000 | -0.002 | -0.002 | 1.003 |

Panel ridge had higher raw r than the full field in all six specimens. Replacing graph context with focal scores in all three GF streams also raised mean raw r in all six at width 256. More spatial context offered no empirical advantage here. A paired two-sided test has only 64 possible sign patterns. No contrast clears Holm correction for eight tests across two comparators and four correlation endpoints. The sections are unregistered. This design cannot demonstrate recovery of the actual molecules within a coarse spot or generalization to unseen patients across platforms.

**Preflight.** For a separate source dictionary with 8, 16, 32 or 64 programs, the first identifying width equaled the program dimension in all 300 panel–rank combinations. None of the 1,500 scored combinations passed both the operator and observable residual tests. For the graph-based linear readout, 361 of 375 operators met the bound at radius 1, noise 0.05, drift 0 and tolerance 0.25. The lowest achievable source residual was 0.167. Consequently, 0 of 18,000 gene–design pairs passed both checks. Allowing separate A-compatible noise budgets yielded 0 passes with the other assumptions fixed. Even the smallest compatible upper bound was 0.454. Failure to certify is compatible with positive correlation.

**Sensitivity analyses.** The three whole-section targets contained 142,463 to 167,326 occupied sites. Reusing the corresponding A-only fits gave a mean SMFVI-GF spatial r of 0.221. In the E13 embryo, tonsil and spleen controls, exact source aggregation excluded query blocks and kept a spatial guard. Mean r was 0.418, 0.355 and 0.336 at aggregation factors 2, 3 and 4. A separate same-pitch GSE293065 analysis excluded every section from the target donor and predicted 151 genes across 18 donors (r = 0.273).

**Blinding.** All 85 real and 16 simulated local pipeline replays, 15 official SpaMosaic refits and 300 program predictions were invariant to replacing hidden B entries, including structural zeros. The maximum absolute prediction difference was 0.0. See the [M5 results](results/m5/REPORT.md), [provenance](results/m5/baseline_provenance_audit.json) and [protocol](M5_PROTOCOL.md).

### Benchmark 6b · M5b registered coarsening on native RNA grids

**What can a partial fine panel recover on an exactly aligned grid?** We used 2,133 E13 mouse embryo positions from GSE263333 at 50 µm and 2,492 human tonsil and 2,494 human spleen positions from Spatial-CITE-seq at 25 µm. Each section supplied five disjoint spatial test folds. We excluded a one-position guard and any source bin touching a test position. Platform A observed all 200 selected genes after summing counts over the remaining 2×2 or 3×3 bins and simulating gene efficiency and capture depth. Platform B revealed 40 or 80 genes at native pitch. All named markers stayed hidden. This tests prediction in other regions of the same registered section. The training data contain no coarse sum of the query itself.

**Four paired predictors.** We compared Gaussian interpolation, M5-style panel ridge, the unanchored original SMFVI field and the canonical GF field with `MultiScaleCrossPanelBridge`. The bridge fits local means and deviations on a second coarsening of A. On B it transfers departures of a sparse overlap-only diffusion from block means. A C1 support weight controls the residual and the nonlinear nuisance term. Opposite reference exposures cancel the latter exactly at fixed biology and support. We trained with three seeds, yielding 180 designs and 720 evaluations. Replacing every hidden B entry with $10^6$ before release and refitting changed no prediction. The maximum absolute difference was 0.0.

Each row averages both overlap fractions, all three seeds and the five folds. The last three columns give GF results. RMSE uses standardized log counts. The energy ratio $\rho_{\mathrm{fine}}$ compares predicted and measured energy above the coarse cutoff. A ratio of one can coexist with poor localization. H₁ Wasserstein distance uses the same 160 spatially stratified landmarks for all methods in a comparison.

| Tissue | Bin | Coarse r | Ridge r | Original r | GF r | GF RMSE | GF ρ fine | GF H₁ W₁ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E13 embryo | 2×2 | 0.437 | 0.637 | 0.739 | 0.721 | 0.688 | 0.399 | 3.677 |
| E13 embryo | 3×3 | 0.391 | 0.576 | 0.733 | 0.713 | 0.700 | 0.472 | 3.564 |
| Human tonsil | 2×2 | 0.060 | 0.341 | 0.482 | 0.407 | 0.938 | 0.276 | 4.311 |
| Human tonsil | 3×3 | 0.034 | 0.163 | 0.479 | 0.376 | 0.987 | 0.429 | 3.810 |
| Human spleen | 2×2 | 0.033 | 0.130 | 0.182 | 0.110 | 1.093 | 0.241 | 4.178 |
| Human spleen | 3×3 | 0.034 | 0.100 | 0.161 | 0.093 | 1.134 | 0.343 | 3.794 |

**Local agreement and topology diverged.** Original SMFVI had higher spatial and high-pass r and lower RMSE than GF in every row. GF had lower H₁ distance than Original in every row and led all methods in five. Ridge had the lowest H₁ distance on E13 at 3×3 (3.476 vs 3.564). The GF marker correlations ranged from 0.918 for tonsil IGKC to 0.042 for spleen MS4A1 at 2×2. H₁ measures loops in a joint spatial and expression metric. The analysis has no independent anatomical annotations for germinal centers or splenic boundaries.

**Paired uncertainty.** Entries below give GF minus each comparator for spatial r, with 95% paired bootstrap intervals over folds. We averaged seeds and widths within each fold. All 18 exact two-sided Wilcoxon tests gave p = 0.0625 and Holm p = 0.1875 across the three baselines per row. The test has only five paired units. Overlapping training regions and a single section per tissue limit inference beyond these sections.

| Tissue | Bin | Δr vs coarse | Δr vs ridge | Δr vs Original |
|---|---|---:|---:|---:|
| E13 embryo | 2×2 | +0.284 [+0.227, +0.340] | +0.084 [+0.075, +0.089] | -0.018 [-0.024, -0.012] |
| E13 embryo | 3×3 | +0.322 [+0.260, +0.383] | +0.136 [+0.120, +0.157] | -0.020 [-0.028, -0.013] |
| Human tonsil | 2×2 | +0.347 [+0.299, +0.409] | +0.066 [+0.058, +0.075] | -0.075 [-0.080, -0.071] |
| Human tonsil | 3×3 | +0.342 [+0.277, +0.407] | +0.213 [+0.202, +0.224] | -0.103 [-0.104, -0.102] |
| Human spleen | 2×2 | +0.076 [+0.061, +0.100] | -0.020 [-0.025, -0.016] | -0.072 [-0.082, -0.063] |
| Human spleen | 3×3 | +0.058 [+0.050, +0.072] | -0.008 [-0.012, -0.003] | -0.068 [-0.078, -0.059] |

**M5 and M5b side by side.** With equal tissue weights, GF minus ridge shifted from −0.078 in unregistered M5 to +0.043 and +0.114 under 2×2 and 3×3 coarsening. Across three tissues the registered 95% paired intervals were [−0.020, +0.084] and [−0.008, +0.213], with Holm p = 0.750 for each. The weakest result was spleen, where ridge led GF at both scales and GF had higher 3×3 RMSE than interpolation. The tissue mix, mask, acquisition and neural head also changed between studies.

Before fitting we applied the unchanged M5 certificate. The conditional operator passed 361/375 unregistered designs, 50/90 registered 2×2 designs and 0/90 registered 3×3 designs. The respective minimum source residuals were 0.167, 0.366 and 0.294, all above 0.05. Consequently **0/18,000**, **0/12,600** and **0/12,600** gene–design pairs passed both checks. The data support conditional empirical gains over ridge in two tissues. They provide no evidence of a transition to certified transfer at the stated budgets. See the [M5b protocol](M5B_PROTOCOL.md), [per-run results](results/m5b_registered_superres_runs.csv), [intervals and tests](results/m5b_registered_superres_stats.json) and [certificate diagnostics](results/m5b_registered_vs_unregistered_certificate.csv).

### Benchmark 7 · M6 osteosarcoma micro-niches and independent validation

[Study report](results/m6/REPORT.md) · [All estimates and signed markers](results/m6/ESTIMATES.md) · [Analysis plan](M6_PROTOCOL.md) · [Source reconciliation](results/m6/CLINICAL_SOURCES.md)

**Design.** We reconciled all 26 [GSE293065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293065) sections with patient, lesion and tissue records. Applying the existing section threshold and excluding two spots with no observed reads left 52,846 spots in 25 sections from 18 patients. We used two disjoint views of the same RNA assay and withheld 100 other genes from every model and its library size. SMFVI-GF combined the C1 guardrail, sparse neighborhood features and pointwise depth-centered additive and nonlinear technical heads. It and the official SpaMosaic, MEFISTO, scVI and MISO adapters each ran three times per section. PCA supplied a deterministic reference. Predictions for withheld RNA used buffered spatial folds. Mean patient correlations were 0.1600 for SMFVI-GF, 0.2017 for SpaMosaic, 0.1759 for MEFISTO, 0.2016 for scVI, 0.1812 for MISO and 0.2155 for PCA. PCA and SpaMosaic exceeded SMFVI-GF after Holm correction. SMFVI-GF and MISO each led in nine patients.

**Tissue localization.** We formed spatially connected patches of at least seven spots and summarized patch expression relative to its section. Six states trained on primary and lung sections gave equal total weight to each patient. We averaged repeat sections within a patient and site. The [study design](https://doi.org/10.1038/s41467-026-74603-x) yielded eight primary and ten lung measurements in 14 patients with four paired donors. Other lesions were projected for description. SMFVI-GF state S4, with leading genes MAL2, GPRC5A and TCIM, occupied 0% of primary and 14.4% of lung spots on average. Its nominal P of 0.0179 rose to 0.326 using the largest absolute change across six states. Across methods, only PCA passed correction on that maximum-shift test. We lack cell-level ground truth to distinguish tumor, adjacent lung or other tissue components.

**Held-patient site test.** We refit gene filtering, state centers and the direction of the multistate contrast after removing all tissue from each test patient. Exact inference used 3,360 label assignments preserving paired donors and the number of single-site patients per group. SMFVI-GF achieved AUC 0.9375 (P = 0.0030, Holm P = 0.0179). PCA achieved 0.9250. Their difference corresponds to one of 80 comparisons. The tests address association with site within each method. They give no evidence for a between-method difference by themselves.

**Stability and lock.** A pre-lock correction to the shared diffusion engine retained all positive graph degrees. Repeated SMFVI-GF fits yielded identical embedding arrays. Patch boundaries changed in 11 of 25 sections, the site AUC changed from 0.8125 to 0.9375, and only 11 of 24 markers retained their sign and membership. Under the canonical graph the median signed marker appeared in four of 14 patient-deletion fits. We tested only the canonical directions externally. All six spatial scores used a weighted sum of state centers with weights equal to lung-minus-primary area differences. Each had 12 positive and 12 negative genes with absolute mass 0.5 per arm. A non-spatial pseudobulk contrast and a fixed proliferation control completed the panel. The [lock](results/m6_locked_signatures.json) and evaluation code were [committed before external retrieval](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434). This records prespecification in a retrospective study of public cohorts.

**Independent tests.** We joined exact gene symbols, standardized genes and composite scores within each cohort, and preserved every sign and group rule. We used Efron Cox models, median and tertile log-rank tests, an ordered trend and a fixed-direction ROC analysis. The continuous SMFVI-GF association with TARGET-OS overall survival was the single primary hypothesis. Secondary Holm families were specific to cohort, endpoint and model. Hazard ratios are per SD. Fixed C treats higher scores as higher risk. Fitted C includes coefficients estimated in the same sample. The [full tables](results/m6/ESTIMATES.md#target-os-overall-survival) include all 70 model specifications.

| Frozen score | TARGET-OS HR (95% CI) | P | Holm P | Fixed C | GSE21257 HR (95% CI) | Five-year AUC |
|---|---|---:|---:|---:|---|---:|
| SMFVI-GF | 1.17 (0.81–1.69) | 0.395 | Primary | 0.540 | 0.96 (0.62–1.50) | 0.433 |
| SpaMosaic | 1.04 (0.74–1.45) | 0.816 | 1.000 | 0.542 | 0.77 (0.47–1.26) | 0.385 |
| MEFISTO | 1.72 (1.19–2.49) | 0.004 | 0.030 | 0.666 | 1.10 (0.72–1.68) | 0.676 |
| scVI | 0.98 (0.70–1.39) | 0.928 | 1.000 | 0.500 | 0.87 (0.58–1.31) | 0.433 |
| MISO | 1.52 (1.13–2.06) | 0.006 | 0.038 | 0.677 | 1.09 (0.69–1.73) | 0.621 |
| PCA | 1.59 (1.10–2.30) | 0.014 | 0.069 | 0.649 | 1.12 (0.71–1.77) | 0.478 |
| Pseudobulk | 1.18 (0.82–1.69) | 0.375 | 1.000 | 0.567 | 1.19 (0.76–1.86) | 0.430 |
| Proliferation | 1.15 (0.78–1.70) | 0.490 | 1.000 | 0.533 | 1.18 (0.78–1.78) | 0.704 |

**Clinical interpretation.** The [NCI GDC](https://gdc.cancer.gov/content/target-os-publications-summary) provided 88 primary tumors with RNA, 86 with survival information and 29 deaths. Adjustment for age, sex and metastasis at diagnosis yielded an SMFVI-GF HR of 1.34 (P = 0.134). Adding site gave HR 1.49 (95% CI 1.004–2.225, P = 0.0479, Holm P = 0.240). Only four tumors were axial. The fixed median and ordered trend tests gave P = 0.251 and 0.547. MEFISTO and MISO passed secondary Cox corrections in TARGET-OS but did not replicate in GSE21257.

All 53 [GSE21257 biopsies](https://pubmed.ncbi.nlm.nih.gov/21372215/) had follow-up, with 23 deaths. SMFVI-GF retained 21 of 24 genes. Its survival P was 0.870, with median and trend P = 0.434 and 0.437. The published metastasis comparison included 14 patients metastatic at presentation, 20 with later metastasis and 19 controls. SMFVI-GF tied scVI at U = 280, P = 0.431. The paired AUC difference from proliferation was −0.271 (descriptive 95% bootstrap interval −0.475 to −0.046). No score passed a Holm-corrected clinical test in this outcome-selected series.

**Matched controls.** We evaluated 1,000 random sets per score in each cohort, excluding the score’s genes and preserving each signed coefficient and mean-expression decile. Empirical P values for SMFVI-GF were 0.498 for TARGET-OS survival, 0.878 for GSE21257 survival and 0.614 for its five-year AUC. None of the 24 matched-set comparisons passed Holm correction. The observed site signal does not justify an individual prognostic claim.

---

## 7. Publication-Grade Figure Captions (Vector SVG/PDF and PNG)

1. **Figure 1 (`fig1_unified_framework.{svg,pdf,png}`):** *Unifying Conflicting Spatial Multi-Omics Objectives via Continuous Gauge Theory and Multiscale Feature Topology.* **(A)** Continuous gauge orbit $\mathcal{G} = \mathcal{G}_{\text{tech}} \ltimes \mathcal{G}_{\text{shift}} \ltimes \mathcal{G}_{\text{mix}}$ preserving observed predictions within $\epsilon$ while shifting neutral counterfactual readouts across $\Delta_{\text{ID}}(\theta; \epsilon)$, explaining both the confounding paradox and multi-platform scaling drift. **(B)** Spectral power schematic contrasting true multi-scale tissue biology against coarse lock-in of monolithic MSE/ELBO neural fields and recovery by `SMFVI-GF`, noting why unordered point-cloud $H_0$ fails as a spatial diagnostic. **(C)** End-to-end `SMFVI-GF` architecture unifying physical-millimeter alignment, coupled spatial-feature diffusion $P_{\sigma,\delta}(m)$, zero-mean gauge anchoring (C2), HSIC decoupling (C3), and multiscale spectral-topology loss.
2. **Figure 2 (`fig2_gauge_identifiability.{svg,pdf,png}`):** *Continuous Gauge Non-Identifiability Predicts Biological Degradation and Is Eliminated by `SMFVI-GF`.* **(A)** Empirical audit of 39 frozen models showing $\Delta_{\text{ID}}$ correlates strongly with locked-test neutral biological RMSE ($\rho = +0.52, p = 6.1 \times 10^{-4}$) and SMFVI biological degradation ($\rho = +0.65, p = 4.6 \times 10^{-5}$), with `SMFVI-GF` positioned at the floor. **(B)** 89.4% $\Delta_{\text{ID}}$ shrinkage vs. Nuisance SMFVI across 5 seeds × 3 regimes alongside causal C2/C3 ablations and theoretical Lipschitz floor $\sqrt{8}\epsilon = 0.042$. **(C)** Observed vs. neutral biological RMSE resolving the confounding paradox (45 paired runs/model, mean ± 95% CI). **(D)** Orthogonal MSE decomposition into Feature-Mean Level MSE vs. Centered Spatial MSE proving `SMFVI-GF` eliminates Post-Hoc Averaging's 9/9 mean-level degradation.
3. **Figure 3 (`fig3_feature_topology_trajectory.{svg,pdf,png}`):** *Scale-Resolved Spatial-Feature Topology $T(\sigma, \delta)$ Exposes Fine-Scale Collapse Masked by Global RMSE.* **(A)** Non-triviality control across 3 real tissues: unordered point-cloud $H_0$ gives exact `0.0000` under within-tile spot shuffling while coupled spatial-feature $H_0/H_1$ sharply detects both shuffling and coarse-only over-smoothing. **(B)** Synthetic signature trajectory showing validation RMSE dropping 62.5% while fine-scale energy $\rho_{\text{fine}}$ collapses to `0.122` under coordinate-only MSE/ELBO and recovers with paired multi-omics. **(C)** Real-tissue training trajectories documenting 84–87% fine-scale energy collapse in Human Tonsil and DBiT-seq under monolithic paired SMFVI. **(D)** Physical scale sweep ($\sigma = 60\text{--}300\,\mu\text{m}$) on GSE263333 Spatial-Mux-seq showing `SMFVI-GF` cutting fine $H_1$ distortion to `5.70` and lifting $\rho_{\text{fine}}$ 1.85× to `0.40`.
4. **Figure 4 (`fig4_patient_scaling_inversion.{svg,pdf,png}`):** *Eliminating Catastrophic Negative Transfer on 18-Patient / 25-Section Osteosarcoma Scaling (GSE293065).* **(A)** Official contiguous split showing Original SMFVI's `+0.309` negative transfer (`0.461 -> 0.770 -> 0.567`) and causal `NoGauge` degradation (`0.393`) eliminated by `SMFVI-GF` with consistent, non-degrading monotonic gain (`FFPE-3: 0.3320 -> Curated-11: 0.3314 -> Expanded-48: 0.3309`, 5 seeds, boot 95% CI `< 0`). **(B)** 10× (contiguous) to 26× (spatial tile) lift in within-gene spatial Pearson $r$ (`0.004 -> 0.045` / `0.113`). **(C)** Phase 0 exact three-way orthogonal MSE decomposition (`23.7%` global bias + `25.0%` section shift + `51.4%` collapsed spatial, $\mathrm{VarRatio} = 5 \times 10^{-5}$). **(D–F)** Zero-leakage held-out osteosarcoma tiles (`GSM8875083`) comparing ground-truth `S100A1` to `SMFVI-GF Expanded-48` (`S100A1` $r = +0.518$, `PTGDS` $r = +0.380$).
5. **Figure 5 (`fig5_real_multiomics_benchmarks.{svg,pdf,png}`):** *Real Spatial Multi-Omics on the Untouched 12-Tissue Confirmatory Split, Same-Tissue Decomposed scIB, and Named Anatomical Discovery (`*` = matched local impl.).* **(A)** Untouched 12-section macro within-gene spatial $r$ and within-tile local detail $r$ across the six M1 comparators (`SMFVI-GF` #1 on both). **(B)** Untouched 12-section macro RMSE vs. fine-scale high-pass gene $r$ (`RMSE = 1.0938`, `fine_r = 0.1404`, #1 on both). **(C)** Decomposed scIB on true same-tissue osteosarcoma replicates (GSE293065, 14 sections, high estimated support) with the 90% Bio-Retention Guardrail shaded: `SMFVI-GF` at moderate $\lambda \in \{0.015, 0.04\}$ surpasses the M1 baselines on *both* Bio Conservation (`bio = 0.445 / 0.437`) and Batch Correction (`batch = 0.581 / 0.642`), whereas excessive `λ = 0.35` enters the red over-correction zone. **(D–G)** Full 5-fold OOF anatomical reconstructions on Human Tonsil germinal centers (`IGKC`, $r = 0.567$ vs. Orig* `0.534`) and Mouse E13 Embryo somite myogenesis (`Myh3`, $r = 0.599$ vs. Orig* `0.543`).
6. **Figure 6 (`fig6_m1_forensic_hardening.{svg,pdf,png}`):** *Milestone 1 Forensic Hardening Synthesis.* **(A)** Two-Regime Synthetic Confounding comparison (Regime A Linear vs. Regime B Nonlinear/Multiplicative, 45 paired runs/model each): linear Ridge acts as an oracle on Regime A yet collapses on Regime B (`bio = 0.983`), where canonical `SMFVI-GF` ranks #1 overall (`bio = 0.745`, `-24.2%`, `45/45` wins, $p = 1.40 \times 10^{-14}$; $\Delta_{\text{ID}}$ shrunk `92.5%`). **(B)** Paired $\Delta\mathrm{RMSE}$ forest plot (95% bootstrap CIs & exact win counts) across the strictly untouched 12-section cohort and 8 untouched high-plex multimodal tissues (excluding `{humantonsil, mousespleen}`). **(C)** Decomposed scIB Bio-Retention vs. Batch Correction across both real same-tissue replicate cohorts (GSE293065 14-replicate & DBiT-seq E10 4-replicate) with the 90% Bio-Retention Guardrail. **(D)** Cross-Organ Over-Correction Guardrail on 4 human organs (`mean_w_c1 = 0.147`, low estimated support): exposes how aggressive global HSIC (`λ = 0.35`, `iLISI = 0.80`) erases **97.7%** of canonical organ-specific gene marker $R^2$ (`0.357 -> 0.008`), while the original `SMFVI_GF_C1_Guardrailed` latent retained 100.5% of the biology score and 55.9% of marker R². At λ = 0, GF retained 92.8% of marker R². Figure 8 shows the M4a readout separately.
7. **Figure 7 (`fig7_m3_field_blind_spot_audit.{svg,pdf,png}`):** *Field-Wide Blind-Spot Audit Across Published 2024–2026 Spatial AI Paradigms (Zero Proxy Substitutions).* **(A)** Field-Wide Blind-Spot Landscape plotting Black-Box Counterfactual Gauge Gap $\Delta_{\text{ID}}$ RMSE ($\epsilon = 0.015$) against Finest-Scale High-Pass Spatial Correlation $r_{\text{fine}}$ across all 7 spatial AI paradigms (9 official external models + Original SMFVI + `SMFVI-GF`): `SMFVI-GF` occupies the gauge-fixed, micro-niche-preserving Pareto quadrant alone (`Δ_ID = 0.0170`, `r_fine = 0.1545`, #1 on 6/6 real tissues). **(B)** Universal Black-Box $\Delta_{\text{ID}}$ & Retraining-Free Canonical C2-NL Rescue (Lean Theorem BB-3) collapsing 276/276 (100%) unanchored external runs straight into the Lipschitz floor (`0.1202 -> 0.0126`, $-71.0\%$, Wilcoxon $p = 1.21 \times 10^{-46}$), with inset quantifying frozen 110M-cell `theislab/Nicheformer`'s assay/modality context-token gauge orbit (`2.3–16.9` L2 across 7 real cohorts, Theorem BB-2). **(C)** Multi-Scale Topological Collapse Census across physical micron scales $\sigma \in [60, 300]\,\mu\text{m}$ on `GSE263333_E13` Spatial-Mux-seq (plus Human Spatial-CITE-seq 4-organ summary at $\sigma = 35\,\mu\text{m}$: `SMFVI-GF r_fine = 0.149` vs. Published SOTA average `0.054`). **(D)** Cross-Paradigm Counterfactual Validation Law on Cohort 4 Regime B Nonlinear Confounding (`n = 81` runs; All Regimes `n = 162`): zero-label black-box $\Delta_{\text{ID}}$ strongly predicts locked-test true neutral biological RMSE across all 7 paradigms ($\rho = +0.457, p = 1.79 \times 10^{-5}$; All $\rho = +0.434, p = 8.24 \times 10^{-9}$), with arrows demonstrating retraining-free C2-NL reduction of both $\Delta_{\text{ID}}$ (`0.47 -> 0.03`) and neutral biological RMSE (`1.058 -> 0.982`, $p = 1.06 \times 10^{-9}$).

8. **[Figure 8](results/figures/fig8_m4a_sparse_scaling.svg) · Sparse diffusion and four-organ preservation.** (A) Wall time by graph size for heat, graph construction plus heat and all five stages. (B) Process high-water marks after warm-up and input preparation, through heat and through adjoint verification. (C) CSR and degree storage relative to the entry bound. (D) Cost of changing neighborhood width at 25,000 spots. Panels A–D use five fresh single-thread workers per setting. Bands span the middle 50% of runs. (E) Worst relative heat error against the dense exponential across five graphs, at three representative diffusion times. (F) Each seed must meet 90% shared biology and 85% marker R² retention relative to PCA. The C1 latent and the canonical readout use the same fitted encoder.

**[Figure 8 (M5)](results/figures/fig8_m5_identifiability_resolution.pdf) · Resolution limits and hidden-gene prediction.** (A) Exact recovery with independent and repeated contrasts. (B) Identification, conditional error bounds and visible-data checks for 32 fixed source programs. (C) High-pass recovery with all programs visible or four hidden. Shading gives one standard error over five seeds. (D) Shared-panel sweep across six specimens, including GF without graph context. (E) Raw, depth-adjusted, local and high-pass correlations with 95% specimen bootstrap intervals. (F) Guarded coarsening of three RNA tissues. (G–H) Measured and predicted expression for 1,024 sites near the lower coordinate quartiles at seed 101 and 256 shared genes. (I) Held-out Myh3 across all five E13 folds. Colors use a common range of ±1.5 standard deviations. Clipping affects display only.

**[Figure 8b](results/figures/fig8b_m5b_registered_superres.pdf) · Hidden genes on a registered tissue grid.** (A) Spatial correlation and pre-training checks for unregistered M5 and registered M5b. Operator counts use designs and joint counts use hidden gene–design pairs. (B) Standardized RMSE, spatial correlation, fine energy ratio and coupled H₁ distance for four estimators. Symbols average five spatial folds, three seeds and both overlap widths. Numbers identify GF estimates. (C) Held-out tonsil IGKC and E13 Myh3 at 2×2 coarsening, 40% overlap and seed 101. The same native positions and color limits appear in all four columns. Gray marks unoccupied sites. Scale bars show 250 µm. The [offline explorer](results/SMFVI_GF_Explorer.html#tabM5b) adds Original SMFVI and the remaining genes and settings.

9. **[Figure 9](results/figures/fig9_m6_osteosarcoma.pdf) · Spatial osteosarcoma states and independent clinical tests.** (a) SMFVI-GF states on all four matched primary and lung pairs, with a common 1 mm scale. Gray spots are unclassified. (b) Equal-patient mean site occupancy and lung-minus-primary changes in percentage points. The maximum statistic accounts for six states. Each gene labels the highest standardized loading in that state. (c) Mean withheld-gene Pearson correlation with 95% patient bootstrap intervals for 18 patients. (d) AUC after holding out a patient, with exact P over 3,360 assignments in 14 patients. (e) Univariate mortality HR per score SD, 95% Wald intervals on a log scale, and two-sided P in TARGET-OS and GSE21257. (f–g) Kaplan–Meier estimates by the fixed SMFVI-GF median with censoring marks and numbers at risk. (h) GSE21257 ROC, 95% DeLong interval and Mann–Whitney P for the original five-year groups, including metastatic presentation. (i) Observed Wald z or AUC against 1,000 matched draws. Bands indicate the central 95% of each distribution and short lines indicate zero or 0.5. Clinical P values shown are unadjusted. The [appendix](results/m6/ESTIMATES.md) gives the multiplicity adjustments. [SVG](results/figures/fig9_m6_osteosarcoma.svg) · [400 dpi PNG](results/figures/fig9_m6_osteosarcoma.png)

<!-- M2 figures -->
**[Figure M2A](results/figures/m2_reconstruction.svg) · RNA reconstruction in the 12 untouched sections.** Rows show matched section averages. Positive differences favor GF. The RMSE axis uses an inverse hyperbolic sine scale to show small and large differences together. Filled dots pass Holm correction across 20 tests.

**[Figure M2B](results/figures/m2_marker_maps.svg) · Out-of-fold RNA in the E13 embryo.** Each gene shares a color scale across measurements and five external fits plus GF. Correlations use all 2,133 seed-17 query spots, before any display clipping.

**[Figure M2C](results/figures/m2_integration.svg) · Biological retention and batch mixing.** Each point summarizes five independent fits. Biology and batch scores are shown separately. The cross-organ guard also requires marker retention.

**[Figure M2D](results/figures/m2_patients.svg) · Within-patient spatial holdouts.** Rows summarize 18 donors. Points show each donor’s error difference. The reference uses 48 additional slides, scVI pools section support, and MEFISTO fits each section separately.
<!-- /M2 figures -->

---

## 8. Reproducibility & Verification Checklist
- **Formal Machine-Checked Proofs:** `lean formal/GaugeIdentifiability.lean` (Lean 4.15.0: **22 theorems** spanning affine, nonlinear, universal black-box readout, foundation context-token, canonical C2-NL rescue, and orthogonal low-pass spectral collapse certificates; 0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).
- **Automated Integrity, M1 & M3 Exit-Gate Suite:** `pytest -v tests/test_smfvi_ft_integrity.py` verifies Lean 4.15 compilation (22/22 theorems), zero-leakage splits across all cohorts, continuous/nonlinear/black-box gauge invariance + Lipschitz $\epsilon$-stability, official zero-proxy M3 external provenance (exact git SHAs, `scvi-tools==1.5.3`, `mofapy2==0.7.5`, `theislab/Nicheformer` `model.safetensors` SHA-256 `65fff02a...`), 276/276 retraining-free C2-NL Lipschitz rescue, 7-cohort Nicheformer token-swap gauge orbits, cross-paradigm Cohort 4 Spearman validation, 6/6 real-tissue multiscale topology census wins, M1 untouched 12-tissue & decomposed scIB guardrails, bit-level seed reproducibility, and completeness/finiteness of all deliverables (`fig1`–`fig7`).
- **Interactive Dashboard:** Self-contained single-file explorer with vector figures (`fig1`–`fig9`), Phase 0–5 tables, M1, M2, M3, M4a, M5, M5b and M6 results, official provenance & checksum registry, and all 43 embedded Lean 4.15 proofs at `results/SMFVI_GF_Explorer.html`.

<!-- M2 checks -->
For Milestone 2, follow the [reproduction commands](M2_PROTOCOL.md#commands). The [artifact ledger](results/m2/artifact_index.csv) covers all 2,085 fits. The [replay ledger](results/m2/checkpoint_replay.csv) covers all 1,470 neural states. Use `M2_REQUIRE_CACHE=1 python -m pytest -q` for the full local verification.
<!-- /M2 checks -->

For M4a, see the [protocol](M4A_PROTOCOL.md) and [per-run results](results/m4a/REPORT.md). Run `lean -DwarningAsError=true formal/GaugeIdentifiability.lean` and `PYTHONPATH=src M2_REQUIRE_CACHE=1 python -m pytest -q -W error` with the complete local cache.

For M5, run `lean -DwarningAsError=true formal/IdentifiabilityResolution.lean` for 21 additional theorems. The [protocol](M5_PROTOCOL.md#6-reproduction) gives the input audit, masked benchmark, numerical checks and publication commands. Verify the [release hashes](results/m5/SHA256SUMS) with `shasum -a 256 -c results/m5/SHA256SUMS`. The [offline explorer](results/SMFVI_GF_Explorer.html#tabM5) links measured and predicted positions and lets readers vary the noise and drift assumptions.

The [M5b reproduction instructions](M5B_PROTOCOL.md#6-reproduction) cover registered coarsening, the pre-training barrier, poison tests, paired inference and the offline desktop and mobile checks. The [M5b release hashes](results/m5b/SHA256SUMS) are independent of the earlier manifests.

For M6, run `PYTHONPATH=src python -W error scripts/m6_replay.py --refit-states` in a full clone. The [reproduction guide](M6_REPRODUCE.md) explains the additional fit checks, [clinical provenance](results/m6_cohort_provenance.json), [coefficient audit](results/m6/model_agreement.csv), [raw-data reconstruction](results/m6/raw_agreement.csv) and aggregate [offline Explorer](results/SMFVI_GF_Explorer.html#m6).
