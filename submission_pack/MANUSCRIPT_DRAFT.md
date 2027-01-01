# Gauge fixing separates decoder identifiability from biological recovery in spatial multi-omics

Utsav Sunil Kumar

*Article draft for author review. Author list, affiliations, correspondence and declarations require confirmation.*

## Abstract

A spatial decoder can predict measured expression while assigning different signals to biology and technical variation. We characterize this ambiguity, fix a reference-dependent readout and derive a separate condition for recovering finer spatial fields. Two Lean sources verify 43 results. Across simulated worlds, a gauge-fixed neural field outperformed spatial ridge under multiplicative confounding but lost under linear confounding. All 258 external readout probes met the projected perturbation budget, yet biological error sometimes increased. Training reached 250,000 synthetic spots, while an equally large real fit showed unstable alignment. In registered coarsening, none of 25,200 gene–design pairs satisfied the source noise assumption, and the original model led all six spatial comparisons. Osteosarcoma profiles distinguished tissue sites, but the locked score showed no survival association in either external cohort. These results separate a checkable constraint on model outputs from the evidence needed to interpret those outputs biologically.

---

Spatial assays measure different molecular panels at different resolutions [1–3]. A researcher may use these measurements to ask what expression would look like without a technical effect, which transcripts vary inside a coarse spot, or whether a local pattern transfers to a new patient. Reconstruction on observed data can answer each of these questions only under additional assumptions.

Consider a section in which tissue composition varies with library depth. A decoder can assign a depth-associated component to the biological field or absorb it into a technical correction. Both assignments can give identical predictions at every measured site. Related work on latent-variable models establishes the importance of inductive biases and auxiliary variables for identifying representations [4,5]. Here we focus on an output that a user could actually report, the predicted field at a specified technical reference.

We study this output using a gauge-fixed spatial neural field (SMFVI-GF). We first ask when a decomposition is unique given the decoder. We then ask what the measurements determine, even if the decoder is fixed. Finally, we test predictions against held-out molecular measurements and scores fixed before access to external outcomes. The distinction matters because each test can succeed while the next one fails.

## Results

### A reference fixes one readout

Write the decoder as $F(z,h)=B(z)+T(z,h)$, where $z$ is a state and $h$ a technical condition. For any admissible function $u(z)$, replacing $B$ by $B+u$ and $T$ by $T-u$ leaves $F$ unchanged (Fig. 1a). With weights $w_h\geq0$ summing to one on a fixed reference bank, the condition we call C2-NL is $\sum_h w_h T(z,h)=0$ for each state. Averaging the decoder now gives the only possible $B(z)=\sum_h w_h F(z,h)$. The residual is uniquely $F-B$. This projection is invariant to the original shift and applying it twice has the same effect as applying it once.

If two observational functions differ by at most $\epsilon$ at every reference condition, their projected values differ by at most $\epsilon$ in the same norm. The argument uses the triangle inequality with nonnegative weights. It leaves a consequential choice to the investigator. Different reference weights can give different biological readouts, even with a perfect decoder. A missing state–condition combination also requires extrapolation. The proof gives no information about whether section identity encodes tissue type.

The formal audit checks 22 gauge results and 21 results on resolution in Lean 4.15. The latter address ambiguity in the measurements themselves. Neither set of results supplies a biological ground truth.

### Smaller perturbation gaps can accompany larger biological errors

For each of two simulation mechanisms we paired 45 fits by world, confounding level and seed (Fig. 1b). In the predominantly linear regime, GF had mean biological root mean square error (RMSE) 0.550 against 0.541 for spatial nuisance ridge. GF won 7 of 45 pairs. With nonlinear multiplicative interactions the means were 0.745 and 0.983, respectively, and GF won all 45. These pairings describe variation across fits within three simulated worlds.

We fitted downstream heads to nine external representation variants [6–13]. Across 258 runs their mean perturbation gap fell from 0.1193 to 0.0127 RMSE after projection (Fig. 1c). All projected probes were within the 0.015 budget. Nine gaps increased. The archived aggregate also includes 18 local nuisance controls, giving 276 runs and means of 0.1202 and 0.0126. The searches use different support constraints before and after projection. A finite search can miss admissible shifts, and the comparison cannot isolate a causal effect of centring.

Biological truth was available in simulation. For the external representations, projection raised mean biological RMSE from 0.724 to 0.752 in the linear regime and lowered it from 1.033 to 0.978 in the multiplicative regime (54 runs each, Fig. 1d). The pooled rank correlation between the raw gap in Euclidean norm and biological RMSE was 0.434 across 162 simulated runs including internal methods. Shared worlds, repeated fits and model differences limit its interpretation as a predictor of error.

### Prediction, topology and marker retention rank solutions differently

We evaluated masked RNA prediction on 14 paired sections, excluding two development sections from the primary contrasts. In the remaining 12 sections GF attained mean RMSE 1.0938 and spatial correlation 0.2512. Against MISO, the closest external family on these endpoints, the difference in spatial correlation was 0.0494 (95% section bootstrap interval 0.0384–0.0613). All 20 contrasts across five families and four endpoints favoured GF (Holm-adjusted $P=0.00977$ each, Fig. 2a–d and Extended Data Figs. 1 and 2). This comparison depends on how each method handles an absent modality. The original local model was close in spatial correlation (0.2485).

Averaged across the same sections, SpaMosaic gave a smaller distance between fine-band persistence diagrams than GF (6.88 versus 10.49 for one-dimensional features). A Laplacian penalty lowered the GF distance to 9.82 and raised fine-band correlation from 0.1404 to 0.1421, while worsening overall RMSE to 1.0965. We kept the penalty off by default. MEFISTO also achieved lower error on a separate within-patient tile task (0.3106 versus 0.3144, Extended Data Fig. 4).

In a four-organ integration test the original latent representation retained 100.5% of the reference biology score but only 55.9% of marker $R^2$, missing the joint criterion in all five seeds. A post hoc readout incorporating observed companion features retained 103.2% and 94.9%, respectively, passing all five seeds. Protein principal components also passed. Batch mixing declined with the companion readout (Fig. 2e,f and Extended Data Fig. 3). Organ identity and batch are entangled here, so stronger mixing can discard useful variation.

### Atlas-scale training and a separate protein check

At 100,000 synthetic spots sparse graph construction and heat application together took 2.603 s in the operator benchmark (Extended Data Fig. 5). This excludes training. We therefore timed a complete 20-epoch workflow including inference, a reference audit and persistent homology on 512 landmarks (Fig. 3 and Extended Data Fig. 6). At 250,000 synthetic spots two runs with other Python workloads took 224.33 s at 0.834 GiB and 204.38 s at 0.968 GiB. The first unflagged replay at that size took 179.32 s at 1.232 GiB. Input and embedding hashes matched at all four GF sizes. Across six methods and four sizes, 11 workflows completed. The replay recorded 9 allocation guards, 1 host-pressure stop and 3 timeouts.

Two public breast sections yielded 250,000 cells and 377 shared genes. A first attempt stopped under host pressure at 194.37 s and 0.692 GiB. A second fit completed with 5 million cell visits. The workflow took 177.73 s and 1.019 GiB under contention. Its maximum absolute technical mean was $2.38\times10^{-7}$, below the $10^{-5}$ threshold. **The mean training objective nevertheless rose from 1.38 to 1,642,688.** An instrumented repeat matched the input and embedding hashes and reproduced the loss exactly. The alignment term rose sharply in epoch 8 and reached 1,642,389 in epoch 20, while reconstruction mean squared error was 1.44. The execution gate passed, but this fit cannot substantiate convergence or useful reconstruction. Separately, we withheld all 282 protein channels from representation fitting in four spatial CITE-seq sections. After removing tile means, GF correlations exceeded the local shuffle threshold in skin (0.152 versus 0.058), spleen (0.069 versus 0.029), thymus (0.131 versus 0.035) and tonsil (0.078 versus 0.044). RNA principal components and a position-plus-depth control both exceeded GF in spleen and tonsil. These checks use previously analysed tissues. They measure alignment with a withheld modality under transductive RNA access.

### Resolution depends on independent information

Let $A$ denote the permitted measurements and $T$ a requested fine field. The target is identifiable exactly when it is constant on each fibre of $A$. For linear maps this is equivalent to $\ker A\subseteq\ker T$. A graph computed from $A$ alone adds no distinction between two states in the same fibre. If a coarse sensor reveals the first $c$ independent modes and overlap adds the next $m$, recovery of the first $r$ modes requires and suffices that $m\geq\max(0,r-c)$.

In a four-by-four block with one mean, the fifteenth independent contrast completed the rank. Repeating each contrast twice delayed that point until the twenty-ninth added row. Attenuating the last contrast preserved rank but raised inverse gain from 1 to 50 (Fig. 4a). With noise norm 0.05, the corresponding inverse bound rose from 0.05 to 2.5. Measurement count alone misses both effects.

Across 15 unregistered fine assays from six specimens [14], 361 of 375 designs met the operator tolerance. The smallest source residual was 0.167 against a 0.05 budget. Consequently **0 of 18,000** gene–design pairs were source-feasible (Fig. 4b). At 256 shared genes, spatial correlation reached 0.252 for GF, 0.330 for panel ridge, 0.281 for GF without graph context and 0.250 for SpaMosaic (Fig. 4c,d). Ridge and the graph ablation exceeded GF in all six specimens. No primary comparison cleared the Holm threshold.

### Registration leaves a source mismatch

To remove uncertainty about spatial registration, we coarsened measured grids while withholding fine RNA labels. The operator passed in 50 of 90 designs at twofold binning and zero of 90 at threefold binning. Source feasibility was **0/12,600 at each scale, or 0/25,200 overall**. This rejects the specified noise assumption for these designs. It leaves open whether other source models could support useful bounds.

Original SMFVI attained higher spatial correlation than GF in all six tissue-by-scale rows (Fig. 5). GF exceeded panel ridge in embryo and tonsil but trailed it in spleen at both scales (0.110 versus 0.130 and 0.093 versus 0.100). At threefold binning in spleen GF RMSE was 1.134, worse than coarse interpolation at 1.096. GF had the lowest fine-scale loop distance in five rows. All 18 pooled-width spatial comparisons gave two-sided raw $P=0.0625$ and Holm-adjusted $P=0.1875$ within their respective three-comparator families. All 36 width-specific comparisons had study-wide adjusted $P=1$. The available five folds sharply limit attainable significance.

### Tissue site separates more readily than patient outcomes

We derived spatial states from 52,846 spots in 25 osteosarcoma sections from 18 patients (GSE293065 [15]). The primary-versus-lung analysis involved 18 patient–site units from 14 patients. With each patient held out in turn, GF achieved an area under the receiver operating characteristic curve (AUC) of 0.9375 (75 of 80 pairs, exact $P=0.00298$, six-method Holm $P=0.0179$). PCA reached 0.925. The largest individual state shift gave a maximum-statistic $P=0.326$. PCA also led GF on held-out RNA correlation in all 18 patients (mean 0.2155 versus 0.1600).

The site result depended on how graph weights close to zero were handled (Fig. 6a,b). Retaining positive degrees previously treated as zero affected only 34 spots, yet changed patches in 11 sections. State agreement was 0.349 by adjusted Rand index. Only 11 of 24 markers retained their sign and membership. The earlier graph gave AUC 0.8125 ($P=0.072$). Both versions were examined during discovery.

Eight scores were fixed before access to the external cohorts. For the primary GF score, the hazard ratio per standard deviation in TARGET-OS was 1.17 (95% confidence interval 0.81–1.69, $P=0.395$, 29 deaths among 86 patients). In GSE21257 [16] it was 0.96 (0.62–1.50, $P=0.870$, 23 deaths among 53 patients). Five-year metastasis AUC was 0.433 (0.273–0.594) versus 0.704 for proliferation (Fig. 6c,d). The latter score had Holm $P=0.118$. Secondary TARGET-OS survival associations for MEFISTO and MISO did not replicate. These results offer no support for clinical use.

## Discussion

The useful property of a centred decoder is that its reported neutral value can be recomputed from its condition-specific predictions. This provides a direct check on the readout and a way to identify which reference was used. The biological interpretation still rests on the support of the data and the choice of technical variable. Changing that choice changes the scientific question.

The resolution experiment illustrates a second boundary. A well-conditioned inverse can be accurate on its stipulated field class while failing a necessary compatibility check on the very observations used to fit it. Reporting that failure alongside predictive correlations prevents a conditional error bound from being interpreted as measured accuracy. The strong performance of ridge and the original neural field also argues for retaining simple controls when testing finer spatial reconstructions.

The study reuses benchmark tissues, and the readout and graph convention evolved during discovery. Single-host timings, local shuffles and repeated spatial folds provide limited independent replication. The clinical comparison changes both assay and endpoint, from spatial site composition to bulk patient outcome. The null results cannot distinguish loss of spatial information from absence of a transferable association. A decisive next experiment would vary technical conditions within the same biological material, fix the reference before observing paired measurements and evaluate the resulting biological field against an independently acquired modality.

## Methods

### Readout and stability

The estimand is the reference-averaged decoder output for a fixed state. The shift argument applies whenever the transformed functions remain in the model class. For a common probability measure on a finite bank, Jensen's inequality gives

$$
\|B_1(z)-B_2(z)\|^2 \leq \sum_h w_h\|F_1(z,h)-F_2(z,h)\|^2.
$$

The same inequality holds after averaging over a common state distribution. A validation error on the observed pairs alone need not bound the right-hand side. Our formal sources cover algebraic transformations, finite weighted identities, stability, observation fibres and resolution. The Lean stability certificate uses integer coordinates and total-weight scaling. The displayed Euclidean argument states the normalized real-valued interpretation. We ran both files with warnings as errors and inspected each declaration's dependencies. The only nonempty dependencies were standard Lean axioms of propositional extensionality, quotient soundness and classical choice. Training software and floating-point arithmetic remain outside this verification.

### Neural fields and perturbation experiments

The paired field encodes focal features and their spatially diffused context. Its decoder combines a biological pathway with a technical term centred at each state over the selected reference conditions. C1 uses overlap estimates to restrict dependence regularization where the observed groups have poor common support. This heuristic cannot guarantee separation of biology and nuisance. The public AnnData interface and the historical task-specific fields differ in inputs, reference banks and optimization. We retain each task's configuration.

The simulation crossed three worlds, independent, partial or strong confounding, five random seeds and two mechanisms, with ten fitted model variants (900 rows). Local approximations in this experiment are distinct from the released implementations in the paired benchmark. We computed errors against the simulated neutral field and paired on the full design key.

For the downstream audit we fitted conditional prediction heads on frozen embeddings. We searched for perturbations that displaced the neutral prediction while constraining observational prediction drift to 0.015 RMSE. The raw search included validation pairs and a sampled set of observed test inputs. The projected search evaluated a grid of sampled states crossed with training reference conditions, then averaged over conditions. No test response enters the perturbation constraint. Each feasible displacement lower-bounds the supremum for its own constraint. The 354-row archive contains 192 measured-data and 162 simulation runs. The external subset includes separate two- and three-modality SpatialGlue implementations. We calculated group means directly from individual rows and treated the pooled rank correlation descriptively.

### Masked prediction and topology

Nine spatial CITE-seq sections, four DBiT sections and one spatial-Mux-seq embryo supplied paired data [1–3]. Query tiles spanned 10 by 10 native sites with a one-site Chebyshev buffer. We used 128 training-selected RNA genes for protein sections and 256 genes for the embryo. Observed companion measurements remained available. We used the archived official model adapters, including native conditional prediction where supported and training-only linear readouts where required. In particular, masking RNA with protein available reverses the usual missing-protein task for totalVI. Results characterize the specified adapters.

The 13 protein sections have five GF seeds on the first fold and one on each other fold. The embryo has five seeds throughout. We matched 142 keys per comparator before excluding human tonsil and mouse spleen. Primary tests used 124 matched keys, except the MEFISTO correlation tests with 123 defined pairs. We averaged within section and weighted sections equally. Two-sided exact paired sign flips assumed exchangeable signs. We used 10,000 section bootstrap draws and Holm correction across 20 tests. Sections can share study and species effects.

Spatial correlation averages gene-wise Pearson correlations across positions. The within-tile analysis removes tile means. The fine band subtracts the locally diffused signal. For topology, graph edge length combines physical distance divided by a spatial scale and feature distance divided by a feature scale in quadrature. Shortest paths define distances for persistent homology. The one-dimensional Wasserstein comparison measures discrepancies in loop persistence. This statistic can reward similar geometry without assigning expression to the right gene or site. In the four-organ check, retention thresholds were 90% for the shared biology proxy and 85% for marker prediction relative to unintegrated principal components. We analysed 1,400 spots with five seeds.

### Resource measurements and orthogonal readout

We used order-12 Chebyshev diffusion on a sparse 20-neighbour graph [17] and 128 random features to approximate the Hilbert–Schmidt independence criterion [18,19]. The CPU benchmark used 500 synthetic genes, 32 proteins, four batches, seed 17, a 16-dimensional latent, batches of 512 and 20 passes through each spot. We reconstructed all genes and computed landmark persistence at 512 stratified sites. We used an exact-kernel check at 5,000 spots. Timing starts after imports and fixture generation. External methods have a separate 180 s process deadline including startup. Allocation guards apply an 8 GiB limit. We stop on critical host pressure or warning pressure with at least 256 MiB recent swap growth across five samples. These outcomes are censored.

Each replay worker ran alone within the benchmark on an eight-core Apple M1 with 8 GiB memory, with numerical thread pools and PyTorch intra- and inter-operation counts set to one. We required ten quiet one-second samples before launch. The selection rule retained the first unflagged outcome in each cell, including stops. Launch load at least eight or another monitored Python process using at least 0.05 CPU seconds in a sampling interval triggered a flag. This does not detect all interference. We retained all excluded attempts. Darwin reports peak resident set size (RSS) in bytes. We divided the larger worker and parent wait4 high-water mark by $2^{30}$. We report individual observations without inferential speed comparisons.

For the exploratory real-data check, we verified local input digests and sampled 125,000 cells without replacement per breast section from Xenium and Xenium MT [14]. We intersected gene names and translated one coordinate frame beyond the section diameters. We fitted RNA alone through fit_anndata with section as the two-level reference. The decision required finite arrays, full coverage, nonzero technical contrast and maximum absolute technical mean below $10^{-5}$. Section effects may contain biological differences. After observing the loss, we instrumented the optimizer to record cell-weighted batch means for reconstruction, weighted Kullback–Leibler divergence and alignment. We retained the original settings and reported final epoch.

For the protein analysis, we retained the 500 most abundant non-ERCC RNA genes per section across 9,177 spots. We trained on all RNA and withheld proteins entirely from the representation. We fitted ridge on training-fold standardized predictors with penalty 0.05 times training size, predicting log-transformed protein counts per 10,000. Comparators used 16 RNA principal components or coordinates and log RNA depth. Five-fold spatial holdouts used the same buffers as the RNA benchmark. We centred predictions and observations within 10 by 10 tiles and averaged channel correlations, assigning zero to constant vectors. The descriptive threshold used 199 shuffles of intact protein vectors within five-by-five subtiles. We required positive correlation above the empirical 95th percentile in every section. With a single reference level the centring residual is zero by construction.

### Linear certificate and measured transfer

For a linear reconstruction $L$, measurements $y=Ax+e$, and a target $Tx+d$, the triangle inequality bounds reconstruction error by
$$
\|LA-T\|R+\|L\|\epsilon+\eta
$$
when $\|x\|\leq R$, $\|e\|\leq\epsilon$ and $\|d\|\leq\eta$. The first term measures unresolved structure, the second noise amplification and the third target drift. We also minimized the residual on observed source labels over the radius-constrained coefficient ball. A minimum above budget rules out the stipulated model for that source. Passing both tests still leaves the target drift assumption unobserved.

The unregistered test paired nine coarse sources with 15 fine outputs by tissue. We withheld 48 genes at each of five shared widths (16 to 256 by doubling) and five seeds. The design combined an intercept, overlap scores and locally filtered scores with sample-size normalization. We used a 2.5% singular-value cutoff, unit radius, noise 0.05, zero drift and tolerance 0.25. We averaged seeds, assays within specimens and finally specimens. We used 20,000 cluster resamples and exact paired sign flips with Holm adjustment for two comparators and four endpoints.

For registered coarsening, we removed query-intersecting blocks and buffered neighbouring sites before generating coarse observations. We thinned aggregate counts and split 200 source-selected genes into 40 or 80 visible genes and 160 or 120 hidden ones. Two bin sizes, three tissues, two widths, five spatial folds and three seeds gave 180 designs and 720 evaluations. Controls used coarse spatial interpolation, nonspatial ridge and the original neural decoder. Both neural fields used 60 full-batch AdamW epochs. The GF bridge learns parent means and child contrasts on training data. Replacing hidden query targets with extreme values and independently refitting left predictions unchanged in all 180 designs. We averaged seeds and widths within fold before 20,000 paired resamples and exact two-sided signed-rank tests. Three contrasts per endpoint and group formed a Holm family. The 36 width-specific spatial contrasts formed a separate family. The protocol and results entered the repository together. The record cannot establish independent prospective registration.

### Tissue-site and external analyses

We fitted each section independently at three seeds, reserving 100 genes for tile-held-out assessment. We excluded all 18 initial optimization pilot fits, including successes. Repeating the 75 stabilized GF fits gave identical saved arrays. For downstream analysis we pooled local patches, formed six states and used patient–site means. Each held-patient analysis refitted filtering, centres and direction without that patient. Exact randomization swapped sites in four paired patients and reassigned unpaired patients at fixed group sizes (3,360 allocations). The two-sided AUC statistic measured distance from 0.5. We adjusted across six methods.

The lung-minus-primary state composition contrast weighted the six standardized centres. Each score used the twelve strongest positive and twelve strongest negative genes with equal total absolute weight per arm. We froze the six representation scores and two controls before external access. We standardized genes within each cohort and preserved the score direction. The primary analysis used a continuous univariate Cox model in TARGET-OS with Efron ties, two-sided Wald tests and 95% Wald intervals. We used the source-defined five-year metastasis groups in GSE21257, two-sided Mann–Whitney tests and DeLong intervals. Fourteen of 34 cases already had metastasis at diagnosis. The cohort was selected by outcome.

The specified Xena requests returned HTTP 403. The planned GDC fallback yielded 88 STAR files with matching sizes and MD5 digests. Two cases lacked survival outcomes. We followed the GDC time hierarchy despite differences from the supplement in three of 85 comparable cases. A GEO annotation-only request returned HTTP 404. The original GPL10295 table covered all 48,701 probes. Secondary endpoints, clinical adjustments, matched random signatures and graph sensitivity are reported in the [complete clinical analysis](../results/m6/REPORT.md).

### Data and code availability

Public accessions include [GSE263333](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263333), [GSE293065](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE293065), [TARGET-OS](https://gdc.cancer.gov/content/target-os-publications-summary) and [GSE21257](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE21257). The [assay manifest](../results/m5/input_manifest.json) links the [Visium](https://doi.org/10.5281/zenodo.17999961), [Xenium](https://doi.org/10.5281/zenodo.17986017) and [Xenium MT](https://doi.org/10.5281/zenodo.18000256) sources. See the [paired study protocol](../M2_PROTOCOL.md) for prepared-input requirements. The [release repository](https://github.com/uskutsav-cpu/SMFVI/tree/v1.0.0-rc1) contains source code, theorem files, aggregate outputs and the [figure map](FIGURE_MAP.md). Full refits require external files and model environments. No new patient-level data are distributed by the release checks.

### Research and writing disclosures

This study reanalyses public data. The authors must confirm local ethics requirements, source permissions, author contributions, funding and competing interests before submission. OpenAI Codex assisted with the release code, computation checks, evidence summaries, numerical plotting scripts, literature lookup and manuscript drafting. Plots derive from arrays and mathematical functions. Authors must verify every claim, reference and figure and complete the disclosure for any earlier tool use.

## References

1. Liu, Y. et al. [High-spatial-resolution multi-omics sequencing via deterministic barcoding in tissue](https://doi.org/10.1016/j.cell.2020.10.026). *Cell* **183**, 1665–1681.e18 (2020).
2. Liu, Y. et al. [High-plex protein and whole transcriptome co-mapping at cellular resolution with spatial CITE-seq](https://doi.org/10.1038/s41587-023-01676-0). *Nature Biotechnology* **41**, 1405–1409 (2023).
3. Guo, P. et al. [Multiplexed spatial mapping of chromatin features, transcriptome and proteins in tissues](https://doi.org/10.1038/s41592-024-02576-0). *Nature Methods* **22**, 520–529 (2025).
4. Locatello, F. et al. [Challenging common assumptions in the unsupervised learning of disentangled representations](https://proceedings.mlr.press/v97/locatello19a.html). *PMLR* **97**, 4114–4124 (2019).
5. Khemakhem, I., Kingma, D. P., Monti, R. P. & Hyvärinen, A. [Variational autoencoders and nonlinear ICA](https://proceedings.mlr.press/v108/khemakhem20a.html). *PMLR* **108**, 2207–2217 (2020).
6. Lopez, R. et al. [Deep generative modeling for single-cell transcriptomics](https://doi.org/10.1038/s41592-018-0229-2). *Nature Methods* **15**, 1053–1058 (2018).
7. Gayoso, A. et al. [Joint probabilistic modeling of single-cell multi-omic data with totalVI](https://doi.org/10.1038/s41592-020-01050-x). *Nature Methods* **18**, 272–282 (2021).
8. Ashuach, T. et al. [MultiVI, deep generative model for the integration of multimodal data](https://doi.org/10.1038/s41592-023-01909-9). *Nature Methods* **20**, 1222–1231 (2023).
9. Velten, B. et al. [Identifying temporal and spatial patterns of variation from multimodal data using MEFISTO](https://doi.org/10.1038/s41592-021-01343-9). *Nature Methods* **19**, 179–186 (2022).
10. Long, Y. et al. [Deciphering spatial domains from spatial multi-omics with SpatialGlue](https://doi.org/10.1038/s41592-024-02316-4). *Nature Methods* **21**, 1658–1667 (2024).
11. Coleman, K. et al. [Resolving tissue complexity by multimodal spatial omics modeling with MISO](https://doi.org/10.1038/s41592-024-02574-2). *Nature Methods* **22**, 530–538 (2025).
12. Yan, X. et al. [Mosaic integration of spatial multi-omics with SpaMosaic](https://doi.org/10.1038/s41588-026-02573-3). *Nature Genetics* **58**, 1126–1137 (2026).
13. Tejada-Lapuerta, A., Schaar, A. C. et al. [Nicheformer, a foundation model for single-cell and spatial omics](https://doi.org/10.1038/s41592-025-02814-z). *Nature Methods* **22**, 2525–2538 (2025).
14. Cervilla, S. et al. [A technical comparison of spatial transcriptomics platforms across six cancer types](https://doi.org/10.1186/s13059-026-03937-y). *Genome Biology* **27**, 22 (2026).
15. Moquin-Beaudry, G. et al. [Spatial transcriptomic atlas of aggressive osteosarcomas reveals shared immune landscape and targetable surface markers](https://doi.org/10.1038/s41467-026-74603-x). *Nature Communications* (2026).
16. Buddingh, E. P. et al. [Tumor-infiltrating macrophages are associated with metastasis suppression in high-grade osteosarcoma](https://doi.org/10.1158/1078-0432.CCR-10-2047). *Clinical Cancer Research* **17**, 2110–2119 (2011).
17. Hammond, D. K., Vandergheynst, P. & Gribonval, R. [Wavelets on graphs via spectral graph theory](https://doi.org/10.1016/j.acha.2010.04.005). *Applied and Computational Harmonic Analysis* **30**, 129–150 (2011).
18. Gretton, A., Bousquet, O., Smola, A. & Schölkopf, B. [Measuring statistical dependence with Hilbert-Schmidt norms](https://doi.org/10.1007/11564089_7). *Algorithmic Learning Theory*, 63–77 (2005).
19. Rahimi, A. & Recht, B. [Random features for large-scale kernel machines](https://proceedings.neurips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf). *Advances in Neural Information Processing Systems* **20** (2007).
