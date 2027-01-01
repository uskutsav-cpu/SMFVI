# Editorial Cover Letter — *Nature Machine Intelligence*

**Date:** [Insert submission date]  
**To:** The Editors, *Nature Machine Intelligence*  
**Manuscript Type:** Article  
**Manuscript Title:** *Separating decoder identifiability, measurement recovery and biological transfer in spatial multi-omics*  
**Corresponding Author:** Utsav Sunil Kumar (`[Insert institutional email]`, `[Insert affiliation & address]`, `[Insert ORCID]`)  
**Code & Formal Proofs Archive:** `https://github.com/uskutsav-cpu/SMFVI` (tag `v1.0.0-nmi-submission`; Zenodo archival DOI `[Insert upon tag archival]`)

---

Dear Editors of *Nature Machine Intelligence*,

We submit our Article, *"Separating decoder identifiability, measurement recovery and biological transfer in spatial multi-omics"*, for consideration in *Nature Machine Intelligence*.

Foundation models, deep generative architectures and spatial neural fields are rapidly becoming standard instruments for scientific inference in spatial biology—routinely used to report counterfactual "batch-corrected" expression fields, impute hidden genes onto finer spatial grids, and extract tissue-niche biomarkers intended to stratify clinical outcomes. Yet across the field, these architectures are selected almost exclusively by observational reconstruction on measured spots. Observational accuracy cannot distinguish whether a reported biological field reflects biology or an arbitrary decoder convention, whether fine-scale spatial reconstruction is uniquely supported by the measured panel and source noise, or whether a tissue-state pattern discovered in one spatial atlas transfers to an independent clinical endpoint.

Rather than proposing yet another single-benchmark spatial model, our work establishes a **field-wide, machine-checked three-tier identifiability, certification and audit framework** for scientific machine learning in spatial multi-omics:

1. **Formal Theory Verified in Lean 4.15 (52 Theorems, Zero `sorry`, Standard Axioms Only).** We separate **Tier 1 (Decoder Gauge Identifiability)** via pointwise reference-bank centering (`C2-NL`, 22 verified theorems in `GaugeIdentifiability.lean`), **Tier 2 (Measurement-Operator & Source-Feasibility Identifiability)** via the sharp mode-deficit phase-transition law $m_\star = \max(0, r - c)$ and pre-training source-feasibility bounds (21 verified theorems in `IdentifiabilityResolution.lean`), and **Tier 3 (External & Biological Transfer)** via 9 new formal tier-separation proofs (`HierarchySeparation.lean`) proving mathematically that $\mathrm{Tier\ 1} \not\Rightarrow \text{biological truth}$, $\mathrm{Tier\ 1} \not\Rightarrow \mathrm{Tier\ 2}$, and $\mathrm{Tier\ 1} \wedge \mathrm{Tier\ 2} \not\Rightarrow \mathrm{Tier\ 3}$.
2. **Field-Wide Empirical Audit Across Nine Published Spatial AI Variants & 43,200 Cross-Resolution Pairs.** Using a gauge-fixed sparse neural field (`SMFVI-GF`) as a controlled reference testbed alongside frozen embeddings from `Nicheformer`, `SpaMosaic`, `MEFISTO`, `scVI`, `SpatialGlue` (2M and 3M), `MISO`, `totalVI` and `MultiVI`, we demonstrate empirically that each tier succeeds or fails independently:
   - *Tier 1:* Across 258 external perturbation probes, retraining-free `C2-NL` projection slashes mean perturbation gaps from `0.1193` to `0.0127` RMSE (all 258 $\le 0.015$ budget), yet *increases* biological error under linear confounding (`0.724 -> 0.752` RMSE) while reducing it under multiplicative confounding (`1.033 -> 0.978`).
   - *In-regime testbed & atlas scaling:* `SMFVI-GF` wins 20/20 paired masked-RNA contrasts across 12 primary multi-omics sections (Holm $P = 0.00977$) and scales to 250,000 synthetic spots in `179.32 s` at `1.232 GiB` on a single-threaded 8 GiB Apple M1, while transparently retaining trade-offs (`SpaMosaic` leads fine-band $H_1$ loop distance `6.88` vs. `10.49`; `MEFISTO` edges within-patient tile RMSE `0.3106` vs. `0.3144`).
   - *Tier 2:* Across 18,000 unregistered cross-platform gene–design pairs and 25,200 leakage-verified registered $2\times 2$/$3\times 3$ coarsening pairs, **zero of 43,200** satisfied pre-training source feasibility (even when operators passed rank/conditioning checks), and simple panel ridge (`0.330`) or unanchored `Original SMFVI` led spatial correlation across real tissues.
   - *Tier 3 & strictly separated post-audit root-cause diagnostics:* Two severe real-atlas failure modes were diagnosed post-audit without altering any locked baseline—(i) a scale-unconstrained semi-gradient radial blowup under decoder `LayerNorm` that exploded real 250k-cell Xenium loss from `1.38` to `1,642,688` despite `2.38e-7` `C2-NL` precision (resolved to monotonic `1.32 -> 1.14` convergence by a single scale-normalized anchor + unit-scale prior), and (ii) an $\mathcal{O}(1)$ spectral discontinuity on 34 tiny-degree osteosarcoma spots that dropped 25-section partition ARI to `0.349` and inflated site AUC to `0.9375` (stabilized to ARI `1.000`, post-audit AUC `0.7625` via canonical self-loop Laplacian regularization $L_{\mathrm{reg}}$). Finally, a pre-locked spatial signature (frozen in Git commit `55c2f39` prior to cohort access) showed null bulk survival transfer in TARGET-OS (HR `1.17`, $P = 0.395$) and GSE21257 (HR `0.96`, $P = 0.870$; 5-year metastasis AUC `0.433` vs. proliferation `0.704`).
3. **Immediately Adoptable Open-Source Audit Toolkit (`smfvi_audit`).** Beyond theory and audits, we release an MIT-licensed, model-agnostic Python library and CLI (`smfvi_audit` / `smfvi-gf audit-gauge`, `certify-resolution`, `audit-graph`) runnable in five lines of code on frozen `NumPy`, `PyTorch`, `AnnData` or `SpatialData` embeddings from any spatial model.

We believe this combination of formal machine-checked identifiability theory, comprehensive cross-model auditing, strict pre-locked negative clinical rigor and reusable software sits squarely at the core of *Nature Machine Intelligence*'s mission to set rigorous methodological standards for machine learning in science.

### Editorial Declarations & Transfer Readiness
- **Originality & Preprint Status:** This manuscript is original, has not been published elsewhere, is not under consideration by another journal, and has no archival computer-science conference proceedings overlap. We plan to deposit a preprint on bioRxiv (and optionally arXiv `cs.LG`) in accordance with Nature Portfolio policy.
- **Data, Code & Provenance:** All analyses reuse public de-identified datasets; all source code, 52 Lean 4.15 proofs, SHA-256 frozen manifests (324 locked files), post-audit diagnostics, tutorials and standalone offline explorers are publicly archived under the MIT license.
- **AI-Assistance Disclosure:** In accordance with Springer Nature policy, AI coding and writing assistants were used during software engineering, diagnostic instrumentation and manuscript drafting and are explicitly disclosed in the Methods and `AUTHOR_DECLARATIONS_AND_AI_DISCLOSURE.md`; no AI system is listed as an author, and human authors verify and take full responsibility for all proofs, analyses, figures and references.
- **Transfer Readiness:** Should the editors determine that the manuscript aligns better with a sister Nature Portfolio journal, we are ready for direct editorial transfer to ***Nature Computational Science***.

### Suggested Referees (Author to Confirm / Refine Before Submission)
1. **Identifiability & Representation Learning in Single-Cell/Spatial AI:** `[Insert 1–2 experts in nonlinear ICA / causal representation learning / scVI-family probabilistic modeling]`
2. **Spatial Multi-Omics Foundation Models & Benchmarking:** `[Insert 1–2 experts in spatial foundation models / multi-omic spatial benchmarking]`
3. **Formal Verification / Trustworthy Scientific Machine Learning:** `[Insert 1–2 experts in certified ML / formal verification / inverse problems in biomedical imaging or omics]`

### Excluded Referees
- `[None / insert any conflicted reviewers prior to portal upload]`

Thank you for your time and consideration.

Sincerely,

**Utsav Sunil Kumar** *(and any additional confirmed co-authors prior to submission)*  
`[Affiliation & institutional email placeholder]`
