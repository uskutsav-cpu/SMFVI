# Reporting notes for the corresponding author

## Submission status

The [Article draft](MANUSCRIPT_DRAFT.md), [cover letter](COVER_LETTER.md), [figure map](FIGURE_MAP.md), [journal routing](JOURNAL_ROUTING_MATRIX.md) and [preprint checklist](BIOXRV_CHECKLIST.md) form an author-review package. No external scientific submission is implied. The earliest blueprint is historical. Use the draft and [provenance guide](../PROVENANCE_AND_LIMITATIONS.md) for current claims.

## Claims and independent units

| Analysis | Unit and selection | Interpretation |
|---|---|---|
| Formal results | 22 gauge and 21 resolution declarations in two Lean files | Conditional on the reference support, algebra and measurement class. No separate PhaseTransition.lean. |
| Simulation | 45 paired fits per mechanism across three worlds | Seeds share data. GF trails ridge in the linear setting. |
| Official comparison | 12 primary sections after excluding two development tissues | Match seeds and folds before aggregation. Distinguish the 123 defined MEFISTO correlation pairs from 124 other matched pairs. The 20 adjusted tests reuse the same sections. |
| External probes | 258 external runs and 18 local controls in the historical 276 | Projected gap at most 0.015 in every row, nine increases. Different constraints. Finite search yields a lower bound. |
| Integration | Four human organs and five seeds | Companion readout developed after marker loss. Protein PCA also passes. Less batch mixing. |
| Scaling | Single machine, one selected observation per method and size | Guarded versus replay timings are descriptive. Archive excluded attempts, preflight limits, pressure stops, timeouts and load. Never impute missing runtimes. |
| Real data | Two Xenium sections and four paired RNA/protein sections | Exploratory reuse of measured data. Large final Xenium training loss invalidates any convergence claim. GF loses to both controls on spleen and tonsil. No H&E registration. |
| Transfer | Six unregistered specimens, then three artificially coarsened tissues | Zero source-feasible pairs among 18,000 and 25,200 respectively. Operator-only tests are conditional. No effect of registration can be inferred across different tissues and panels. |
| Registered tests | Five paired folds, three contrasts per endpoint and group | Original wins spatial r in all six rows. GF loses to ridge in spleen. All 18 pooled-width spatial tests give Holm P = 0.1875. The separate family of 36 has adjusted P = 1. |
| Clinical discovery | 25 sections, 18 patients, 14 in site analysis | Graph-sensitive site AUC 0.9375, Holm P = 0.0179. Earlier rule 0.8125. Retain 18 set-aside pilot runs and all alternative analyses. |
| External outcomes | 86 TARGET-OS and 53 GSE21257 patients | GF HR 1.17, P = 0.395 and HR 0.96, P = 0.870. AUC 0.433 versus 0.704 for proliferation. Outcome selection and metastases at presentation limit inference. |

## Chronology and reproducibility

- The [M5b plan](../M5B_PROTOCOL.md) and results first appear together. Poisoned-label checks support masking. They do not establish preregistration. The [clinical plan](../M6_PROTOCOL.md) and eight signed scores were committed at [55c2f39](https://github.com/uskutsav-cpu/SMFVI/commit/55c2f396663a4775958309fb1d97ec4212200434) before external access, following graph exploration. The separate [release protocol](../docs/RELEASE_PROTOCOL.md) defines the two exploratory checks. The loss audit was motivated by the result.
- Retain [Xena and GPL10295 fallback details](../results/m6/CLINICAL_SOURCES.md), including HTTP 403 and 404, GDC STAR file checks, two exclusions and three discordant survival times. The [M6 reproduction instructions](../M6_REPRODUCE.md) distinguish replay from raw reanalysis.
- For release checks follow the [README](../README.md). The [evidence ledger](../results/release_evidence.json) hashes inputs. The [source scripts](../scripts/submission_figures.py) plot observed arrays and labelled analytic functions. Stratified landmarks approximate topology. The full M2 cache, native atlas inputs and clinical downloads are external dependencies.
- Preserve individual statistical families and exact tests. These are existing datasets without a newly powered trial. No clinical intervention, treatment randomization or experimental blinding was performed by this release. Masking hidden labels is a computational control.

## Required author review

1. Confirm who qualifies for authorship and obtain all authors' approval. Complete names, addresses, corresponding author, ORCIDs, contributions, acknowledgements, funding and competing interests. The Git identity is not a correspondence address.
2. Check consent and original approvals for every cohort, local secondary-use review or exemption, data licences, patient privacy and attribution. Report any missing demographic and sex metadata and how the original studies assigned labels. Avoid unsupported declarations of exemption.
3. Verify prior dissemination, related submissions and rights to all reused materials. Follow the [preprint checklist](BIOXRV_CHECKLIST.md). Complete any requested journal reporting summary and code checklist.
4. Review the [publisher's AI guidance](https://group.springernature.com/gp/group/guidance-for-researchers-on-use-of-ai-in-publishing/27826144). Confirm the assistance statement in Methods, check citations, inspect plots against source data and declare any additional use. Humans are accountable for the paper.
5. Verify the public tag from a clean checkout, archive the software with a persistent identifier if required and supply access instructions for any nonredistributable inputs under the [code policy](https://www.springernature.com/gp/open-science/code-policy). Replace review notes before transmission. No repository commit is evidence of journal approval.
