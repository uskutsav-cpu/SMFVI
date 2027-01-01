# Cover letter

*Draft for author approval before transmission*

Dear Editors of Nature Machine Intelligence,

Please consider our Article, “Gauge fixing separates decoder identifiability from biological recovery in spatial multi-omics”.

Two spatial models can agree on every measured input and still yield incompatible answers to the question of what expression would look like without a technical effect. We show how to specify a reference that makes a decoder's answer reproducible and how to detect a separate failure when the requested fine field is unsupported by the measurements. These questions arise whenever a learned representation is interpreted through a conditional readout.

The manuscript links 43 machine-checked results to simulation, paired tissue experiments and a single-CPU scaling audit. A key observation is that a smaller perturbation gap can coincide with a larger error against known biological truth. In registered coarsening, none of 25,200 gene–design pairs met the assumed source noise budget. Original SMFVI exceeded the gauge-fixed model in spatial correlation in all six tissue-by-scale comparisons. The accompanying software exposes the reference and the tests needed to examine such failures.

An osteosarcoma example illustrates the limits of transfer. A graph-sensitive site classifier reached a held-patient AUC of 0.9375. The score locked before external access showed no survival association in TARGET-OS or GSE21257. We make no clinical recommendation. We also report an unstable training objective in a large real RNA fit despite satisfactory numerical centring.

We believe the distinction between identifiability of an output, adequacy of the measurements and predictive utility will interest readers working on representation learning and scientific machine learning. Reviewers can inspect the [code, formal sources and aggregate data](https://github.com/uskutsav-cpu/SMFVI/tree/v1.0.0-rc1) and the [figure sources](FIGURE_MAP.md).

Sincerely,

Utsav Sunil Kumar

*Before sending, insert the confirmed corresponding author and institutional contact. Add the verified authorship, exclusivity, competing-interest, related-work and preprint declarations. See [reporting notes](REPORTING_NOTES.md).*
