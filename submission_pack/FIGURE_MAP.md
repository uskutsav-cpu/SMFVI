# Figure map and legends

Manuscript IDs refer to the files below. Repository labels identify the original experiments. Use the first column for manuscript callouts. The [combined explorer](../results/SMFVI_GF_Explorer.html) runs locally after download. Its navigation uses repository numbers.

## Main figures

| ID and upload file | Sources | Explorer |
|---|---|---|
| [Fig. 1 · Gauge](figures/main_01_gauge.pdf) | Analytic example, [M1 simulation](../results/m1/two_regime_confounding_all_runs.csv), [M3 ledger](../results/release_evidence.json), [biological truth](../results/m3/m3_cohort4_groundtruth_gauge_all_runs.csv) | [6](../results/SMFVI_GF_Explorer.html#tab7) and [7](../results/SMFVI_GF_Explorer.html#tab8) |
| [Fig. 2 · Prediction](figures/main_02_prediction.pdf) | [Section contrasts](../results/m4a/paired_tests.csv), [M4a sections](../results/m4a/paired_sections.csv), [M2 sections](../results/m2/paired_sections.csv), [integration](../results/m4a/integration_summary.csv), [controls](../results/m4a/integration_controls.csv) | [M2](../results/SMFVI_GF_Explorer.html#tab9) and [10](../results/SMFVI_GF_Explorer.html#tabM4a) |
| [Fig. 3 · Atlas](figures/main_03_atlas.pdf) | Repository [11](../results/figures/fig11_m4b_atlas_scaling.pdf), [pilot](../results/m4b_gf_replay.json), [guarded](../results/m4b_atlas_scaling_stats.json), [replay](../results/m4b_retime/m4b_atlas_scaling_stats.json), [RNA](../results/real_gate/xenium.json), [protein](../results/real_gate/protein.json) | [11](../results/SMFVI_GF_Explorer.html#tabM4b) |
| [Fig. 4 · Resolution](figures/main_04_resolution.pdf) | [Synthetic grid](../results/m5/phase_diagram.csv.gz), [designs](../results/m5/designs.csv), [six-specimen statistics](../results/m5/summary.csv) | [8](../results/SMFVI_GF_Explorer.html#tabM5) |
| [Fig. 5 · Registered coarsening](figures/main_05_registered.pdf) | [Paired estimates](../results/m5b_registered_superres_stats.json), [marker arrays](../results/m5b/marker_maps.npz), [source checks](../results/m5b_registered_vs_unregistered_certificate.csv) | [8b](../results/SMFVI_GF_Explorer.html#tabM5b) |
| [Fig. 6 · Transfer](figures/main_06_transfer.pdf) | [Graph sensitivity](../results/m6/graph_sensitivity.csv), [Cox models](../results/m6/cox.csv), [metastasis](../results/m6/metastasis.csv) | [9](../results/SMFVI_GF_Explorer.html#tabM6) |

### Figure 1 | Centring identifies the reference mean

**a**, Analytic example with two equally weighted conditions. The observed curves are 0.82 sin(2πz) ± 0.42. Adding 0.55 + 0.4z to the mean and subtracting it from each residual leaves both curves fixed. **b**, GF minus ridge biological RMSE. Points are matched fits, jittered horizontally, and bars are means. Negative values favour GF. **c**, Mean raw and projected perturbation gaps for 258 runs of nine external variants. The dashed line marks the unmultiplied budget. The two searches constrain different observational supports. **d**, Mean biological error per simulated fit, 54 per regime. Points above equality have larger error after projection.

### Figure 2 | Performance depends on the target

**a–d**, Section means and 95% paired percentile intervals from 10,000 resamples of 12 equally weighted sections. Positive values favour GF. The error axis is logarithmic, and its subtraction order is reversed. All 20 exact sign-flip comparisons had Holm P = 0.00977. **e**, Mean retention across five seeds relative to unintegrated principal components. The original C1 latent and companion readout share the same encoder. **f**, Each thin trace represents one section. The heavy line shows the mean distance between one-dimensional persistence diagrams. Lower is better. The Laplacian weight was 0.02.

### Figure 3 | Scale, resource limits and orthogonal alignment

**a,b**, Each point represents one training run. Both early GF series were flagged. Replay selection uses workload flags, independent of time. Spot counts use logarithmic axes, as does wall time. **c**, Completed cells report seconds. G denotes an allocation guard, P host pressure and T the external 180 s process deadline. The two matrices have different load histories. No stopped cell is a completed timing. **d**, The real Xenium fit met centring and coverage checks despite a large rise in training loss. The previous pressure stop is retained. **e**, All proteins were withheld from representation fitting. Points show mean correlations after tile centring across 282 channels. Vertical ticks mark the 95th percentile of 199 local shuffles. Positions and log RNA depth supply the spatial control.

### Figure 4 | Rank and source feasibility answer different questions

**a**, Rank after adding measurement rows to a block mean in a 16-mode example. Independent rows reach full rank at 15, duplicates at 29, and a blind design omits a mode. **b**, Each point is the minimum required source noise over 48 genes in one design. Horizontal bars are minima across 75 designs per width. All exceed 0.05. **c**, Gene-wise spatial correlations averaged over six specimens by shared width. TSVD denotes the truncated singular-value predictor. **d**, Equal-specimen means with 95% percentile intervals at width 256 from 20,000 cluster draws. No primary comparison survived Holm correction.

### Figure 5 | A registered grid does not ensure recovery

**a**, Means over three seeds, two panel widths and five spatial folds. Shading highlights spleen. **b**, GF minus each comparator with 95% paired bootstrap intervals across folds. These intervals are descriptive. All 18 signed-rank contrasts gave adjusted P = 0.1875 in families of three. **c**, One held-out marker per tissue at seed 101, twofold binning and 80 shared genes. All folds are combined. Values are clipped to ±1.5 standard deviations for display only. Gray denotes absent locations. Scale bars represent 250 µm. Prediction stripes may reflect the assay grid.

### Figure 6 | Graph-sensitive site AUC and null survival associations

**a**, Leave-one-patient-out AUC with the earlier and canonical degree rules, 18 patient–site units across 14 patients. **b**, Agreement between the corresponding six-state partitions across 25 sections. **c**, Univariate hazard ratios per score standard deviation and 95% Wald intervals on a logarithmic scale. TARGET-OS had 29 deaths in 86 patients and GSE21257 had 23 in 53. **d**, Fixed-direction five-year metastasis AUC with 95% DeLong intervals. Fourteen cases had metastasis at presentation. Shading marks GF, and dashed lines denote the null.

## Extended Data

Use these existing PDFs once each. Visible M2 labels and repository numbers are source identifiers. The review archive provides copies under the upload names below.

| ID and upload name | Original and caption |
|---|---|
| Extended Data Fig. 1 · ED01.pdf | [M2A](../results/figures/m2_reconstruction.pdf) · Section-level masked RNA reconstruction, paired effects and uncertainty in the 12-section primary set. |
| Extended Data Fig. 2 · ED02.pdf | [M2B](../results/figures/m2_marker_maps.pdf) · Measured and predicted spatial RNA for selected E13 embryo markers on held-out positions. |
| Extended Data Fig. 3 · ED03.pdf | [M2C](../results/figures/m2_integration.pdf) · Biological structure and batch mixing in fully observed integration cohorts. The later companion readout is a separate analysis. |
| Extended Data Fig. 4 · ED04.pdf | [M2D](../results/figures/m2_patients.pdf) · Within-section spatial holdouts across patient groups. These tests differ from the held-patient tissue-site task. |
| Extended Data Fig. 5 · ED05.pdf | [M4a, repository 10](../results/figures/fig10_m4a_sparse_scaling.pdf) · Graph construction, sparse diffusion, storage, convergence and cross-organ retention. Timings exclude end-to-end training. |
| Extended Data Fig. 6 · ED06.pdf | [M4b guarded series](../figures/fig_m4b_atlas_scaling.pdf) · Original guarded synthetic benchmark with time, RSS and censored trials. All four GF cells were contended. |

Repository Figures [1](../results/figures/fig1_unified_framework.pdf), [2](../results/figures/fig2_gauge_identifiability.pdf), [3](../results/figures/fig3_feature_topology_trajectory.pdf), [4](../results/figures/fig4_patient_scaling_inversion.pdf) and [5](../results/figures/fig5_real_multiomics_benchmarks.pdf) are historical context only. Repository 6 and 7 supply background for main 1. Repository 8, 8b and 9 remain immutable sources for main 4, 5 and 6. Repository 10 belongs to M4a and 11 to M4b. The original pilot and guarded files remain historical records.
