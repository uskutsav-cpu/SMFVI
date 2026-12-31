#!/usr/bin/env python3
"""Render the M6 estimate appendix directly from the aggregate tables."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json

from smfvi_ft.m6.common import METHODS, PROVENANCE, RESULT, check, records, sha
from smfvi_ft.m6.lock import NAMES, read_lock

GF = "SMFVI_GF"
COHORTS = ("TARGET-OS", "GSE21257")
MODELS = {
    "univariate": "Score alone",
    "age_sex": "Age + sex",
    "clinical": "Age + sex + metastasis",
    "clinical_site": "Age + sex + metastasis + site",
    "huvos": "Age + sex + Huvos",
    "proliferation": "Proliferation",
}


def label(k):
    return "SMFVI-GF" if k == GF else k


def col(v, digits=3, *, sign=False):
    if v in (None, ""):
        return "—"
    return format(float(v), ("+" if sign else "") + f".{digits}f")


def prob(v):
    if v in (None, ""):
        return "—"
    x = float(v)
    return f"{x:.2e}" if x < .001 else f"{x:.4f}"


def interval(r, key, lower=None, upper=None, digits=3, sign=False):
    if r.get(key) in (None, ""):
        return "—"
    pair = [col(r[k], digits, sign=sign) for k in (lower or key+"_lo", upper or key+"_hi")]
    return f"{col(r[key], digits, sign=sign)} [{pair[0]}, {pair[1]}]"


def percent(v):
    return f"{float(v):.1%}"


def markdown(head, rows, text_columns=1):
    def line(items):
        check(len(items) == len(head), "uneven table")
        return "| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in items) + " |"
    return "\n".join([line(head), line(["---"]*text_columns + ["---:"]*(len(head)-text_columns)),
                      *[line(v) for v in rows]])


def select(table, **keys):
    return [r for r in table if all(r[k] == str(v) for k, v in keys.items())]


def single(table, **keys):
    values = select(table, **keys)
    check(len(values) == 1, f"non-unique selection {keys}")
    return values[0]


def spatial(data):
    out = [
        "## GSE293065 spatial recovery",
        "The unit of inference is a patient. Each section contributes its mean over runs. Section means "
        "are averaged within each patient. The reference is SMFVI-GF (GF). W/T/L counts its higher, "
        "tied and lower patient correlations. Differences use paired patient resampling for the "
        "intervals and an exact sign-flip test for P. Ties allow absolute differences up to 10⁻¹².",
    ]
    summary = data["readout_summary"]
    rows, diagnostics = [], []
    for r in summary:
        m = r["model"]
        wins = "/".join(r[k] for k in ("gf_wins", "ties", "gf_losses"))
        rows.append([label(m), interval(r, "pearson", digits=4), "Reference" if m == GF else
                     interval(r,"gf_minus_model","delta_lo","delta_hi",4,True),
                     "—" if m == GF else wins, prob(r["exact_p"]), prob(r["holm_p"])])
        diagnostics.append([label(m), col(r["relative_rmse"]), col(r["moran_mae"]),
                            col(r["depth_hsic"]), percent(r["adjacency_agreement"]), percent(r["coverage"]),
                            col(r["h0_bottleneck"]), col(r["h1_bottleneck"]), col(r["seed_ari"])])
    out.append(markdown(["Method", "Pearson r [95% CI]", "GF − method [95% CI]", "W/T/L",
                         "Exact P", "Holm P"], rows))
    out.append("Relative RMSE uses the training-fold mean as reference. Moran error is the mean absolute "
               "difference in gene-wise spatial autocorrelation. Depth HSIC measures dependence on the "
               "library proxy. Neighbor agreement and area coverage describe the local partitions. "
               "H₀ and H₁ are bottleneck distances between the withheld and predicted expression maps "
               "on the same landmarks of the largest physical component. Seed ARI is pairwise adjusted "
               "Rand agreement between partitions from different runs. PCA is deterministic.")
    out.append(markdown(["Method", "Relative RMSE", "Moran error", "Depth HSIC", "Agreement", "Coverage",
                         "H₀", "H₁", "Seed ARI"], diagnostics))
    out.append("[Per-run denominators](readout_runs.csv) · [Section diagnostics](spatial_sections.csv) · "
               "[Patient scores](readout_patients.csv) · [Summary](readout_summary.csv)")
    out.extend(["## Site contrast",
                "The full randomization distribution has 3,360 assignments. The maximum absolute change "
                "controls over six states within each method. Holm columns separately cover the six "
                "method-level maxima and the six leave-one-patient-out (LOPO) AUC tests."])
    rows = []
    for m in METHODS:
        r = single(data["site_tests"], method=m)
        states = select(data["state_contrasts"], method=m)
        high = max(states, key=lambda z: abs(float(z["difference"])))
        rows.append([label(m), "S"+high["state"], col(100*float(high["difference"]),1,sign=True),
                     prob(r["maxT_p"]), prob(r["maxT_holm"]), col(r["lopo_auc"],4),
                     prob(r["lopo_p"]), prob(r["lopo_holm"])])
    out.append(markdown(["Method", "Largest shift", "Δ, pp", "Max P", "Max Holm P", "LOPO AUC",
                         "AUC P", "AUC Holm P"], rows))
    out.append("S1–S6 are method-specific. Values are mean fractions of all eligible spots, including "
               "unclassified spots in the denominator. Parentheses count patients with a nonzero "
               "fraction, among eight primary and ten pulmonary patient-site observations. Δ is lung "
               "minus primary in percentage points. The last column gives the five highest standardized "
               "center coordinates. These labels do not establish cell types.")
    rows = []
    for r in data["state_contrasts"]:
        s = single(data["state_support"], method=r["method"], state=r["state"])
        rows.append([label(r["method"])+" S"+r["state"],
                     percent(r["primary"])+" ("+s["primary_present"]+")",
                     percent(r["lung"])+" ("+s["lung_present"]+")", col(100*float(r["difference"]),1,sign=True),
                     prob(r["exact_p"]), prob(r["maxT_p"]), r["leading_genes"].replace(" ", ", ")])
    out.append(markdown(["State", "Primary", "Lung", "Δ, pp", "Raw P", "Max P", "Leading genes"], rows))
    out.append("[Section fractions](section_fractions.csv) · [Patient-site scores](patient_site.csv) · "
               "[Paired patient changes and state support](state_support.csv) · [State centers](centers.csv) · "
               "[Patient holdouts](discovery_folds.json) · [Site tests](site_tests.csv)")
    out.extend(["### Sensitivity to the graph correction",
                "Only the canonical graph contributes to external scores. Before the lock, the shared "
                "heat operator changed from clipping node degrees at 10⁻¹² to isolating only degree-zero "
                "nodes. The two versions operate on identical embeddings. Tiny counts spots with degree "
                "strictly positive and at most 10⁻¹². Changed counts sections with different patch assignments. "
                "State ARI compares all spot labels, including unclassified spots, without matching class "
                "numbers. Shared signed genes retain the same direction in both sets of 24 markers."])
    sensitivity = []
    for r in data["graph_sensitivity"]:
        sensitivity.append([label(r["method"]), r["tiny_degree"], r["different_sections"]+"/25",
                            col(r["state_ari"]), r["shared_same_sign"]+"/24",
                            col(r["prior_lopo_auc"],4), prob(r["prior_lopo_p"]), prob(r["prior_lopo_holm"]),
                            col(r["canonical_lopo_auc"],4), prob(r["prior_maxT_p"]),
                            prob(r["prior_maxT_holm"]), prob(r["canonical_maxT_p"])])
    out.append(markdown(["Method", "Tiny", "Changed", "State ARI", "Shared signed genes",
                         "Prior AUC", "Prior AUC P", "Prior AUC Holm P", "Current AUC",
                         "Prior max P", "Prior max Holm P", "Current max P"], sensitivity))
    out.append("[Comparison](graph_sensitivity.csv) · [Section-level changes](graph_sections.csv) · "
               "[Retired discovery-only vectors](retired_graph_weights.json)")
    return out


def weights(data, doc):
    out = ["## Locked weights and assay coverage",
           "Positive loadings increase the score. Negative loadings decrease it. The six spatial scores "
           "and the non-spatial pseudobulk contrast each contain 12 genes per arm with 0.5 absolute "
           "weight per arm. The separate proliferation control assigns +0.125 to each of eight genes. "
           "Fold counts show retention with the original sign when leaving out each of 14 patients. "
           "There was no stability-based reselection."]
    for m in NAMES:
        vec = doc["signatures"][m]["weights"]
        groups = []
        for sign in (1,-1):
            genes = sorted((g for g,v in vec.items() if sign*v>0), key=lambda g:(-abs(vec[g]),g))
            arm = []
            for g in genes:
                count = "—"
                if m in METHODS:
                    s = single(data["marker_stability"], method=m, gene=g)
                    count = s["selection_count"]+"/"+s["folds"]
                arm.append([g, col(vec[g],5,sign=True), count])
            groups.append(arm)
        if groups[1]:
            rows = [a+b for a,b in zip(*groups, strict=True)]
            out.extend(["### "+label(m), markdown(["Positive", "Weight", "Folds", "Negative", "Weight", "Folds"],
                                                  rows)])
        else:
            out.append("### "+label(m))
            out.append(", ".join(sorted(vec))+".")
    out.extend(["### Exact symbol matches",
                "Mass is the sum of absolute weights retained. The least covered arm is reported as a "
                "fraction of its locked gene count. Exact decile is the fraction of all control slots "
                "that matched the requested expression decile."])
    rows = []
    for r in data["coverage"]:
        rows.append([r["cohort"], label(r["signature"]), r["matched"]+"/"+r["locked"], percent(r["mass"]),
                     percent(r["minimum_arm"]), r["universe"], percent(r["fraction_exact_bin"]),
                     r["omitted"].replace(" ", ", ") or "None"])
    out.append(markdown(["Cohort","Score","Matched","Mass","Least covered arm","Pool","Exact decile","Missing"],
                        rows,2))
    out.append("[Full-precision weights and hashes](../m6_locked_signatures.json) · "
               "[Stability](marker_stability.csv) · [Coverage, match quality and seeds](coverage.csv)")
    return out


def survival(data, cohort):
    out = ["## "+cohort+" overall survival",
           "Each row includes the score and the listed adjustment. HR is the mortality hazard ratio "
           "per one cohort standard deviation of the continuous score. C is apparent Harrell "
           "concordance for the fitted model. Fixed C uses the signed score without reorienting it. "
           "PH reports the score-specific and global proportional hazards test P values. Model sizes "
           "reflect complete cases. A dash in the primary Holm column indicates the one primary test."]
    if cohort == "TARGET-OS":
        out.append("Metastasis means presentation at diagnosis. Site distinguishes axial from appendicular tumors.")
    else:
        out.append("Huvos III–IV versus I–II is a separate sensitivity analysis using post-treatment response.")
    rows = []
    for m in NAMES:
        for spec, title in MODELS.items():
            values = select(data["cox"], cohort=cohort, signature=m, model=spec)
            if not values:
                continue
            r, = values
            status = r["status"] if r["status"] != "ok" else r["ph_status"]
            rows.append([label(m), title, r["n"], r["deaths"], interval(r,"hr","lower","upper"),
                         prob(r["p"]), prob(r["holm_p"]), col(r["c_index"]), col(r["fixed_c"]),
                         prob(r["ph_score_p"]), prob(r["ph_global_p"]), status])
    out.append(markdown(["Score", "Adjustment", "N", "Deaths", "HR [95% CI]", "Wald P", "Holm P",
                         "C", "Fixed C", "PH P", "Global PH P", "Status"], rows,2))
    out.extend(["### Fixed Kaplan–Meier groups",
                "Cutpoints are in cohort score SD units. High means strictly above the median. "
                "Tertile ties enter the lower group. Median and omnibus P values use the log-rank "
                "test. Trend is a one-degree-of-freedom ordered log-rank test."])
    rows = []
    for r in select(data["logrank"], cohort=cohort):
        rows.append([label(r["signature"]), r["low_n"]+"/"+r["high_n"], col(r["median"]),
                     prob(r["median_p"]), prob(r["median_holm"]), col(r["third1"])+", "+col(r["third2"]),
                     prob(r["tertile_p"]), prob(r["tertile_holm"]), col(r["trend_z"]),
                     prob(r["trend_p"]), prob(r["trend_holm"])])
    out.append(markdown(["Score", "Low/high", "Median", "Median P", "Holm P", "Tertile cuts",
                         "Omnibus P", "Holm P", "Trend z", "Trend P", "Holm P"], rows))
    out.append("[Cox estimates and standard errors](cox.csv) · [Fixed split statistics](logrank.csv) · "
               "[KM steps, censoring and risk sets](km_curves.csv)")
    return out


def comparisons(data):
    out = ["## GSE21257 five-year metastasis",
           "AUC treats the recorded case as positive and a larger score as higher risk. Intervals use "
           "the DeLong variance. U and the two-sided, tie-corrected Mann–Whitney P value use the "
           "same orientation. The published outcome groups determine the case and control counts."]
    rows = [[label(r["signature"]),r["cases"],r["controls"],interval(r,"auc","lower","upper"),
             col(r["mann_whitney_u"],1),prob(r["p"]),prob(r["holm_p"])] for r in data["metastasis"]]
    out.append(markdown(["Score", "Cases", "Controls", "AUC [95% CI]", "U", "P", "Holm P"], rows))
    out.append("[ROC points](roc.csv) · [Metastasis estimates](metastasis.csv)")
    out.extend(["## Matched random gene sets",
                "Each row compares a score with 1,000 expression-matched draws. For survival the "
                "statistic is the single-score Cox Wald z. The empirical test uses its absolute value. "
                "The AUC test uses absolute distance from 0.5. The null interval contains the central "
                "95% of the statistics in their original direction. P is (extreme + 1)/1,001. "
                "Failed numerical null fits count as extreme."])
    rows = []
    for r in sorted(data["matched_null"], key=lambda v:(COHORTS.index(v["cohort"]), v["endpoint"],
                                                        NAMES.index(v["signature"]))):
        rows.append([r["cohort"], "Wald z" if r["endpoint"] == "OS_Wald_z" else "AUC",
                     label(r["signature"]), col(r["observed"]),
                     interval(r,"null_median","null_lower","null_upper"), r["extreme"], r["failed"],
                     prob(r["empirical_p"]), prob(r["empirical_holm"])])
    out.append(markdown(["Cohort","Test","Score","Observed","Null median [95% range]","Extreme","Failed",
                         "Empirical P","Holm P"], rows,3))
    out.extend(["## Paired discrimination",
                "Reported differences are in C or AUC units. C is fixed-direction Harrell concordance. "
                "Intervals use 2,000 paired patient resamples conditional on the fixed score values. "
                "The AUC resampling preserves case and control counts. These descriptive intervals "
                "are unadjusted for multiple comparisons."])
    rows = []
    for r in data["paired_discrimination"]:
        m = r["signature"]
        rows.append([r["cohort"], "C" if r["endpoint"] == "Harrell_C" else "AUC",
                     label(m), interval(r, "fixed"),
                     "Reference" if m == "Proliferation" else interval(r, "minus_proliferation", sign=True),
                     "Reference" if m == GF else interval(r, "gf_minus_score", sign=True)])
    out.append(markdown(["Cohort","Metric","Score","Estimate [95% CI]","Score − proliferation [95% CI]",
                         "GF − score [95% CI]"], rows,3))
    out.append("[Matched results](matched_null.csv) · [Random draws and statistics](matched_controls.npz) · "
               "[Paired estimates](paired_discrimination.csv) · [Independent checks](validation_checks.json)")
    return out


def material():
    doc = read_lock()
    receipt = json.loads(PROVENANCE.read_text())
    check(receipt["lock_sha256"] == doc["sha256"], "incorrect report lock")
    for name, expected in receipt["analysis_sha256"].items():
        check(sha(RESULT/name) == expected, f"clinical table changed {name}")
    names = ("readout_summary","site_tests","state_contrasts","state_support","marker_stability","graph_sensitivity",
             "cox","logrank","coverage","metastasis","matched_null","paired_discrimination")
    data = {name: records(RESULT/(name+".csv")) for name in names}
    audit = json.loads((RESULT/"validation_checks.json").read_text())
    check(audit["lock_sha256"] == doc["sha256"], "estimates refer to another lock")
    headings = ["# M6 estimate appendix", "[Study findings](REPORT.md) · [Analysis plan](../../M6_PROTOCOL.md) · "
                "[Figure 9](../figures/fig9_m6_osteosarcoma.pdf) · [Reproduction](../../M6_REPRODUCE.md)",
                "The primary hypothesis is the univariate continuous SMFVI-GF survival association in "
                "TARGET-OS. All other clinical tests are secondary. Holm correction is applied separately "
                "within each cohort, endpoint and specification, excluding the primary test. A small "
                "P value for one score alone does not establish a difference from another. The linked "
                "tables preserve full precision."]
    if audit["skipped"]:
        headings.extend(["### Scores below the coverage requirement",
                         markdown(["Cohort","Score","Matched","Retained mass","Missing"],
                                  [[r["cohort"], label(r["signature"]), r["matched"], percent(r["mass"]),
                                    r["omitted"]] for r in audit["skipped"]],2)])
    else:
        headings.append("All eight scores met the coverage requirement in both external cohorts.")
    parts = headings+spatial(data)+weights(data,doc)
    for name in COHORTS:
        parts.extend(survival(data,name))
    return "\n\n".join(parts+comparisons(data))+"\n"


if __name__ == "__main__":
    (RESULT/"ESTIMATES.md").write_text(material())
