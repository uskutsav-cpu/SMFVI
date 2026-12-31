"""Scoring only. Reads frozen predictions, never trains an encoder.

The 14-section result is a macro-average of the matched Phase 4 rows within
each section. A balanced five-fold, seed-17 sensitivity is reported separately.
The inferential units are sections and patients, never individual spots or seeds.
"""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from smfvi_ft.metrics import (batch_moran_i, paired_t_ci, safe_pearson,
                              spatial_moran_i, within_gene_spatial_r)
from smfvi_ft.spatial_topology import (compare_coupled_topology,
                                       scale_resolved_spectral_fidelity)
from .protocol import CITE, DBIT, DEV, MUX, PAIRED, ROOT, SEEDS, require, schedule, standardize

PHASE4 = ROOT / "results/phase4"
M1 = ROOT / "results/m1"
GF = "SMFVI_GF"
ORIGINAL = "Original_SMFVI"
RIDGE = "Ridge_Spatial_Paired"
PATIENT_GF = "SMFVI_GF_Expanded_MultiPlat_48"
JOINT_GF = "SMFVI_GF_C1_Guardrailed"
REFS = (GF, ORIGINAL, RIDGE)
MAIN = ["rmse", "gene_r", "local_within_tile_r", "fine_gene_r"]
PH = ["fine_h0_w1", "fine_h1_w1", "fine_ds_mae"]
CORRELATIONS = MAIN[1:] + ["coarse_gene_r"]
METRICS = MAIN + ["coarse_gene_r", "fine_energy_ratio", "coarse_energy_ratio"] + PH
PATIENT_METRICS = ["rmse", "gene_pearson_macro", "flattened_pearson", "var_ratio",
                   "moran_truth", "moran_pred", "moran_abs_error", "spatial_preservation"]
JOINT_METRICS = ["bio_score", "batch_score", "scib_total", "asw_bio", "ari", "nmi", "clisi",
                 "asw_batch", "ilisi", "pcr_batch", "bio_retention", "bio_delta_vs_uninteg",
                 "organ_marker_r2", "organ_marker_r2_retention", "organ_asw", "organ_knn_purity"]
SCOPES = {
    "untouched_12_all": PAIRED[2:], "touched_2_dev": DEV, "full_14_all": PAIRED,
    "untouched_8_highplex": CITE[2:] + (MUX,), "untouched_4_dbit": DBIT,
    "untouched_11_protein": CITE[2:] + DBIT, "all_13_protein": CITE + DBIT,
    "mux_only": (MUX,),
}
# Routing is set by assay, never by outcome. Retain the actual model in every raw row.
FAMILIES = {
    "SpatialGlue": "SpatialGlue / 3M", "SpatialGlue_3M": "SpatialGlue / 3M",
    "totalVI": "totalVI / MultiVI", "MultiVI": "totalVI / MultiVI",
}
EXTERNAL = ("SpaMosaic", "SpatialGlue / 3M", "MISO", "totalVI / MultiVI", "MEFISTO")


def use_topology(name, fold, seed):
    return (name == MUX or fold == 0) and seed in SEEDS[:3]


def paired_references():
    a = pd.read_csv(PHASE4 / "real_multiomics/real_13sections_all_runs.csv")
    b = pd.read_csv(PHASE4 / "gse263333/gse263333_all_runs.csv")
    b["study"], b["tissue"] = "Spatial-Mux-seq", MUX
    both = pd.concat([a, b], ignore_index=True)
    columns = ["tissue", "fold", "seed"]
    refs = both.loc[both.model.isin(REFS), ["study"] + columns + ["model"] + METRICS].copy()
    expected = {(t, f, s) for t in PAIRED for f in range(5) for s in schedule(t, f)}
    for m in REFS:
        frame = refs.loc[refs.model == m]
        require(set(map(tuple, frame[columns].to_numpy())) == expected and len(frame) == 142,
                f"cached Phase 4 coverage changed for {m}")
    # The deterministic ridge was evaluated for topology on additional keys.
    # Restrict those cells to the GF mask, using the same keys for every comparator.
    keep = np.array([use_topology(*r) for r in refs[columns].itertuples(index=False, name=None)])
    require(refs.loc[keep, PH].notna().all().all(), "cached topology missing")
    require(np.array_equal(refs.loc[refs.model == GF, "fine_h1_w1"].notna(),
                           keep[refs.model == GF]), "GF topology mask changed")
    refs.loc[~keep, PH] = np.nan
    refs["source"] = "Phase 4 cache"
    return refs


def paired_basis(x):
    """Phase 4 standardized RNA PCA fitted solely on this training fold."""
    y, mu, sd = standardize(x.target, x.n)
    return mu, sd, np.linalg.svd(y, full_matrices=False)[2][:16].T


def score_paired(e, pred, basis, *, mux, topology):
    """Reproduce Phase 4's fixed endpoint settings without a parameter sweep."""
    t = e["truth"].astype(np.float64)
    p = pred.astype(np.float64)
    require(t.shape == p.shape and np.isfinite(p).all(), "paired prediction shape or value")
    xy, tiles = e["xy"], e["tiles"]
    te, pe = t.copy(), p.copy()
    for tile in np.unique(tiles):
        idx = tiles == tile
        if idx.sum() > 2:
            te[idx] -= te[idx].mean(axis=0, keepdims=True)
            pe[idx] -= pe[idx].mean(axis=0, keepdims=True)
    mu, sd, v = basis
    tpc = ((t - mu) / sd) @ v
    ppc = ((p - mu) / sd) @ v
    sigmas = (1.2, 4.5) if mux else (1.5, 5.5)
    fine, coarse = scale_resolved_spectral_fidelity(xy, tpc, ppc, sigmas=sigmas)
    out = dict(rmse=np.sqrt(np.mean((p - t) ** 2)), gene_r=within_gene_spatial_r(t, p),
               local_within_tile_r=within_gene_spatial_r(te, pe),
               fine_gene_r=fine["fine_gene_r"], coarse_gene_r=coarse["coarse_gene_r"],
               fine_energy_ratio=fine["fine_energy_ratio"], coarse_energy_ratio=coarse["coarse_energy_ratio"],
               fine_h0_w1=np.nan, fine_h1_w1=np.nan, fine_ds_mae=np.nan)
    if topology:
        sub = np.sort(np.random.default_rng(17).choice(len(xy), min(180, len(xy)), replace=False))
        top = compare_coupled_topology(xy, tpc, ppc, sigma=sigmas[0],
                                       mode="spatial_geodesic" if mux else "highpass_coupled",
                                       subsample_idx=sub)
        out.update(fine_h0_w1=top.h0_wasserstein, fine_h1_w1=top.h1_wasserstein, fine_ds_mae=top.ds_mae)
    # A scale diagnostic for cross-assay count readouts. These terms are
    # score-only and never feed back into predictions or model selection.
    residual = p - t
    bias = residual.mean(axis=0)
    out.update(observed_mean=float(t.mean()), predicted_mean=float(p.mean()),
               gene_bias_mse=float(np.mean(bias**2)),
               centered_mse=float(np.mean((residual - bias)**2)))
    out["n_varying_genes"] = int(np.count_nonzero(np.ptp(p, axis=0)))
    out["n_assayed_genes"] = p.shape[1]
    out["max_spatial_range"] = float(np.ptp(p, axis=0).max())
    # Even when tiny centering residuals survive, an invariant spatial
    # profile does not define any of the four spatial correlations.
    if out["n_varying_genes"] == 0:
        for key in CORRELATIONS:
            out[key] = np.nan
    return out


def check_reconstruction(frame):
    """Allow undefined correlations only on verifiably invariant spatial profiles."""
    varied = frame.n_varying_genes
    require(varied.between(0, frame.n_assayed_genes).all(), "invalid varying gene count")
    constant = varied.eq(0)
    require((constant == frame.max_spatial_range.eq(0)).all(), "inconsistent spatial ranges")
    require(np.allclose(frame.gene_bias_mse + frame.centered_mse, frame.rmse**2, atol=1e-11, rtol=1e-11),
            "paired squared error decomposition")
    for k in METRICS[:-3]:
        expected = ~constant if k in CORRELATIONS else np.ones(len(frame), dtype=bool)
        require(np.array_equal(np.isfinite(frame[k]), expected), f"unexplained missing score for {k}")
        if k in CORRELATIONS:
            require(frame.loc[constant, k].isna().all(), "constant profiles require undefined correlation")


def panel_calibration(frame):
    """Equal-weight sections on the complete external rotations, split by assay."""
    df = frame.assign(assay=np.where(frame.tissue == MUX, "Histone", "Protein"))
    cols = ["observed_mean", "predicted_mean", "gene_bias_mse", "centered_mse"]
    panel = df.groupby(["assay", "model", "tissue"], as_index=False)[cols].mean()
    by = panel.groupby(["assay", "model"])
    out = by[cols].mean()
    out["n_sections"] = by.size()
    out["bias_share"] = out.gene_bias_mse / (out.gene_bias_mse + out.centered_mse)
    require(len(out) == 10 and out.bias_share.between(0., 1.).all(), "invalid calibration")
    return out.reset_index()


def score_patient(s, prediction):
    """Apply the original per-section metric definitions after inference is over."""
    t = s["truth"][:, s["observed"]]
    p = prediction.astype(np.float64)
    require(p.shape == t.shape and np.isfinite(p).all(), "unassayed genes or misaligned rows")
    var_t = np.var(t, axis=0)
    # Evaluation-only selection, exactly as in phase4_patient_scaling_benchmark.
    top32 = np.argsort(var_t)[-32:]
    mt = batch_moran_i(t[:, top32], s["xy"])
    mp = batch_moran_i(p[:, top32], s["xy"])
    valid = np.isfinite(mt) & np.isfinite(mp)
    return dict(rmse=np.sqrt(np.mean((p - t) ** 2)), flattened_pearson=safe_pearson(t.ravel(), p.ravel()),
                n_varying_genes=int(np.count_nonzero(np.ptp(p, axis=0))), n_assayed_genes=p.shape[1],
                gene_pearson_macro=within_gene_spatial_r(t, p),
                var_ratio=np.mean(np.var(p, axis=0)) / max(np.mean(var_t), 1e-12),
                moran_truth=np.mean(mt[np.isfinite(mt)]),
                moran_pred=np.mean(mp[valid]) if valid.any() else np.nan,
                moran_abs_error=np.mean(np.abs(mt[valid] - mp[valid])) if valid.any() else np.nan,
                spatial_preservation=safe_pearson(mt[valid], mp[valid]) if valid.sum() >= 2 else np.nan)


def paired_stat(d, *, lower):
    """Raw GF minus comparator. Exact two-sided paired sign-flip under symmetry."""
    d = np.asarray(d, np.float64)
    n = len(d)
    require(2 <= n <= 18 and np.isfinite(d).all(), "invalid paired comparison")
    rng = np.random.default_rng(2026)
    draws = d[rng.integers(0, n, size=(10000, n))].mean(1)
    # Inversion symmetry halves the enumeration, chunked to bound peak memory.
    extreme = 0
    for start in range(0, 1 << (n - 1), 8192):
        bits = np.arange(start, min(start + 8192, 1 << (n - 1)))[:, None] >> np.arange(n)
        sums = (1 - 2 * (bits & 1)) @ d
        extreme += int((np.abs(sums) >= abs(d.sum()) - 1e-12).sum())
    lo, hi = np.quantile(draws, [.025, .975])
    w = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.
    win = d < 0 if lower else d > 0
    t = paired_t_ci(d)
    return dict(n=n, gf_minus_method=np.mean(d), gf_wins=int(win.sum()), ties=int(np.sum(d == 0)),
                better="lower" if lower else "higher", ci95_low=lo, ci95_high=hi,
                t_ci95_low=t["ci95_low"], t_ci95_high=t["ci95_high"],
                p_t=t["p_value"], p_wilcoxon=w, p_flip=extreme / (1 << (n - 1)))


def holm(ps):
    a = np.asarray(ps, float)
    require(np.isfinite(a).all() and ((a >= 0) & (a <= 1)).all(), "invalid p values")
    order = np.argsort(a)
    adjusted = np.empty_like(a)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(a[order] * np.arange(len(a), 0, -1)))
    return adjusted


def paired_summaries(raw):
    """Report exact matched and equal-fold seed-17 summaries separately."""
    df = raw.copy()
    df["family"] = df.model.replace(FAMILIES)
    df["set"] = np.where(df.tissue.isin(DEV), "development", "untouched")
    keys = ["tissue", "fold", "seed", "family"]
    expected = {(t, f, s, m) for t in PAIRED for f in range(5) for s in schedule(t, f)
                for m in REFS + EXTERNAL}
    require(len(df) == len(expected) and set(map(tuple, df[keys].to_numpy())) == expected,
            "unbalanced or duplicated paired results")
    check_reconstruction(df[df.source == "M2 official"])
    frozen = df[df.source == "Phase 4 cache"]
    require(np.isfinite(frozen[METRICS[:-3]]).all().all(), "missing archived paired metric")
    require(df.groupby("family").fine_h1_w1.count().eq(54).all(), "unmatched topology endpoint")
    group = ["set", "study", "tissue", "family", "model", "source"]
    per_section = df.groupby(group, as_index=False)[METRICS].mean()
    one = df[df.seed == 17].groupby(group, as_index=False)[METRICS].mean()
    require(len(one) == 112 and len(per_section) == 112, "section count")
    out = []
    for key, tissues in SCOPES.items():
        for variant, data in (("matched", per_section), ("seed17", one)):
            sub = data.loc[data.tissue.isin(tissues)]
            for family, f in sub.groupby("family"):
                require(len(f) == len(tissues), "family coverage")
                out.append(dict(cohort=key, weighting=variant, family=family,
                                models=" + ".join(sorted(f.model.unique())), n_sections=len(f),
                                **f[METRICS].mean().to_dict()))
    summary = pd.DataFrame(out)
    m1 = pd.read_csv(M1 / "untouched_12tissue_summary.csv")
    for row in m1[m1.model == GF].itertuples():
        current = summary[(summary.family == GF) & (summary.weighting == "matched") &
                          (summary.cohort == row.cohort)].iloc[0]
        require(np.allclose([current[k] for k in MAIN + ["fine_energy_ratio", "fine_h1_w1"]],
                            [getattr(row, k) for k in MAIN + ["fine_energy_ratio", "fine_h1_w1"]],
                            atol=1e-11, rtol=0), "drift from M1 GF reference")
    # One prespecified family of twenty section-level comparisons. H1 is descriptive.
    tests, paired = [], []
    for metric, family in itertools.product(MAIN, EXTERNAL):
        part = df[(df["set"] == "untouched") & df.family.isin([GF, family])]
        wide = part.pivot(index=["tissue", "fold", "seed"], columns="family", values=metric)
        # Omit the same fold and seed on both sides for this contrast only.
        common = wide.dropna().rename(columns={GF: "gf", family: "external"})
        p = common.groupby(level="tissue").agg(gf=("gf", "mean"), external=("external", "mean"),
                                               n_runs=("gf", "size")).reset_index()
        require(len(p) == 12 and len(wide) == 124, "incomplete untouched comparison")
        paired.append(p.assign(metric=metric, family=family))
        tests.append(dict(cohort="untouched_12_all", metric=metric, family=family,
                          paired_runs=len(common), omitted_runs=len(wide)-len(common),
                          gf_mean=p.gf.mean(), external_mean=p.external.mean(),
                          **paired_stat(p.gf - p.external, lower=metric == "rmse")))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_flip)
    return df, per_section, summary, tests, pd.concat(paired, ignore_index=True)


def marker_stats(name, gene, xy, y, maps):
    require(np.isfinite(y).all() and len(y) == len(xy), "missing marker truth")
    for model, pred in maps.items():
        require(pred.shape == y.shape and np.isfinite(pred).all(), "incomplete marker OOF map")
        yield dict(tissue=name, gene=gene, model=model, n=len(y), seed=17, r=safe_pearson(y, pred),
                   rmse=np.sqrt(np.mean((y.astype(float) - pred) ** 2)),
                   truth_moran_i=spatial_moran_i(y, xy), prediction_moran_i=spatial_moran_i(pred, xy))


def patient_references():
    base = PHASE4 / "patient_scaling"
    gf = pd.read_csv(base / "gse293065_matched_epoch_scaling.csv")
    gf = gf[gf.model == PATIENT_GF].copy()
    controls = pd.read_csv(base / "gse293065_scaling_section_results.csv")
    controls = controls[controls.model.isin(["Support_Gene_Mean", "Support_Spatial_IDW8",
                                              "Support_Spatial_Ridge"])].copy()
    controls["seed"] = np.nan  # deterministic rows
    require(len(gf) == 250 and len(controls) == 150, "incomplete patient reference")
    return pd.concat([gf, controls], ignore_index=True).assign(source="Phase 4 cache")


def patient_summaries(raw):
    """Equal seed weights per section, equal sections per donor, then equal donors."""
    keys = ["protocol", "sample_accession", "donor_group", "seed"]
    gf = raw[raw.model == PATIENT_GF]
    external = ("scVI_IDW8", "MEFISTO_GP")
    expected = set(map(tuple, gf[keys].to_numpy()))
    require(len(expected) == 250, "reference key mismatch")
    for method in external:
        part = raw[raw.model == method]
        require(len(part) == 250 and set(map(tuple, part[keys].to_numpy())) == expected,
                f"incomplete {method} patient keys")
        require(np.isfinite(part.rmse).all(), "nonfinite patient error")
        # An exactly constant GP extrapolation has undefined r. Leave it missing.
    groups = ["protocol", "model", "donor_group", "sample_accession"]
    section = raw.groupby(groups, as_index=False)[PATIENT_METRICS].mean()
    donors = section.groupby(groups[:-1], as_index=False)[PATIENT_METRICS].mean()
    summary = donors.groupby(groups[:2], as_index=False)[PATIENT_METRICS].mean()
    support = donors.groupby(groups[:2]).agg(n_donors=("rmse", "count"),
                                             n_donors_r=("gene_pearson_macro", "count"))
    runs = raw.groupby(groups[:2]).agg(n_runs=("rmse", "count"),
                                        n_runs_r=("gene_pearson_macro", "count"))
    support = support.join(runs)
    summary = summary.merge(support.reset_index(), on=groups[:2], validate="one_to_one")
    require(summary.n_donors.eq(18).all() and len(summary) == 12, "patient summary coverage")
    gf_check = summary.loc[summary.model == PATIENT_GF].set_index("protocol")
    require(np.allclose(gf_check.loc[["contiguous", "tile_holdout"], "rmse"].to_numpy(),
                        [.3309, .3144], rtol=0, atol=5e-5), "GF patient anchors changed")
    tests, paired = [], []
    for protocol, metric, method in itertools.product(("contiguous", "tile_holdout"),
                                                       ("rmse", "gene_pearson_macro"), external):
        # A spatially constant GP prediction has no within-gene correlation.
        # Remove the same seed and section from both sides of that contrast
        # before aggregating. Descriptive summaries keep all defined values.
        subset = raw[(raw.protocol == protocol) & raw.model.isin([PATIENT_GF, method])]
        pivot = subset.pivot(index=keys[1:], columns="model", values=metric)
        require(len(pivot) == 125, "unmatched patient contrasts")
        pivot = pivot.rename(columns={PATIENT_GF: "gf", method: "external"})
        pivot.loc[~np.isfinite(pivot).all(axis=1), :] = np.nan
        sections = pivot.groupby(level=["donor_group", "sample_accession"]).agg(
            gf=("gf", "mean"), external=("external", "mean"), n_runs=("gf", "count"))
        p = sections.groupby(level="donor_group").agg(
            gf=("gf", "mean"), external=("external", "mean"),
            n_sections=("gf", "count"), n_runs=("n_runs", "sum")).reset_index()
        require(len(p) == 18, "lost patient contrast")
        paired.append(p.assign(protocol=protocol, metric=metric, model=method))
        diff = (p.gf - p.external).dropna()
        require(len(diff) >= 2, f"insufficient paired donors for {method} {metric}")
        tests.append(dict(protocol=protocol, metric=metric, model=method,
                          paired_runs=p.n_runs.sum(), paired_sections=p.n_sections.sum(),
                          gf_mean=p.gf.mean(), external_mean=p.external.mean(),
                          **paired_stat(diff, lower=metric == "rmse")))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = holm(tests.p_flip)
    return section, donors, summary, tests, pd.concat(paired, ignore_index=True)


def guardrail(metrics, reference):
    result = dict(metrics)
    retention = metrics["bio_score"] / max(reference["bio_score"], 1e-8)
    passed = retention >= .90
    if "organ_marker_r2" in metrics:
        ratio = metrics["organ_marker_r2"] / reference["organ_marker_r2"]
        result["organ_marker_r2_retention"] = ratio
        passed = passed and ratio >= .85
    result.update(bio_retention=retention, guardrail_pass=bool(passed),
                  bio_delta_vs_uninteg=metrics["bio_score"] - reference["bio_score"])
    return result


def joint_summary(df):
    require(len(df) == 120, "expected 75 official and 45 cached joint integration rows")
    require(df.groupby(["dataset", "model"]).seed.nunique().eq(5).all(), "missing integration seed")
    keys = ["dataset", "model", "source"]
    means = df.groupby(keys, as_index=False)[JOINT_METRICS].mean()
    counts = df.groupby(keys, as_index=False).agg(guardrail_passes=("guardrail_pass", "sum"),
                                                  seeds=("seed", "count"))
    return means.merge(counts, on=keys, validate="one_to_one")
