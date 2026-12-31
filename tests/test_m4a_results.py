"""Independent replay checks against the immutable pre-M4a release and raw results."""
from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from smfvi_ft.m2.evaluation import EXTERNAL, GF, JOINT_GF, MAIN, METRICS
from smfvi_ft.m2.integration import COHORTS
from smfvi_ft.m2.protocol import DEV, MUX, PAIRED, SEEDS, schedule

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
M4 = RESULTS / "m4a"
GLOBAL = "SMFVI_GF_GlobalHSIC_0.35"
LATENT = "M1_C1_latent"
LAP = "SMFVI_GF_Laplacian"
KEY = ["tissue", "fold", "seed"]


def load(name, milestone="m4a"):
    return pd.read_csv(RESULTS / milestone / (name + ".csv"), float_precision="round_trip")


def test_frozen_files_from_the_unified_base_are_byte_identical():
    manifest = M4 / "frozen.sha256"
    assert sha256(manifest.read_bytes()).hexdigest() == (
        "039c22f569dfbd84d1ac2b9566963b8fd317212b99c1dbc3e5ad7842fb40357d"
    )
    files = {}
    for line in manifest.read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT) and name not in files
        assert sha256(path.read_bytes()).hexdigest() == checksum, name
        files[name] = checksum
    assert len(files) == 198 and "formal/GaugeIdentifiability.lean" in files
    for key in ("m1", "m2", "m3"):
        assert any(f.startswith(f"results/{key}/") for f in files)
    assert len([f for f in files if f.startswith("results/figures/fig7")]) == 3


def test_cross_organ_joint_rule_matches_raw_m1_and_every_new_seed():
    new = load("integration_runs")
    extra = load("integration_controls").rename(columns={"control": "model"})
    assert len(new) == 45 and len(extra) == 25
    assert set(extra.model) == {"global_plus_readout", "companion_pca", "api_defaults"}
    assert extra[extra.dataset == "HumanCITE"].groupby("model").guardrail_pass.sum().to_dict() == {
        "global_plus_readout": 0, "companion_pca": 5, "api_defaults": 5,
    }
    assert extra[extra.model == "api_defaults"].groupby("dataset").size().to_dict() == {
        name: 5 for name in COHORTS
    }
    assert extra.loc[extra.model != "api_defaults", "dataset"].eq("HumanCITE").all()
    assert set(new.model) == {GF, LATENT, GLOBAL}
    assert new.loc[new.model == GF, "historical_model"].isna().all()
    assert new.loc[new.model == LATENT, "historical_model"].eq(JOINT_GF).all()
    assert new.loc[new.model == GLOBAL, "historical_model"].eq(GLOBAL).all()
    assert new.c1_guardrail.equals(new.model != GLOBAL)
    assert set(new.dataset) == set(COHORTS)
    summary = load("integration_summary").set_index(["dataset", "model"])
    assert len(summary) == 9 and summary.index.is_unique
    combined = pd.concat([new, extra], ignore_index=True)
    assert combined.width.eq(16).all()
    for dataset, subset in combined.groupby("dataset"):
        historical = pd.read_csv(RESULTS / "m1" / COHORTS[dataset][1]).set_index(["model", "seed"])
        baseline = historical.loc["Unintegrated_PCA"].sort_index()
        for name, group in subset.groupby("model"):
            group = group.set_index("seed").sort_index()
            assert list(group.index) == list(SEEDS)
            retention = group.bio_score / baseline.bio_score
            np.testing.assert_allclose(group.bio_retention, retention, atol=1e-10)
            passed = retention >= .9
            if dataset == "HumanCITE":
                marker = group.organ_marker_r2 / baseline.organ_marker_r2
                np.testing.assert_allclose(group.organ_marker_r2_retention, marker, atol=1e-10)
                passed &= marker >= .85
            else:
                assert group.organ_marker_r2_retention.isna().all()
            np.testing.assert_array_equal(group.guardrail_pass, passed)
            if name in (LATENT, GLOBAL):
                old = historical.loc[JOINT_GF if name == LATENT else GLOBAL].sort_index()
                cols = group.select_dtypes("number").columns.intersection(old.columns)
                assert len(cols) >= 12
                np.testing.assert_allclose(group[cols], old[cols], atol=1e-6, rtol=0, equal_nan=True)
            if name in (LATENT, GF, GLOBAL):
                agg = summary.loc[(dataset, name)]
                assert agg.passes == passed.sum() and agg.seeds == 5
                cols = agg.index.drop(["passes", "seeds"])
                np.testing.assert_allclose(agg[cols], group[cols].mean(), atol=1e-12, equal_nan=True)
    assert summary.loc[("HumanCITE", GF), "passes"] == 5
    assert summary.loc[("HumanCITE", LATENT), "passes"] == 0
    assert summary.loc[("HumanCITE", GLOBAL), "passes"] == 0
    assert summary.loc[("DBiT", GF), "passes"] == 5
    assert summary.loc[("Osteo", GF), "passes"] == 4


def test_excluded_rna_checks_and_historical_one_step_replay():
    checks = load("paired_folds")
    ref = load("paired_splits", "m2")
    joined = checks.merge(ref, on=KEY[:2], validate="one_to_one", suffixes=("", "_old"))
    assert len(joined) == len(checks) == len(ref) == 70
    assert joined.m2_sha256.equals(joined.input_sha256)
    assert joined.fold_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert joined.fold_sha256.nunique() == 70
    assert joined.poison_invariant.all() and joined.poison_invariant_old.all()
    assert joined["query"].sum() == 25807 and joined["query"].equals(joined.validation)
    assert joined.train.equals(joined.training)
    assert (joined.excluded >= joined.validation + joined.guard).all()
    assert joined.one_step_max_abs.between(0, 1e-6).all()
    markers = checks[checks.tissue == MUX]
    assert checks.marker_seed.notna().equals(checks.tissue == MUX)
    assert markers.marker_seed.eq(17).all() and markers.marker_values.eq(4 * markers["query"]).all()
    assert markers.marker_values.sum() == 8532 and markers.marker_differences.sum() == 1460
    assert markers.marker_differences.gt(0).equals(markers.fold.eq(3))
    assert markers.marker_min_r.gt(.9999999).all()
    assert 0 < markers.marker_max_abs.max() < .001


def test_matched_paired_replay_and_laplacian_contrasts():
    data = load("paired_runs")
    frozen = load("paired_runs", "m2")
    original = frozen[frozen.model == GF].set_index(KEY).sort_index()
    expected = {(t, f, s) for t in PAIRED for f in range(5) for s in schedule(t, f)}
    assert len(data) == 284 and set(data.model) == {GF, LAP}
    assert data.prediction_sha256.str.fullmatch("[0-9a-f]{64}").all()
    assert data.set.eq("development").equals(data.tissue.isin(DEV))
    assert data.set.eq("untouched").equals(data.tissue.isin(PAIRED[2:]))
    mask = ((data.tissue == MUX) | (data.fold == 0)) & data.seed.isin(SEEDS[:3])
    assert mask.sum() == 108 and mask[data.set == "untouched"].sum() == 96
    assert data.fine_h1_w1.notna().equals(mask)
    for arm, weight in ((GF, 0), (LAP, .02)):
        rows = data[data.model == arm].set_index(KEY).sort_index()
        assert len(rows) == 142 and set(rows.index) == expected and rows.weight.eq(weight).all()
        assert rows[METRICS].isna().equals(original[METRICS].isna())
        assert np.isfinite(rows[METRICS].fillna(0)).all().all()
    control = data[data.model == GF].set_index(KEY).sort_index()
    intervention = data[data.model == LAP].set_index(KEY).sort_index()
    assert control.prediction_sha256.ne(intervention.prediction_sha256).all()
    reference = load("reference_runs").set_index(KEY).sort_index()
    assert reference.revision.eq("fb74571e3d8b3d868fe1b6e49ca60f981162b3d6").all()
    assert reference.prediction_sha256.equals(control.prediction_sha256)
    assert reference[METRICS].isna().equals(original[METRICS].isna())
    folds = load("paired_folds").set_index(KEY[:2]).fold_sha256
    assert reference.fold_sha256.groupby(level=[0, 1]).nunique().eq(1).all()
    assert reference.fold_sha256.groupby(level=[0, 1]).first().equals(folds.sort_index())
    diff = control[METRICS] - original[METRICS]
    measured = (control[METRICS] - reference[METRICS]).abs()
    stored = load("replay_errors").set_index("metric").loc[METRICS]
    np.testing.assert_allclose(stored.archive_max_abs, diff.abs().max(), atol=1e-13, rtol=0)
    np.testing.assert_allclose(stored.refit_max_abs, measured.max(), atol=1e-13, rtol=0)
    np.testing.assert_array_equal(stored.archive_over_1e_7, (diff.abs() > 1e-7).sum())
    np.testing.assert_array_equal(stored.defined, diff.count())
    assert measured.max().max() < 1e-10
    # The historical CSV differs on one Mux fold even with the old Git recipe.
    # Keep the discrepancy visible, including every affected seed.
    affected = diff.index[diff[MAIN].abs().max(axis=1) > 1e-7]
    assert set(affected) == {(MUX, 3, seed) for seed in SEEDS}
    for group in (DEV, PAIRED[2:]):
        cohort = diff[MAIN].groupby(level=0).mean().loc[list(group)]
        assert cohort.mean().abs().max() < 1e-7
    sections = data.groupby(["set", "tissue", "model"])[METRICS].mean()
    for name, expected in (("paired_sections", sections),
                           ("paired_summary", sections.groupby(level=["set", "model"]).mean())):
        released = load(name).set_index(expected.index.names)[METRICS].sort_index()
        pd.testing.assert_frame_equal(released, expected.sort_index(), atol=1e-13, rtol=0)
    contrasts = load("laplacian_contrasts")
    assert len(contrasts) == 12
    for r in contrasts.itertuples():
        sub = data[data.set == r.set].pivot(index=KEY, columns="model", values=r.metric).dropna()
        delta = (sub[LAP] - sub[GF]).groupby(level=0).mean()
        assert len(delta) == r.sections == (12 if r.set == "untouched" else 2)
        assert len(sub) == r.paired_runs
        assert r.higher == sum(delta > 0) and r.lower == sum(delta < 0)
        assert abs(r.laplacian_minus_default - delta.mean()) < 1e-12
        draws = np.random.default_rng(2026).choice(delta.values, (10000, len(delta))).mean(1)
        np.testing.assert_allclose([r.ci95_low, r.ci95_high], np.quantile(draws, [.025, .975]),
                                   atol=1e-12, rtol=0)


def test_all_twenty_holm_comparisons_recomputed_independently():
    data, archived = load("paired_runs"), load("paired_runs", "m2")
    gf = data[(data.model == GF) & (data.set == "untouched")].set_index(KEY)
    stats = load("paired_tests")
    assert len(stats) == 20 and set(zip(stats.family, stats.metric)) == set(product(EXTERNAL, MAIN))
    signs = np.asarray(list(product([-1, 1], repeat=12)))
    p = []
    for r in stats.itertuples():
        external = archived[archived.family == r.family].set_index(KEY)
        pair = pd.concat([gf[r.metric], external[r.metric]], keys=["current", "official"], axis=1).dropna()
        assert r.paired_runs == len(pair) == 124 - int(r.family == "MEFISTO" and r.metric != "rmse")
        sections = pair.groupby(level=0).mean()
        assert set(sections.index) == set(PAIRED[2:])
        diff = (sections.current - sections.official).values
        assert (diff < 0 if r.metric == "rmse" else diff > 0).all() and r.gf_wins == 12
        np.testing.assert_allclose([r.gf_mean, r.external_mean, r.gf_minus_method],
                                   [sections.current.mean(), sections.official.mean(), diff.mean()], atol=1e-12)
        p.append(np.mean(np.abs(signs @ diff) >= abs(diff.sum()) - 1e-12))
    order = np.argsort(p)
    holm = np.minimum(1., np.maximum.accumulate(np.sort(p) * np.arange(20, 0, -1)))
    np.testing.assert_array_equal(stats.p_flip, p)
    np.testing.assert_array_equal(stats.p_holm.iloc[order], holm)
    assert stats.p_holm.eq(.009765625).all()


def test_oracle_convergence_and_two_sources_of_trace_error():
    heat = load("equivalence")
    assert len(heat) == 30 and set(heat.spots) == {64, 128, 180, 256, 512}
    assert set(heat.time) == {.125, .5, 1, 2, 4, 8}
    assert heat.order.eq(32).all() and heat.graph.eq("E13 histone").sum() == 6
    for col in heat.columns:
        if col.endswith(("_abs", "_fro")):
            assert heat[col].between(0, 1e-6 if col == "decoder_max_abs" else 1e-10).all()
    conv = load("convergence")
    assert len(conv) == 240 and conv.groupby(["seed", "time"]).order.nunique().eq(8).all()
    assert (conv.input_relative <= conv.coefficient_tail + 1e-12).all()
    assert conv[conv.order == 32].relative_fro.max() < 1e-10
    spectrum = load("spectral_accuracy")
    assert len(spectrum) == 90 and (spectrum.recurrence_abs < 1e-11).all()
    assert spectrum.return_se.gt(0).all()
    for rho, block in spectrum.groupby("rho"):
        assert len(block) == 45
        assert abs(block.polynomial_ds - block.exact_ds).max() < (1e-10 if rho == .5 else 5e-4)
        for _, curve in block.groupby("seed"):
            for source in ("exact", "polynomial", "estimated"):
                ds = -2 * np.gradient(np.log(curve[source + "_return"]), np.log(curve.tau))
                np.testing.assert_allclose(curve[source + "_ds"], ds, atol=1e-12)


def test_full_size_independent_row_walk_and_public_expert(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from scipy.linalg import expm
    from m4a_equivalence import dense_oracle, walk_generator

    # Validate the row-generator oracle itself against the dense distance construction.
    rng = np.random.default_rng(79)
    xy = rng.normal(size=(39, 2))
    signal = rng.normal(size=(39, 5))
    generator, mass = walk_generator(xy, signal, 16, 1.7)
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    neighbor = np.argsort(distance, axis=1)[:, 1:17]
    delta = np.sqrt(np.median(np.square(signal[:, None] - signal[neighbor]).sum(-1)))
    _, s, degree = dense_oracle(xy, signal, 1.7, delta)
    root = np.sqrt(degree)
    expected = (s * root[None, :]) / root[:, None] - np.eye(len(xy))
    np.testing.assert_allclose(generator.toarray(), expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(mass, degree / degree.sum(), atol=1e-14, rtol=0)
    np.testing.assert_allclose(mass @ expm(8 * generator.toarray()), mass, atol=1e-14, rtol=0)

    full = load("full_heat")
    assert full.time.tolist() == [.125, .5, 1., 2., 4., 8.]
    for key, value in dict(seed=7, spots=100000, k=20, sigma=2.2, width=24, order=32).items():
        assert full[key].eq(value).all()
    for key in ("walk_max_abs", "walk_relative_fro", "constant_max_abs", "stationary_mean_max_abs"):
        assert full[key].between(0, 1e-10).all()
    assert full.api_max_abs.between(0, 1e-6).all()


def test_all_measured_scaling_runs_and_no_subsampling():
    info = json.loads((M4 / "environment.json").read_text())
    assert set(info["threads"].values()) == {1} and set(info["pools"].values()) <= {1, None}
    assert info["sizes"] == [1000, 2500, 5000, 10000, 25000, 50000, 75000, 100000]
    assert info["seeds"] == list(SEEDS) and info["k_sweep"] == [5, 10, 20, 40]
    measured = load("scaling_runs")
    assert set(measured.execution_order) == set(range(1, 56))
    groups = {(n, 20) for n in info["sizes"]} | {(25000, k) for k in info["k_sweep"]}
    keys = ["spots", "k", "seed"]
    assert len(measured) == 55 and set(measured.set_index(keys).index) == {
        (n, k, seed) for n, k in groups for seed in SEEDS
    }
    assert measured[["torch_threads", "interop_threads", "max_pool_threads"]].eq(1).all().all()
    assert measured.order.eq(24).all() and measured.width.eq(24).all() and measured.probes.eq(32).all()
    assert measured.trace_order.eq(64).all() and measured.heat_time.eq(2).all()
    assert np.isfinite(measured).all().all()
    edges = measured.spots * measured.k
    assert (edges <= measured.nnz).all() and (measured.nnz <= 2 * edges).all()
    # Float64 weights and degrees, int32 CSR column indices and row pointers.
    assert (measured.graph_bytes == 12 * measured.nnz + 12 * measured.spots + 4).all()
    assert (measured.heat_edge_channels == measured.nnz * measured.order * measured.width).all()
    assert info["validation"] == "scipy.sparse.linalg.expm_multiply" and info["validation_width"] == 24
    assert measured[["oracle_max_abs", "oracle_relative_fro"]].lt(1e-10).all().all()
    assert measured[["oracle_cpu_s", "oracle_wall_s"]].gt(0).all().all()
    assert (measured.validation_peak_mib >= measured.peak_rss_mib).all()
    assert (measured.peak_rss_mib >= measured.core_peak_mib).all()
    np.testing.assert_allclose(measured.peak_rss_mib - measured.baseline_hwm_mib, measured.additional_peak_mib)
    assert measured.gradient_max_abs.lt(1e-10).all() and measured.readout_mean_square.gt(0).all()
    for unit in ("cpu_s", "wall_s"):
        phases = [f"{k}_{unit}" for k in ("build", "heat", "readout", "trace", "adjoint")]
        assert measured[phases].gt(0).all().all()
        np.testing.assert_allclose(measured["total_" + unit], measured[phases].sum(axis=1))
        np.testing.assert_allclose(measured["core_" + unit], measured[phases[:2]].sum(axis=1))
    curves = load("scaling_returns")
    assert len(curves) == 495 and curves.return_prob.gt(0).all() and curves.return_se.gt(0).all()
    assert set(curves.set_index(keys).index) == set(measured.set_index(keys).index)
    for _, group in curves.groupby(keys):
        assert group.tau.tolist() == [1, 2, 3, 4, 6, 8, 12, 16, 24]
        expected = -2 * np.gradient(np.log(group.return_prob), np.log(group.tau))
        np.testing.assert_allclose(group.spectral_dim, expected, atol=1e-12)


def test_wall_and_cpu_regressions_are_from_all_five_seeds_at_all_sizes():
    raw, summary, fits = load("scaling_runs"), load("scaling_summary"), load("scaling_fits")
    levels = ["spots", "k"]
    assert len(summary) == 11 and summary.runs.eq(5).all()
    groups = raw.groupby(levels)
    for col in summary.columns.drop(levels + ["runs"]):
        if col.endswith(("_p25", "_p75")):
            key, q = col.rsplit("_p", 1)
            expected = groups[key].quantile(int(q) / 100.)
        else:
            expected = groups[col].median()
        np.testing.assert_allclose(summary.set_index(levels)[col].sort_index(), expected)
    for fit in fits.itertuples():
        group = summary[summary.k == 20] if fit.axis == "spots" else summary[summary.spots == 25000]
        x, y = group[fit.axis].to_numpy(), group[fit.metric].to_numpy()
        assert fit.points == len(x) == (8 if fit.axis == "spots" else 4)
        a, b = np.linalg.lstsq(np.c_[x, np.ones(len(x))], y, rcond=None)[0]
        log_a = np.polyfit(np.log(x), np.log(y), 1)[0]
        np.testing.assert_allclose([fit.slope, fit.intercept, fit.exponent], [a, b, log_a],
                                   rtol=1e-9, atol=1e-9)
        assert abs(fit.linear_r2 - np.corrcoef(x, y)[0, 1] ** 2) < 1e-10
        assert abs(fit.log_r2 - np.corrcoef(np.log(x), np.log(y))[0, 1] ** 2) < 1e-10
    graph = fits[(fits.axis == "spots") & (fits.metric == "graph_bytes")].iloc[0]
    assert .95 <= graph.exponent <= 1.05 and graph.linear_r2 > .999
    # Descriptive checks on this published sweep. No wall-clock threshold
    # is imposed on a user's machine, and k has a nonzero fixed cost.
    for metric in ("heat_wall_s", "heat_cpu_s", "core_wall_s", "core_cpu_s", "total_wall_s"):
        by_axis = fits[fits.metric == metric].set_index("axis")
        assert abs(by_axis.loc["spots", "exponent"] - 1) <= .1
        assert set(by_axis.index) == {"spots", "k"}
        assert by_axis.linear_r2.ge(.99).all() and by_axis.slope.gt(0).all()


def test_matched_ablation_and_counterresults_remain_visible():
    sections = load("paired_sections")
    sections = sections[sections["set"] == "untouched"].set_index(["tissue", "model"])
    original = load("paired_sections", "m2")
    spa = original[(original.family == "SpaMosaic") & (original["set"] == "untouched")]
    h1 = sections.fine_h1_w1.unstack()
    h1["SpaMosaic"] = spa.set_index("tissue").fine_h1_w1
    assert len(h1) == 12 and not h1.isna().any().any()
    assert (h1.SpaMosaic < h1[LAP]).all() and (h1[LAP] < h1[GF]).all()
    rmse = sections.rmse.unstack()
    assert (rmse[LAP] > rmse[GF]).sum() == 11
    intervals = load("laplacian_contrasts").set_index(["set", "metric"]).loc["untouched"]
    assert intervals.loc["rmse", "ci95_low"] > 0 and intervals.loc["fine_h1_w1", "ci95_high"] < 0
    assert intervals.loc["fine_gene_r", "ci95_low"] < 0 < intervals.loc["fine_gene_r", "ci95_high"]
    patient = load("patient_summary", "m2").set_index(["protocol", "model"]).rmse.unstack()
    delta = patient["SMFVI_GF_Expanded_MultiPlat_48"] - patient["MEFISTO_GP"]
    assert delta.tile_holdout > 0 and delta.contiguous < 0


def test_production_reducers_rebuild_published_tables(monkeypatch, tmp_path):
    """Replay CSV aggregation without starting workers or requiring private inputs."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from m4a_paired import paired_outputs
    from m4a_scaling import summaries

    summary, fits = summaries(load("scaling_runs"))
    pd.testing.assert_frame_equal(summary, load("scaling_summary"), rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(fits, load("scaling_fits"), rtol=1e-10, atol=1e-9)
    paired_outputs(load("paired_runs"), load("paired_folds").to_dict("records"),
                   tmp_path, M4 / "reference_runs.csv")
    for name in ("replay_errors", "paired_tests", "paired_runs", "paired_sections",
                 "paired_summary", "laplacian_contrasts"):
        actual = pd.read_csv(tmp_path / f"{name}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(actual, load(name), rtol=1e-12, atol=1e-12)
