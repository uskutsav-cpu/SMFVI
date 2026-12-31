"""Audit M5 from the distributed tables without requiring external raw data."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import gzip
import json
from base64 import b64decode
from hashlib import sha256
from itertools import product
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from smfvi_ft.m2.protocol import PARAMS
from smfvi_ft.m5.analysis import ENDPOINTS, METRICS, exact_paired, holm
from smfvi_ft.m5.cohorts import COARSEN, HELD_OUT_FINE, MARKERS, PAIRS, WIDTHS
from smfvi_ft.m5.evidence import expected_runs
from smfvi_ft.m5.fit import GF, MEAN, METHODS, MOSAIC, NO_GRAPH, RIDGE
from smfvi_ft.m5.phase import FAMILIES, NOISE, SEEDS
from smfvi_ft.m5.programs import PROGRAMS

ROOT = Path(__file__).resolve().parents[1]
M5 = ROOT / "results/m5"
STEM = ROOT / "results/figures/fig8_m5_identifiability_resolution"
HASH = r"[0-9a-f]{64}"


def read(name):
    return pd.read_csv(M5 / name, float_precision="round_trip")


def obj(name):
    path = M5 / name
    return json.loads(gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes())


def test_phase_grid_theory_witness_and_every_simulated_field():
    x = read("phase_diagram.csv.gz")
    info = obj("phase_summary.json")
    assert len(x) == info["cells"] == 41_600
    assert x.n_fields.sum() == info["fields"] == 1_331_200
    assert x.identifiable.sum() == info["identifiable"] == 18_840
    assert x.certified.sum() == info["certified"] == 14_955
    keys = ["factor", "overlap", "family", "seed", "noise"]
    assert not x.duplicated(keys).any()
    assert set(x[keys].itertuples(index=False, name=None)) == set(product(
        range(1, 9), range(65), FAMILIES, SEEDS, NOISE))
    need = x.factor**2 - 1
    assert (x.critical == need).all()
    extra = np.select([x.family == "duplicated", x.family == "blind"],
                      [(x.overlap + 1) // 2, np.minimum(x.overlap, np.maximum(need-1, 0))],
                      default=x.overlap)
    assert (x["rank"] == np.minimum(extra+1, need+1)).all()
    assert (x.identifiable == (extra >= need)).all()
    assert x.witness_residual.max() < 1e-10
    # The best worst-case error on the entire unit ball is the smaller
    # of 1 and noise / s_min. A missing mode forces radius 1, even at zero noise.
    expected = np.ones(len(x))
    resolved = x.identifiable.to_numpy()
    expected[resolved] = np.minimum(1., x.noise[resolved] / x.minimum_stretch[resolved])
    np.testing.assert_allclose(x.minimax_error, expected, atol=1e-10)
    np.testing.assert_allclose(x.cancellation_noise, expected * x.minimum_stretch, atol=1e-10)
    assert (x.cancellation_noise <= x.noise + 1e-10).all()
    assert info["worst_noise_excess"] < 1e-10
    assert (x.attainable == (x.minimax_error <= .25)).all()
    assert (x.attainable == x.certified).all()
    assert x.attainable.sum() == info["attainable"] == 14_955
    assert x.loc[x.identifiable & (x.noise == 0), "max_error"].max() < 1e-10
    assert (x.max_error <= x["bound"] + 1e-10).all()
    assert info["bound_violations"] == 0
    assert (x.certified == (x["bound"] <= .25)).all()
    weak = x[(x.family == "attenuated") & x.identifiable & (x.factor > 1) & (x.noise == .05)]
    assert len(weak) > 0 and not weak.certified.any()
    np.testing.assert_allclose(weak.noise_gain, 50., atol=1e-8)


def test_masked_physical_sweep_has_paired_truth_and_nontrivial_blind_twins():
    p = read("physical_sweep.csv.gz")
    keys = ["seed", "pitch", "depth", "condition", "overlap", "method"]
    assert (p.method.to_numpy().reshape(-1, len(METHODS)) == np.array(sorted(METHODS))).all()
    assert len(p) == 2800 and not p.duplicated(keys).any()
    assert set(p[keys].itertuples(index=False, name=None)) == set(product(
        SEEDS, [12, 16, 25, 55], [2, 20], ["shared", "blind"], [4, 8, 16, 32, 64], METHODS))
    assert (p.groupby(["seed", "pitch", "depth"]).truth_sha256.nunique() == 1).all()
    assert (p.n_b == np.rint(768 / p.pitch)**2).all()
    blind = p.condition == "blind"
    assert (p.oracle_identifiable == (~blind & (p.overlap >= 8))).all()
    assert (p.loc[blind, "twin_lower_bound"] > 0.).all()
    assert (p.loc[~blind, "twin_lower_bound"] == 0.).all()
    assert p.loc[p.replay, "max_abs_diff"].eq(0.).all() and p.replay.sum() == 16 * len(METHODS)
    assert np.isfinite(p[list(METRICS)]).all().all()
    checks = obj("canaries.json")["physical"]
    assert len(checks) == 16
    for r in p[(p.method == GF) & p.replay].itertuples():
        proof = checks[f"{r.seed}_{r.pitch}_{r.depth}_{r.condition}_{r.overlap}"]
        assert proof["design_sha256"] == r.design_sha256 and proof["max_abs_diff"] == 0.
        assert set(proof["predictions"]) == set(METHODS) and set(proof["parameters"]) == {GF, NO_GRAPH}


@pytest.fixture(scope="module")
def evidence():
    return read("designs.csv"), read("scores.csv.gz"), obj("panels.json.gz")


def test_measurement_audit_against_the_frozen_reference_files():
    m = obj("input_manifest.json")
    assert m["pairing"] == PAIRS
    assert len(m["cross_platform"]) == 24
    assert set(m["cross_platform"]) == set(PAIRS) | set(PAIRS.values())
    for receipt in m["cross_platform"].values():
        assert set(receipt["sha256"]) == {"arrays.npz", "counts.npz", "metadata.json"}
        assert len(receipt["archive_sha256_from_receipt"]) == 64
    assert len(m["compact_sha256"]) == 30
    for name, digest in {**m["compact_sha256"], **m["split_sha256"]}.items():
        if not name.startswith("data/m2_input/") or (ROOT / name).is_file():
            assert sha256((ROOT / name).read_bytes()).hexdigest() == digest


def test_every_scheduled_design_is_paired_and_blinded(evidence):
    d, scores, panels = evidence
    assert not d.run.duplicated().any() and len(d) == len(panels) == 560
    assert set(d.run) == set(panels) == {k for _, k in expected_runs()}
    assert d.study.value_counts().to_dict() == dict(coarsen=45, cross=375, donor=125, whole=15)
    assert scores.shape[0] == 3995 and not scores.duplicated(["run", "method"]).any()
    expected = set(METHODS)
    actual = scores.groupby("run").method.agg(set)
    for r in d.itertuples():
        p = panels[r.run]
        assert len(set(p["overlap"])) == len(p["overlap"]) == r.width
        assert len(set(p["hidden"])) == len(p["hidden"]) == r.hidden
        assert not set(p["overlap"]).intersection(p["hidden"])
        official = r.study == "cross" and r.width == 256
        assert actual[r.run] == expected | ({MOSAIC} if official else set())
    for label in ("coordinates_sha256", "design_sha256", "allowed_sha256", "truth_sha256", "source_sha256"):
        assert d[label].str.fullmatch(HASH).all()
    assert scores.prediction_sha256.str.fullmatch(HASH).all()
    assert (d.b_edges <= 25 * d.n_b).all() and (d.a_edges <= 25 * d.n_a).all()
    assert (d.empty_b >= 0).all() and (d.empty_b < d.n_b).all()
    cross = d[d.study == "cross"]
    assert set(cross.slide) == set(PAIRS) and cross.unit.nunique() == 6
    assert (cross.n_b == 4096).all() and (cross.hidden == 48).all()
    assert (cross.pitch_a == 100.).all() and set(cross.pitch_b) == {12., 16.}
    for (slide, _), group in cross.groupby(["slide", "seed"]):
        assert group.source.eq(PAIRS[slide]).all()
        assert group.pitch_b.eq(16. if slide.startswith("visiumhd_") else 12.).all()
        assert group.truth_sha256.nunique() == group.coordinates_sha256.nunique() == 1
        assert tuple(group.sort_values("width").width) == WIDTHS
        large = panels[group.loc[group.width.idxmax(), "run"]]
        for r in group.itertuples():
            assert panels[r.run] == dict(overlap=large["overlap"][:r.width], hidden=large["hidden"])
    whole = d[d.study == "whole"]
    assert set(whole.slide) == set(HELD_OUT_FINE) and (whole.n_b > 4096).all()
    for r in whole.itertuples():
        region = cross[(cross.seed == r.seed) & (cross.slide == r.slide) & (cross.width == r.width)].iloc[0]
        assert r.source_sha256 == region.source_sha256 and panels[r.run] == panels[region.run]
        paired = scores[scores.run.isin([region.run, r.run]) & scores.method.isin([GF, NO_GRAPH])]
        assert paired.groupby("method").weights_sha256.nunique().eq(1).all()


def test_guarded_folds_and_leave_donor_out_control(evidence):
    d, _, panels = evidence
    c = d[d.study == "coarsen"]
    assert set(c.slide) == set(COARSEN) and c.width.eq(128).all() and c.hidden.eq(48).all()
    assert (c.pitch_a == c.pitch_b * c.factor).all()
    for (slide, q), group in c.groupby(["slide", "factor"]):
        assert q in (2, 3, 4) and sorted(group.fold) == list(range(5))
        assert group.n_b.sum() == {"GSE263333_E13": 2133, "humantonsil": 2492, "humanspleen": 2494}[slide]
        for run in group.run:
            assert set(MARKERS[slide]) <= set(panels[run]["hidden"])
    manifest = json.loads((ROOT / "data/gse293065_compact/manifest.json").read_text())
    donor = d[d.study == "donor"]
    groups = {s["sample_accession"]: s["donor_group"] for s in manifest["sections"]}
    assert len(set(groups.values())) == donor.unit.nunique() == 18 and donor.slide.nunique() == 25
    draw = set(np.array(manifest["genes"])[np.random.default_rng(20261230).choice(512, 154, replace=False)])
    seen = panels[donor.run.iloc[0]]
    assert len(seen["overlap"]) == 350 and len(seen["hidden"]) == 151
    assert set(seen["hidden"]) <= draw and not set(seen["overlap"]).intersection(draw)
    for r in donor.itertuples():
        assert panels[r.run] == seen and r.unit == groups[r.slide]
        assert set(r.source.split("+")) == {k for k, donor_id in groups.items() if donor_id != r.unit}
        assert r.n_eval == next(s["evaluation_spots"] for s in manifest["sections"]
                                if s["sample_accession"] == r.slide)


def test_operator_budgets_and_minimum_noise_from_source(evidence):
    d, _, panels = evidence
    config = obj("protocol.json")
    assert set(config["threads"].values()) == {1} and config["torch_threads"] == [1, 1]
    assert config["c1_guardrail"] and config["epochs"] == 60
    assert (d["rank"] >= d.retained_rank).all() and (d["rank"] <= d.dimension).all()
    for gain, defect, bound, flag in (("noise_gain", "defect", "error_bound", "certified"),
                                       ("fine_gain", "fine_defect", "fine_bound", "fine_certified")):
        computed = d[gain] * d.noise + d[defect] * d.radius + d.drift
        np.testing.assert_allclose(computed, d[bound], atol=1e-10)
        assert (d[flag] == (computed <= d.tolerance)).all()
    n = read("source_noise.csv.gz")
    assert len(n) == d.hidden.sum() and not n.duplicated(["run", "gene"]).any()
    assert (n.unconstrained <= n.minimum_source_noise + 1e-9).all()
    assert (n.source_feasible == (n.minimum_source_noise <= .05 + 1e-10)).all()
    assert (n.operator_and_source == (n.source_feasible & n.run.map(d.set_index("run").certified))).all()
    grouped = n.groupby("run")
    by_name = d.set_index("run").sort_index()
    assert (grouped.source_feasible.sum() == by_name.n_source_feasible).all()
    assert (grouped.operator_and_source.sum() == by_name.n_operator_and_source).all()
    ref = n.merge(d[["run", "noise_gain", "defect", "radius", "drift", "tolerance"]],
                  on="run", validate="m:1")
    least = ref.noise_gain * ref.minimum_source_noise + ref.defect * ref.radius + ref.drift
    np.testing.assert_allclose(ref.least_compatible_bound, least, atol=1e-10)
    assert ((least <= ref.tolerance).groupby(ref.run).sum() == by_name.n_compatible_at_any_noise).all()
    np.testing.assert_allclose(grouped.least_compatible_bound.min(), by_name.best_compatible_bound, atol=1e-10)
    np.testing.assert_allclose(grouped.minimum_source_noise.min(), by_name.min_source_noise, atol=1e-10)
    for name, labels in grouped.gene.agg(list).items():
        assert labels == panels[name]["hidden"]


def test_exact_paired_test_and_multiplicity_fixtures():
    assert exact_paired(np.zeros(6)) == 1.
    assert exact_paired([1., 2., 3., 4., 5., 6.]) == 2./64.
    assert exact_paired([1., 1., 0., 0.]) == .5
    np.testing.assert_allclose(holm([.05, .01, .04, .9]), [.12, .04, .12, .9])
    with pytest.raises(ValueError):
        exact_paired([1., np.nan])
    with pytest.raises(ValueError):
        holm([-1.])


def test_design_program_frontier_checks_every_prefix_and_noise_budget():
    grid = read("program_frontier.csv.gz")
    score = read("program_scores.csv.gz")
    groups = ["slide", "seed", "programs"]
    keys = groups + ["width"]
    assert len(grid) == 76_800 and len(score) == 1500
    assert set(grid.programs) == set(PROGRAMS) and set(grid.slide) == set(PAIRS)
    assert set(grid.seed) == set(SEEDS) and set(grid.width) == set(range(1, 257))
    assert not grid.duplicated(keys).any() and not score.duplicated(keys).any()
    assert (grid.groupby(groups).library_sha256.nunique() == 1).all()
    # This sharp empirical width holds in the specified dictionaries. The
    # duplicate and blind families above prevent a universal gene-count claim.
    assert (grid.identifiable == (grid.width >= grid.programs)).all()
    assert (grid["rank"] == np.minimum(grid.width, grid.programs)).all()
    assert (grid.operator_pass == (grid["bound"] <= .25)).all()
    resolved = grid[grid.identifiable]
    np.testing.assert_allclose(resolved.gain * .05, resolved["bound"], rtol=1e-10)
    paired = score.merge(grid, on=keys, suffixes=("", "_grid"), validate="1:1")
    assert len(paired) == 1500
    for k in ("library_sha256", "identifiable", "operator_pass", "gain", "bound"):
        assert (paired[k] == paired[k + "_grid"]).all()
    assert (score.feasible == (score.minimum_observation_noise <= .05 + 1e-10)).all()
    assert score.replay.sum() == 300 and (score.replay == (score.seed == 101)).all()
    assert score.loc[score.replay, "max_abs_diff"].eq(0.).all()
    assert np.isfinite(score[list(METRICS)]).all().all()
    assert not (score.operator_pass & score.feasible).any()


def test_program_scores_match_frozen_neural_inputs_and_summary(evidence):
    d, _, _ = evidence
    score = read("program_scores.csv.gz")
    x = d[d.study == "cross"].set_index("run")
    for k in ("allowed_sha256", "truth_sha256", "width", "slide", "seed", "n_scored", "n_eval"):
        assert (x.loc[score.run, k].to_numpy() == score[k].to_numpy()).all()
    threshold = read("program_thresholds.csv")
    assert len(threshold) == 300 and (threshold.first_identifiable_width == threshold.programs).all()
    summary = read("program_summary.csv")
    assert len(summary) == 20 and summary.n.eq(75).all()
    for r in summary.itertuples():
        a = score[(score.programs == r.programs) & (score.width == r.width)]
        assert a.operator_pass.sum() == r.operator_pass
        assert (a.operator_pass & a.feasible).sum() == r.both
        for k in ("r", "fine_r", "field_rms"):
            assert a.groupby("unit")[k].mean().mean() == pytest.approx(getattr(r, k), abs=1e-10)


def test_real_poison_proofs_bind_the_exact_design_predictions_and_weights(evidence):
    d, s, _ = evidence
    checks = obj("canaries.json")["real"]
    want = d[(d.study == "coarsen") | ((d.seed == 101) &
             ((d.study == "donor") | ((d.study == "cross") & (d.width == 256))))]
    assert len(checks) == 85 and set(checks) == set(want.run)
    scores = s.set_index(["run", "method"]).sort_index()
    for row in want.itertuples():
        item = checks[row.run]
        assert item["max_abs_diff"] == 0.0
        assert item["allowed_sha256"] == row.allowed_sha256
        assert item["design_sha256"] == row.design_sha256
        assert set(item["predictions"]) == set(METHODS) and set(item["parameters"]) == {GF, NO_GRAPH}
        for method, fingerprint in item["predictions"].items():
            assert fingerprint == scores.at[(row.run, method), "prediction_sha256"]
        for method, fingerprint in item["parameters"].items():
            assert fingerprint == scores.at[(row.run, method), "weights_sha256"]


def test_official_spamosaic_provenance_and_poison_retrain(evidence):
    d, s, _ = evidence
    audit = obj("baseline_provenance_audit.json")
    info = audit["official"]
    m2 = json.loads((ROOT / "results/m2/installations.json").read_text())
    assert info["upstream"] == m2["checkouts"]["spamosaic"]["origin"]
    assert info["git_sha"] == m2["checkouts"]["spamosaic"]["revision"]
    assert info["adapter_sha256"] == sha256((ROOT / "src/smfvi_ft/m2/native.py").read_bytes()).hexdigest()
    assert info["source_and_runtime"] == {
        k: v for k, v in m2["original_runtime_sha256"].items() if k.startswith("spamosaic/")}
    assert audit["parameters"] == PARAMS[MOSAIC]
    assert audit["m2_annoy"] == m2["spamosaic_neighbors"]
    expected = d[(d.study == "cross") & (d.width == 256)].set_index("run")
    fits = s[s.method == MOSAIC].set_index("run")
    assert len(fits) == audit["fits"] == len(audit["runs"]) == 75
    assert set(fits.index) == set(expected.index) == set(audit["runs"])
    assert len(audit["poison_replays"]) == audit["additional_poison_replays"] == 15
    assert fits.weights_sha256.str.fullmatch(HASH).all()
    for k, record in audit["runs"].items():
        for field in ("allowed_sha256", "design_sha256", "truth_sha256", "slide", "seed", "n_a", "n_b"):
            assert record[field] == expected.at[k, field]
        assert record["torch_threads"] == [1, 1] and set(record["threads"].values()) <= {1, None}
        assert fits.at[k, "weights_sha256"] == record["state_sha256"]
        assert fits.at[k, "prediction_sha256"] == record["score_input_sha256"]
        if record["seed"] == 101:
            poison = audit["poison_replays"][k]
            assert poison["max_abs_diff"] == 0.
            for part in ("input_sha256", "state_sha256", "prediction_sha256"):
                assert poison[part] == record[part]


def test_gene_scores_recover_macro_endpoints_on_the_same_variable_genes(evidence):
    d, s, panels = evidence
    genes = read("gene_scores.csv.gz")
    assert len(genes) == int(s.run.map(d.set_index("run").hidden).sum()) == 281_885
    assert not genes.duplicated(["run", "method", "gene"]).any()
    assert np.isfinite(genes[list(METRICS)]).all().all()
    assert (genes.groupby(["run", "gene"]).variable.nunique() == 1).all()
    for name, labels in genes[genes.method == GF].groupby("run").gene.agg(list).items():
        assert labels == panels[name]["hidden"]
    per_fit = genes[genes.variable].groupby(["run", "method"])
    check = s.set_index(["run", "method"]).sort_index()
    assert (per_fit.size() == check.n_scored).all()
    np.testing.assert_allclose(per_fit[list(METRICS)].mean(), check[list(METRICS)],
                               rtol=1e-8, atol=2e-9)
    assert (s.loc[s.method == MEAN, list(ENDPOINTS)] == 0.).all().all()
    assert np.max(np.abs(s[list(ENDPOINTS)].to_numpy())) <= 1.


def test_equal_weight_units_and_exact_sign_flip_family(evidence):
    _, s, _ = evidence
    group = ["study", "factor", "width", "method"]
    keys = [*group, "unit"]
    values = list(METRICS)
    by_slide = s.groupby([*keys, "slide"])[values].mean()
    units = by_slide.groupby(level=list(range(len(keys)))).mean()
    summary = units.groupby(level=list(range(len(group)))).mean()
    for file, fields, actual in (("assays.csv", [*keys, "slide"], by_slide), ("units.csv", keys, units),
                                 ("summary.csv", group, summary)):
        published = read(file).set_index(fields).sort_index()
        assert published.index.equals(actual.index)
        np.testing.assert_allclose(actual, published[values], rtol=1e-10, atol=2e-11)
    main = units.reset_index()
    main = main[(main.study == "cross") & (main.width == 256)]
    tests = read("paired_tests.csv")
    assert set(zip(tests.endpoint, tests.baseline, strict=True)) == set(product(ENDPOINTS, [RIDGE, MOSAIC]))
    assert len(tests) == 8
    rng = np.random.default_rng(20261231)
    ids = rng.integers(0, 6, size=(20_000, 6))
    for t in tests.itertuples():
        pivot = main.pivot(index="unit", columns="method", values=t.endpoint).sort_index()
        delta = (pivot[GF] - pivot[t.baseline]).to_numpy()
        assert t.n_specimens == len(delta) == 6 and t.sign_flips == 64
        assert t.difference == pytest.approx(delta.mean(), abs=2e-11)
        assert t.wins == int((delta > 0).sum())
        lo, hi = np.percentile(delta[ids].mean(1), [2.5, 97.5])
        np.testing.assert_allclose([t.ci_low, t.ci_high], [lo, hi], atol=2e-11)
        stats = [abs(np.dot(delta, sign)) for sign in product([1., -1.], repeat=6)]
        assert t.p_exact == sum(x >= abs(sum(delta))-1e-11 for x in stats) / 64
    ordered = tests.sort_values("p_exact")
    adjusted = np.minimum(1., np.maximum.accumulate(ordered.p_exact.to_numpy() * np.arange(8, 0, -1)))
    np.testing.assert_allclose(ordered.p_holm, adjusted, atol=1e-10)


def test_map_arrays_reproduce_per_fold_marker_correlations(evidence):
    d, _, _ = evidence
    maps = obj("marker_maps.json.gz")
    assert len(maps) == 8
    genes = read("gene_scores.csv.gz")
    wanted = set().union(*(v["runs"] for v in maps.values()))
    genes = genes[genes.run.isin(wanted)].set_index(["run", "method", "gene"])
    by_run = d.set_index("run")
    for name, item in maps.items():
        assert name == item["slide"] + "/" + item["gene"]
        xy = np.asarray(item["xy"])
        assert xy.shape[1] == 2 and np.isfinite(xy).all() and len(np.unique(xy, axis=0)) == len(xy)
        values = item["series"]
        assert {GF, RIDGE, "measured"} <= set(values)
        if item["study"] == "cross":
            assert len(xy) == 4096 and len(item["runs"]) == 1 and MOSAIC in values
        else:
            assert len(item["runs"]) == 5 and MOSAIC not in values
        for name in item["runs"]:
            indices = np.asarray(item["fold"]) == by_run.at[name, "fold"]
            assert indices.sum() == by_run.at[name, "n_eval"]
            y = np.asarray(values["measured"])[indices]
            np.testing.assert_allclose(y.mean(), 0., atol=1e-10)
            for method in set(values) - {"measured"}:
                x = np.asarray(values[method])[indices]
                true_r = 0. if min(np.std(x), np.std(y)) < 1e-10 else np.corrcoef(y, x)[0, 1]
                assert true_r == pytest.approx(genes.at[(name, method, item["gene"]), "r"], abs=1e-8)


def test_figure_8_vector_output_and_offline_explorer(evidence):
    d, _, _ = evidence
    svg = ElementTree.parse(STEM.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    text = " ".join(svg.getroot().itertext())
    for token in ("FIGURE 8", "SMFVI-GF", "VCAN", "MZB1", "Myh3", "Ridge", "SpaMosaic"):
        assert token in text
    pdf = STEM.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/Subtype /Type3" not in pdf and b"/Subtype /Image" not in pdf
    with Image.open(STEM.with_suffix(".png")) as png:
        assert png.width >= 3200 and png.height >= 3500
        assert all(abs(v - 300) < .1 for v in png.info["dpi"])
    html = (ROOT / "results/SMFVI_GF_Explorer.html").read_text()
    assert '<section id="tabM5" class="tab">' in html
    assert all(f'id="{name}-data"' in html for name in ("m2", "m4a", "m5"))
    for asset in ("style.css", "view.html", "explorer.js"):
        assert (ROOT / "scripts/m5_web" / asset).read_text() in html
    start = '<script type="application/json" id="m5-data">'
    assert html.count(start) == 1
    payload = json.loads(html.split(start, 1)[1].split("</script>", 1)[0])
    assert b64decode(payload["pdf"], validate=True) == pdf
    assert b64decode(payload["png"], validate=True) == STEM.with_suffix(".png").read_bytes()
    for name, content in payload["files"].items():
        path = (ROOT / name if name.endswith(".md") else ROOT / "formal" / name
                if name.endswith(".lean") else M5 / name)
        assert path.read_bytes() == content.encode()
    assert len(payload["phase"]) == 16 and all(len(v) == 520 for v in payload["phase"].values())
    assert len(payload["markers"]) == 8 and len(payload["physical"]) == 80
    assert len(payload["paired_tests"]) == 8 and len(payload["program_summary"]) == 20
    assert len(payload["designs"]) == 375
    expected = d[d.study == "cross"].set_index("run")
    sources = read("source_noise.csv.gz").groupby("run").gene.agg(list)
    assert all(len(cell) == 7 for grid in payload["phase"].values() for cell in grid)
    for row in payload["designs"]:
        assert row["hidden"] == sources[row["run"]]
        assert row["design_sha256"] == expected.at[row["run"], "design_sha256"]
        assert len(row["noise_floor"]) == 48
        assert min(row["noise_floor"]) == pytest.approx(expected.at[row["run"], "min_source_noise"], abs=1e-9)
    for name, values in payload["markers"].items():
        if "crop" in values:
            xy = np.asarray(obj("marker_maps.json.gz")[name]["xy"])
            dist = ((xy - np.quantile(xy, .25, axis=0))**2).sum(1)
            assert values["crop"] == np.argsort(dist, kind="stable")[:1024].tolist()


def test_report_regenerates_from_distributed_data_and_links_resolve():
    import re

    from smfvi_ft.m5.publication import material

    report = M5 / "REPORT.md"
    assert material() == report.read_text()
    for doc in (report, ROOT / "M5_PROTOCOL.md", ROOT / "README.md", ROOT / "PAPER_BLUEPRINT.md"):
        content = doc.read_text()
        assert "M5" in content
        for url in re.findall(r"\]\(([^)]+)\)", content):
            if not url.startswith(("https://", "http://", "#")):
                path = (doc.parent / url.split("#", 1)[0]).resolve()
                assert path.is_relative_to(ROOT) and path.is_file(), (doc, url)


def test_m5_release_file_digests():
    files = {}
    for line in (M5 / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT) and path not in files
        files[path] = digest
        assert sha256(path.read_bytes()).hexdigest() == digest
    expected = {ROOT / "formal/IdentifiabilityResolution.lean", ROOT / "M5_PROTOCOL.md"}
    expected.update(p for p in M5.iterdir() if p.suffix in {".md", ".gz", ".json", ".csv"})
    expected.update(STEM.with_suffix(ext) for ext in (".svg", ".pdf", ".png"))
    assert set(files) == expected
