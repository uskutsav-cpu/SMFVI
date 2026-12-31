"""M5b add-on gates. The original tests/test_smfvi_ft_integrity.py is checksum-frozen."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
import sys
from dataclasses import replace
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
RESULTS = ROOT / "results"

from smfvi_ft import SMFVI_GF
from smfvi_ft import smfvi_fast_ops as ops
from smfvi_ft.m5.certificate import panel_certificate
from smfvi_ft.m5.design import SCENARIO
from smfvi_ft.m5.panels import digest
from smfvi_ft.m5b.analysis import CONTRAST, RUNS, STATS, read_json, signed_rank
from smfvi_ft.m5b.data import FACTORS, MARKERS, SEEDS, TISSUES, WIDTHS, synthetic_case
from smfvi_ft.m5b.fit import GF, MODELS, ORIGINAL, checked_fit, preflight
from smfvi_ft.m5b.scoring import ENDPOINTS, landmarks


def test_m5b_zero_leakage_canary():
    for q in (2, 3):
        case = synthetic_case(factor=q)
        n = len(case.b.xy)
        allowed = case.release(8)
        clean = preflight(allowed)
        poisoned = case.poison(8)
        assert (poisoned.b.raw[:, 8:].toarray() == np.full((n, 8), 1e6)).all()
        reduced = replace(case.b, names=case.b.names[7::-1], raw=case.b.raw[:, 7::-1])
        assert preflight(replace(case, b=reduced).release(8)) == clean
        x, pred, proof = checked_fit(case, 8, clean, epochs=3)
        assert proof["max_abs_diff"] == 0.0
        assert proof["predictions"] == proof["replay_predictions"]
        assert proof["parameters"] == proof["replay_parameters"]
        assert set(proof["parameters"]) == {GF, ORIGINAL}
        assert set(proof["predictions"]) == set(MODELS)
        assert all(v.dtype == np.float32 and not v.flags.writeable for v in pred.values.values())
        assert np.var(pred.values[GF]) > 0
        assert proof["anchor_max_abs_sum"] == 0.
        assert all(proof[k] > 0 for k in ("detail_rms", "nuisance_rms", "c1_active"))
        expected = panel_certificate(a_x=x.a_x, b_x=x.b_x, a_y=x.a_y, a_xy=x.a_xy, b_xy=x.b_xy,
                                     a_pitch=x.a_pitch, b_pitch=x.b_pitch, overlap=x.panel.overlap,
                                     hidden=x.panel.hidden, **SCENARIO)
        assert expected == clean["certificate"]
        # A positive control makes the receipt sensitive to a real B observation.
        changed = x.b_x.copy()
        changed[0, 0] += 5
        assert preflight(replace(x, b_x=changed)) != clean


def test_registered_bridge_anchor_guard_and_graph_scope():
    x = synthetic_case().release(8)
    head = SMFVI_GF.registered_superres(8, 8)
    assert isinstance(head.field, SMFVI_GF) and head.field.c1_guardrail
    kwargs = dict(coords_coarse_um=x.a_xy, coords_fine_um=x.b_xy,
                  sigma_coarse_um=x.a_pitch, sigma_fine_um=x.b_pitch,
                  x_coarse_ov=x.a_x, x_coarse_unmeas=x.a_y, x_fine_ov=x.b_x, seed=101)
    pair = head.prepare(**kwargs)
    alternative = head.prepare(**dict(kwargs, x_coarse_ov=x.a_x[:, ::-1], x_coarse_unmeas=x.a_y + 3))
    assert pair.target.graph_sha256 == alternative.target.graph_sha256
    assert torch.equal(pair.target.walked, alternative.target.walked)
    assert not torch.equal(pair.source.walked, alternative.source.walked)
    assert 0. < pair.target.w_c1.mean() < 1.
    with torch.inference_mode():
        head.eval()
        obs = head(pair.target)
        assert torch.equal(obs["mean"], obs["b_coarse"] + obs["h_fine"] + obs["tau_c2nl"])
        flipped = head(replace(pair.target, exposure=-pair.target.exposure))
        assert torch.count_nonzero(obs["tau_c2nl"] + flipped["tau_c2nl"]) == 0
        unsupported = head(replace(pair.target, w_c1=torch.zeros_like(obs["w_c1"])))
        assert torch.equal(unsupported["mean"], unsupported["b_coarse"])
        flat = head(replace(pair.target, walked=pair.target.macro))
        assert not torch.count_nonzero(flat["h_fine"])
    with pytest.raises(ValueError):
        head.prepare(**dict(kwargs, sigma_fine_um=0.))


def test_m5b_sparse_band_and_registered_bins():
    xy = (np.indices((48, 48)).reshape(2, -1).T.astype(np.float32) + .5) * 25
    obs = np.random.default_rng(106).normal(size=(len(xy), 8)).astype(np.float32)
    p = ops.coupled_walk(xy, obs, 25.)
    assert sparse.isspmatrix_csr(p) and p.dtype == np.float32
    assert p.nnz <= (2 * ops.K + 1) * len(xy)
    np.testing.assert_allclose(np.asarray(p.sum(1)), 1., atol=3e-7)
    assert (p != ops.coupled_walk(xy, obs[::-1], 25.)).nnz > len(xy)
    s = ops.lattice(xy, 25.)
    assert not (s - s.T).nnz and s.nnz <= 5 * len(xy)
    # Mid-frequency axial mode passes the 3x cutoff and fails the 2x cutoff.
    xx = xy[:, 0] / 25.
    waves = np.cos(np.pi * xx[:, None] * np.array([0., 4., 20., 34.]) / 48.)
    for q, expected in ((2, [0., 0., 0., 1.]), (3, [0., 0., 1., 1.])):
        centers, group = ops.bins(xy, 25. * q)
        assert len(centers) == len(xy) // (q*q)
        assert (np.diff(group.indptr) == q*q).all() and (group.getnnz(axis=0) == 1).all()
        gain = np.linalg.norm(ops.fine_band(s, waves, q), axis=0) / np.linalg.norm(waves, axis=0)
        np.testing.assert_allclose(gain, expected, atol=.04)


def test_m5b_registered_superres_complete_and_honest():
    t = pd.read_csv(RESULTS / RUNS, float_precision="round_trip")
    stats = read_json(RESULTS / STATS)
    cert = pd.read_csv(RESULTS / CONTRAST)
    expected = set(product(TISSUES, (2, 3), (.20, .40), range(5), (101, 202, 303), MODELS))
    keys = ["tissue", "factor", "p_ov", "fold", "seed", "model"]
    assert len(t) == 720 and set(t[keys].itertuples(index=False, name=None)) == expected
    assert stats["designs"] == t.run.nunique() == 180 and stats["evaluations"] == len(t)
    assert not t.isna().any().any() and np.isfinite(t.select_dtypes("number")).all().all()
    assert t.max_abs_diff.eq(0).all() and stats["max_abs_diff"] == 0.
    assert (t.width + t.hidden == 200).all() and (t.n_scored <= t.hidden).all()
    assert (t.p_ov == t.width / 200).all() and (t.n_landmarks == 160).all()
    assert (t.coarse_um == t.factor * t.native_um).all()
    assert (t[["rmse", "rho_fine", "h0_w1", "h1_w1"]] >= 0).all().all()
    assert t[["spatial_r", "fine_r", "within_r", "partial_r", "common_r"]].abs().le(1).all().all()
    for name in ("allowed_sha256", "design_sha256", "truth_sha256", "landmarks_sha256"):
        assert t.groupby("run")[name].nunique().eq(1).all()
    assert t.groupby(["tissue", "fold", "seed"]).landmarks_sha256.nunique().eq(1).all()
    for path, h in stats["sha256"].items():
        assert sha256((RESULTS / path).read_bytes()).hexdigest() == h
    assert not cert.isna().any().any() and np.isfinite(cert.select_dtypes("number")).all().all()
    old = cert[(cert.study == "M5_unregistered") & (cert.designs == 375)].iloc[0]
    assert (old.operator_pass, old.gene_designs, old.certified) == (361, 18000, 0)
    assert (round(old.ridge_r, 3), round(old.gf_r, 3)) == (.330, .252)
    assert round(stats["unregistered_r_at_256"]["SpaMosaic"], 3) == .250
    # Check exact paired Wilcoxon independently from the 720 native run rows.
    assert len(stats["groups"]) == 24
    for group in stats["groups"]:
        tissue, q, width = (group[k] for k in ("tissue", "factor", "width"))
        sel = t[t.factor == q]
        if tissue != "all":
            sel = sel[sel.tissue == tissue]
        if width:
            sel = sel[sel.width == width]
        assert group["designs"] == sel.run.nunique()
        unit = "tissue" if tissue == "all" else "fold"
        assert group["unit"] == unit
        expected_markers = MARKERS.get(tissue, ())
        means = sel.groupby("model")[list(ENDPOINTS)].mean()
        for model, values in group["models"].items():
            for metric in ENDPOINTS:
                assert values[metric] == pytest.approx(means.loc[model, metric], abs=1e-12)
            assert set(values["marker_r"]) == set(expected_markers)
            for gene in expected_markers:
                a = [json.loads(v)[gene] for v in sel[sel.model == model].marker_r]
                assert np.isfinite(a).all() and values["marker_r"][gene] == pytest.approx(np.mean(a))
        tests = pd.DataFrame(group["paired"])
        assert len(tests) == 3 * (len(ENDPOINTS) + len(expected_markers))
        assert np.isfinite(tests[["ci_low", "ci_high", "difference", "p_holm", "p_wilcoxon"]]).all().all()
        assert (tests.ci_low <= tests.ci_high).all()
        assert tests.p_holm.between(0, 1).all() and tests.n_pairs.eq(5 if unit == "fold" else 3).all()
        for endpoint, family in tests.groupby("endpoint"):
            f = family.sort_values("p_wilcoxon")
            assert set(f.baseline) == set(MODELS[:-1])
            adjusted = np.minimum(1., np.maximum.accumulate(f.p_wilcoxon.to_numpy() * [3, 2, 1]))
            np.testing.assert_allclose(f.p_holm, adjusted)
            if endpoint == "spatial_r":
                units = sel.groupby([unit, "model"]).spatial_r.mean().unstack()
                for row in f.itertuples():
                    delta = units[GF] - units[row.baseline]
                    assert row.difference == pytest.approx(delta.mean(), abs=1e-12)
                    assert row.p_wilcoxon == wilcoxon(delta, method="exact").pvalue
                    draws = np.random.default_rng(20261231).integers(0, len(units), (20000, len(units)))
                    ci = np.quantile(delta.to_numpy()[draws].mean(1), [.025, .975])
                    np.testing.assert_allclose(ci, [row.ci_low, row.ci_high], atol=1e-12)
    primary = [r for g in stats["groups"] if g["tissue"] != "all" and g["width"]
               for r in g["paired"] if r["endpoint"] == "spatial_r"]
    assert len(primary) == 36
    ordered = sorted(primary, key=lambda r: r["p_wilcoxon"])
    raw = np.array([r["p_wilcoxon"] for r in ordered])
    adjusted = np.minimum(1., np.maximum.accumulate(raw * np.arange(36, 0, -1)))
    np.testing.assert_allclose([r["p_holm_36"] for r in ordered], adjusted)
    assert signed_rank([1., -1., 0., 0., 1.]) == (2., 1.)


def test_m5b_real_replays_and_operating_points():
    plans = read_json(RESULTS / "m5b/pretraining.json.gz")
    fits = read_json(RESULTS / "m5b/evidence.json.gz")
    rows = pd.read_csv(RESULTS / RUNS, float_precision="round_trip").set_index(["run", "model"])
    contrast = pd.read_csv(RESULTS / CONTRAST)
    assert len(plans) == 180 and set(plans) == set(fits)
    for name, plan in plans.items():
        proof = fits[name]["canary"]
        evidence = fits[name]["evidence"]
        before = plan["preflight"]
        check = before["certificate"]
        assert proof["max_abs_diff"] == proof["anchor_max_abs_sum"] == 0.
        assert proof["allowed_sha256"] == before["allowed_sha256"]
        assert proof["design_sha256"] == check["design_sha256"]
        assert proof["predictions"] == proof["replay_predictions"]
        assert proof["parameters"] == proof["replay_parameters"]
        assert proof["inverse_sha256"] == proof["replay_inverse_sha256"]
        assert all(len(v) == 64 for v in (proof["graph_a"], proof["graph_b"], *proof["parameters"].values()))
        assert proof["epochs"] == 60 and 0 < proof["c1_mean"] <= 1
        assert proof["detail_rms"] > 0 and proof["nuisance_rms"] > 0
        assert len(before["overlap"]) == plan["width"]
        hidden = check["hidden_genes"]
        assert len(set(hidden + before["overlap"])) == len(hidden) + plan["width"] == 200
        assert set(MARKERS[plan["tissue"]]) <= set(hidden) == set(check["source_check"])
        assert check["rcond"] == .025 and all(check[k] == v for k, v in SCENARIO.items())
        assert check["certified"] == (check["error_bound"] <= .25)
        assert check["error_bound"] == pytest.approx(check["defect"] + .05 * check["noise_gain"])
        for record in check["source_check"].values():
            assert record["feasible"] == (record["minimum_noise"] <= .05+1e-10)
            assert record["operator_and_source"] == (record["feasible"] and check["certified"])
            assert record["least_compatible_bound"] == pytest.approx(
                check["defect"] + record["minimum_noise"] * check["noise_gain"])
        assert plan["source"]["min_gap_um"] > plan["native_um"]
        assert 0 < plan["source"]["measured_count"] < plan["source"]["native_count"]
        assert len(evidence["inverse_rmse"]) == len(hidden) == evidence["n_scored"]
        assert np.isfinite(evidence["inverse_rmse"]).all() and all(evidence["valid"])
        assert evidence["reference_bars"][0] == 159 and evidence["reference_bars"][1] > 0
        for model in MODELS:
            row = rows.loc[(name, model)]
            assert proof["predictions"][model] == row.prediction_sha256
            assert before["allowed_sha256"] == row.allowed_sha256
            assert check["design_sha256"] == row.design_sha256
            assert evidence["truth_sha256"] == row.truth_sha256
            assert evidence["landmarks_sha256"] == row.landmarks_sha256
            scores = evidence["genes"][model]
            assert row.rho_fine == pytest.approx(sum(scores["energy"]) / sum(evidence["truth_energy"]))
            for key in ("spatial_r", "partial_r", "within_r", "fine_r", "rmse"):
                assert np.isfinite(scores[key]).all() and len(scores[key]) == len(hidden)
                assert row[key] == pytest.approx(np.mean(scores[key]), abs=1e-12)
            for marker, r in json.loads(row.marker_r).items():
                assert scores["spatial_r"][hidden.index(marker)] == r
    for q in FACTORS:
        rows_q = contrast[(contrast.study == "M5b_registered") & (contrast.factor == str(q))]
        assert len(rows_q) == 12
        for row in rows_q.itertuples():
            keys = [key for key, p in plans.items() if p["factor"] == q and row.tissue in ("all", p["tissue"])
                    and row.certificate_panel in ("40/80", str(p["width"]))]
            checks = [plans[key]["preflight"]["certificate"] for key in keys]
            g = [v for c in checks for v in c["source_check"].values()]
            assert row.designs == len(checks) and row.gene_designs == len(g)
            assert row.operator_pass == sum(c["certified"] for c in checks)
            assert row.certified == sum(v["operator_and_source"] for v in g)
            assert row.certified_fraction == row.certified / len(g)
            assert row.median_bound == pytest.approx(np.median([c["error_bound"] for c in checks]))
            assert row.min_compatible_bound == pytest.approx(min(v["least_compatible_bound"] for v in g))
            errors = [x for key in keys for x in fits[key]["evidence"]["inverse_rmse"]]
            assert row.median_inverse_rmse == pytest.approx(np.median(errors))


def test_m5b_poison_before_panel_selection_and_binning(monkeypatch):
    """Recreate the native section with poisoned query rows before choosing any genes."""
    from smfvi_ft.m2.data import input_dir
    from smfvi_ft.m5b import data as study

    for tissue in TISSUES:
        if tissue != TISSUES[0] and not (input_dir() / tissue / "rna.npz").is_file():
            continue
        section = study.native(tissue)
        fold, seed = 1, SEEDS[-1]
        clean = list(study.cases(tissue, fold, seed))
        query = np.flatnonzero(section.folds == fold)
        others = np.flatnonzero(section.folds != fold)
        for width in WIDTHS:
            query_b = clean[0].poison(width).b
            np.testing.assert_array_equal(query_b.xy, section.xy[query])
            combined = sparse.vstack((section.raw[others], query_b.raw), format="csr")
            raw = combined[np.argsort(np.r_[others, query])]
            native_poison = replace(section, raw=raw)
            with monkeypatch.context() as patch:
                patch.setattr(study, "native", lambda _tissue, data=native_poison: data)
                replay = list(study.cases(tissue, fold, seed))
            assert len(replay) == len(clean) == 2
            for c, r in zip(clean, replay, strict=True):
                assert (r.b.read(c.panel(width).hidden) == 1e6).all()
                assert r.names == c.names and r.audit == c.audit
                assert preflight(r.release(width)) == preflight(c.release(width))


def test_m5b_native_masks_spatial_guards_and_matched_landmarks():
    from smfvi_ft.m2.data import input_dir, mux_archive
    from smfvi_ft.m5b.data import cases, native, partition

    plans = read_json(RESULTS / "m5b/pretraining.json.gz")
    records = read_json(RESULTS / "m5b/evidence.json.gz")
    totals = dict(zip(TISSUES, (2133, 2492, 2494), strict=True))
    with np.load(RESULTS / "m5b/marker_maps.npz", allow_pickle=False) as z:
        for t in TISSUES:
            for q, w in product(FACTORS, WIDTHS):
                key = f"{t}_q{q}_m{w}"
                xy, maps, folds = (z[key + x] for x in ("_xy", "_values", "_fold"))
                assert maps.shape == (totals[t], len(MARKERS[t]), 5)
                assert np.isfinite(maps).all() and len(np.unique(xy, axis=0)) == totals[t]
                np.testing.assert_array_equal(xy, z[f"{t}_q2_m40_xy"])
                np.testing.assert_array_equal(maps[:, :, 0], z[f"{t}_q2_m40_values"][:, :, 0])
                for f in range(5):
                    name = f"{key}_f{f}_s101"
                    p = plans[name]
                    subset = maps[folds == f]
                    e = records[name]["evidence"]
                    ids = landmarks(xy[folds == f], p["native_um"], 101)
                    assert np.array_equal(e["landmark_ids"], ids)
                    assert digest(xy[folds == f][ids]) == e["landmarks_sha256"]
                    for j, gene in enumerate(MARKERS[t]):
                        for i, model in enumerate(MODELS, 1):
                            r = np.corrcoef(subset[:, j, 0], subset[:, j, i])[0, 1]
                            assert r == pytest.approx(records[name]["metrics"][model]["marker_r"][gene],
                                                     abs=1e-5)
            # Human raw files are external M2 measurements. E13 always ships in the repo.
            if t != TISSUES[0] and not (input_dir() / t / "rna.npz").is_file():
                continue
            section = native(t)
            for f in range(5):
                for c in cases(t, f, 101):
                    tr, va, gap = partition(section, f, c.factor)
                    assert gap > c.pitch
                    assert not np.intersect1d(tr, va).size
                    if t == TISSUES[0]:
                        split, _ = mux_archive(f)
                        assert set(map(tuple, section.xy[tr]/50 - .5)) <= set(map(tuple, split["train"]))
                    a, b = c.release(40), c.release(80)
                    assert a.panel.overlap + a.panel.hidden == b.panel.overlap + b.panel.hidden
                    np.testing.assert_array_equal(a.b_x, b.b_x[:, :40])
                    assert not (set(map(tuple, ops.grid(a.b_xy, a.a_pitch))) &
                                set(map(tuple, ops.grid(a.a_xy, a.a_pitch))))
                    for x in (a, b):
                        name = f"{t}_q{c.factor}_m{len(x.panel.overlap)}_f{f}_s101"
                        assert x.fingerprint() == plans[name]["preflight"]["allowed_sha256"]
                        assert c.audit == plans[name]["source"]
            # Full measurement-to-estimator replay for one current real split per tissue.
            c = next(cases(t, 0, SEEDS[0]))
            name = f"{t}_q2_m40_f0_s101"
            assert preflight(c.release(40)) == plans[name]["preflight"]
            _, _, receipt = checked_fit(c, 40, plans[name]["preflight"])
            assert receipt == records[name]["canary"]


def test_m5b_offline_explorer_and_vector_figure():
    from base64 import b64decode
    from xml.etree import ElementTree

    from PIL import Image

    files = {}
    for line in (RESULTS / "m5b/SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        assert name not in files and (ROOT / name).resolve().is_relative_to(ROOT)
        assert sha256((ROOT / name).read_bytes()).hexdigest() == checksum
        files[name] = checksum
    assert set(files) == {
        "M5B_PROTOCOL.md", *("results/" + k for k in (RUNS, STATS, CONTRAST)),
        *("results/m5b/" + k for k in ("evidence.json.gz", "pretraining.json.gz", "marker_maps.npz")),
        *("results/figures/fig8b_m5b_registered_superres." + ext for ext in ("pdf", "png", "svg")),
    }
    stem = RESULTS / "figures/fig8b_m5b_registered_superres"
    svg = ElementTree.parse(stem.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    text = " ".join(svg.getroot().itertext())
    for phrase in ("FIGURE 8b", "GSE263333", "Tonsil", "Spleen", "IGKC", "Myh3", "Panel ridge",
                   "Original SMFVI", "SMFVI-GF SuperRes", "Fine energy", "Nyquist", "Both checks"):
        assert phrase in text
    pdf = stem.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/Subtype /Type3" not in pdf and b"/Subtype /Image" not in pdf
    with Image.open(stem.with_suffix(".png")) as png:
        assert png.size == (2400, 3150) and all(abs(v - 300) < .1 for v in png.info["dpi"])
        png.verify()
    html = (RESULTS / "SMFVI_GF_Explorer.html").read_text()
    assert '<section id="tabM5b" class="tab">' in html and "location.hash === '#tabM5b'" in html
    for asset in ("style.css", "view.html", "explorer.js"):
        assert (ROOT / "scripts/m5b_web" / asset).read_text() in html
    start = '<script type="application/json" id="m5b-data">'
    assert html.count(start) == 1
    payload = json.loads(html.split(start, 1)[1].split("</script>", 1)[0])
    for ext in ("png", "pdf"):
        assert b64decode(payload["figure"][ext], validate=True) == stem.with_suffix("."+ext).read_bytes()
    for name in (RUNS, STATS, CONTRAST):
        assert payload["files"][name].encode() == (RESULTS / name).read_bytes()
    with np.load(RESULTS / "m5b/marker_maps.npz", allow_pickle=False) as maps:
        assert len(payload["maps"]) == 12
        for key, fields in payload["maps"].items():
            assert b64decode(fields["values"], validate=True) == maps[key + "_values"].astype("<f4").tobytes()
            ids = np.array(fields["ids"])
            coords = (np.column_stack((ids % 50, ids // 50)) + .5) * fields["pitch"]
            np.testing.assert_array_equal(coords, maps[key + "_xy"])
            np.testing.assert_array_equal(fields["folds"], maps[key + "_fold"])
