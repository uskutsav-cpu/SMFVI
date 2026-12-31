"""Independent checks of the scored release, including checksums when caches are mounted."""
from __future__ import annotations

from collections import Counter
import base64
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from smfvi_ft.m2.audit import ADAPTER, IMPLEMENTATION
from smfvi_ft.m2.cache import file_sha, load_oof, load_patient_gp, load_patients
from smfvi_ft.m2.evaluation import (EXTERNAL, GF, MAIN, METRICS, PATIENT_GF, PHASE4,
                                    holm, paired_references, paired_stat)
from smfvi_ft.m2.protocol import (CACHE, DEV, MODELS, MUX, PAIRED, PARAMS, PATIENT_SEEDS, SEEDS,
                                  models_for, plan)
RES = ROOT / "results/m2"


def read_json(name):
    return json.loads((RES / name).read_text())


def frame(name):
    return pd.read_csv(RES / (name + ".csv"))


def test_attested_official_installations_and_unchanged_legacy_records():
    registry = json.loads((ROOT / "baselines_registry.json").read_text())
    old = json.loads((ROOT / "results/m1/baseline_provenance_audit.json").read_text())
    from hashlib import sha256
    old.pop("m3_official_external_audit", None)
    assert sha256(json.dumps(old, indent=2).encode()).hexdigest() == registry["retained_m1_sha256"]
    assert registry["records"][:len(old["records"])] == old["records"]
    records = {r["baseline_id"]: r for r in registry["records"] if r.get("milestone") == "M2"}
    assert set(records) == set(MODELS)
    assert len({r["family"] for r in records.values()}) == 5
    assert registry["summary"]["tier_counts"]["official_external_package"] == 8
    assert registry["artifact_index_sha256"] == file_sha(RES / "artifact_index.csv")
    receipt = read_json("smoke_receipts.json")
    assert set(receipt) == set(ADAPTER)
    repeat = frame("smoke_repeat").set_index("route")
    assert set(repeat.index) == set(receipt) and repeat.index.is_unique
    assert (repeat.payload_sha256 == repeat.repeat_payload_sha256).all()
    sources = read_json("installations.json")
    assert len(sources["checkouts"]) == 5
    backend = sources["spamosaic_neighbors"]
    assert backend["name"] == "annoy" and backend["version"] == "1.17.3"
    assert backend["neighbors"] == 10 and backend["queries"] == 25
    assert set(backend["metrics"]) == {"manhattan", "euclidean"}
    assert re.fullmatch("[a-f0-9]{64}", backend["binary_sha256"])
    assert {d["name"] for d in sources["distributions"]} == {"scvi-tools", "mofapy2"}
    assert all(d["python_files"] > 20 for d in sources["distributions"])
    index = frame("artifact_index")
    for key, rec in receipt.items():
        model = rec["model"]
        for col in ("model", "input_sha256", "payload_sha256", "runtime_sha256"):
            assert repeat.loc[key, col] == rec[col]
        r = records[model]
        assert r["provenance_tier"] == "official_external_package"
        assert r["official_package_installed"] and r["actually_imports_official_package"]
        assert r["parameters"] == PARAMS[model]
        assert r["smoke_parameters"] == rec["parameters"]
        assert r["verified_fits"] == len(index[index.model == model])
        assert rec["smoke"] and rec["state_arrays"] > 0
        assert rec["implementation"] == r["implementation"] == IMPLEMENTATION[model]
        assert rec["adapter_sha256"] == file_sha(ROOT / "src/smfvi_ft/m2" / ADAPTER[key])
        assert rec["source_sha256"] == r["implementation_sha256"]
        assert rec["threads"]["torch"] == rec["threads"]["torch_interop"] == 1
        assert set(rec["threads"].values()) <= {1, None}
        assert min(rec["latent_shape"] + rec["prediction_shape"]) > 0
    assert records["totalVI"]["protocol"] == "reverse_direction_stress_test"
    assert "spatial_readout" in records["scVI"]["protocol"]
    assert all("ridge_probe" in records[k]["protocol"] for k in ("SpatialGlue", "SpatialGlue_3M", "MISO"))


def test_complete_cache_ledger_and_restored_networks():
    ledger = frame("artifact_index")
    assert Counter(ledger.task) == {"paired": 1750, "integration": 75, "patient": 10, "patient_gp": 250}
    assert ledger.path.nunique() == len(ledger)
    assert all(p.startswith("archives/m2/") and ".." not in Path(p).parts for p in ledger.path)
    assert (ledger.threads == 1).all() and ledger.n_state.gt(0).all() and ledger.dim.gt(0).all()
    assert ledger[ledger.task == "integration"].n_query.eq(0).all()
    assert ledger[ledger.task != "integration"].n_query.gt(0).all()
    assert ledger[ledger.task == "paired"].matched_reference.sum() == 710
    assert ledger.readout_max_error.dropna().lt(2e-5).all()
    probe = read_json("smoke_receipts.json")["SpaMosaic"]["annoy_probe_sha256"]
    assert re.fullmatch("[a-f0-9]{64}", probe)
    assert ledger.annoy_probe_sha256.notna().sum() == 365
    assert ledger.loc[ledger.model == "SpaMosaic", "annoy_probe_sha256"].eq(probe).all()
    for k in ("input_sha256", "payload_sha256", "adapter_sha256", "source_sha256", "sha256"):
        assert ledger[k].str.fullmatch("[0-9a-f]{64}").all()
    rows = ledger[ledger.task != "patient_gp"]
    keys = ["dataset", "fold", "model", "seed"]
    assert set(map(tuple, rows[keys].to_numpy())) == set(plan())
    gp = ledger[ledger.task == "patient_gp"]
    assert gp.section.nunique() == 25 and gp.groupby(["section", "dataset"]).seed.nunique().eq(5).all()
    assert set(gp.seed) == set(PATIENT_SEEDS)
    net = ledger[ledger.model != "MEFISTO"]
    restored = frame("checkpoint_replay")
    assert len(restored) == len(net) == 1470
    joined = net.merge(restored, on=keys+["payload_sha256"], validate="one_to_one")
    assert len(joined) == len(net)
    assert (joined.latent_columns == joined.dim).all()
    assert joined.latent_max_error.lt(2e-5).all()
    assert joined.prediction_max_error.dropna().lt(2e-5).all()
    assert (joined.n_rows == joined.n_query.where(joined.n_query > 0, joined.n_train)).all()


def test_frozen_references_and_routed_section_estimates():
    for name, value in read_json("reference_hashes.json").items():
        assert file_sha(ROOT / name) == value
    off = frame("official_runs")
    assert len(off) == 1750 and off.matched_reference.sum() == 710
    assert off.groupby(["tissue", "family", "seed"]).fold.nunique().eq(5).all()
    for t in PAIRED:
        sel = off[off.tissue == t]
        assert set(sel.model) == set(models_for(t))
        assert set(sel.seed) == set(SEEDS)
    assert set(off.family) == set(EXTERNAL)
    raw = frame("paired_runs")
    cols = ["tissue", "model", "fold", "seed"]
    a = paired_references().set_index(cols)[METRICS].sort_index()
    b = raw[raw.source == "Phase 4 cache"].set_index(cols)[METRICS].sort_index()
    pd.testing.assert_frame_equal(a, b, rtol=1e-11, atol=1e-12)
    assert raw.groupby("family").size().eq(142).all()
    assert raw.groupby("family").fine_h1_w1.count().eq(54).all()
    sec = frame("paired_sections")
    assert len(sec) == 112
    assert set(sec[sec["set"] == "development"].tissue) == set(DEV)
    summary = frame("paired_summary")
    for subgroup, tissues in (("untouched_12_all", PAIRED[2:]), ("touched_2_dev", DEV),
                              ("full_14_all", PAIRED)):
        for weighting in ("matched", "seed17"):
            v = raw[raw.tissue.isin(tissues)]
            if weighting == "seed17":
                v = v[v.seed == 17]
            actual = v.groupby(["tissue", "family"])[METRICS].mean().groupby(level="family").mean()
            expected = summary[(summary.weighting == weighting) & (summary.cohort == subgroup)]
            expected = expected.set_index("family")[METRICS].sort_index()
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-11, atol=1e-12)
    tests = frame("paired_tests")
    assert len(tests) == 20 and tests.n.eq(12).all()
    assert np.allclose(holm(tests.p_flip), tests.p_holm)
    pairs = frame("paired_contrast_sections")
    assert len(pairs) == 20 * 12
    for r in tests.itertuples():
        assert r.metric in MAIN
        subset = raw[(raw["set"] == "untouched") & raw.family.isin([GF, r.family])]
        common = subset.pivot(index=["tissue", "fold", "seed"], columns="family", values=r.metric).dropna()
        assert len(common) == r.paired_runs == 124 - r.omitted_runs
        assert r.omitted_runs == int(r.metric != "rmse" and r.family == "MEFISTO")
        p = common.groupby(level=0).mean()
        actual = pairs[(pairs.metric == r.metric) & (pairs.family == r.family)].set_index("tissue")
        assert len(actual) == 12 and actual.n_runs.sum() == len(common)
        assert np.allclose(actual.loc[p.index, "gf"], p[GF]) and np.isclose(r.gf_mean, p[GF].mean())
        assert np.allclose(actual.loc[p.index, "external"], p[r.family]) and np.isclose(r.external_mean, p[r.family].mean())
        stats = paired_stat(p[GF] - p[r.family], lower=r.metric == "rmse")
        for f in ("gf_minus_method", "ci95_low", "ci95_high", "p_flip", "gf_wins"):
            assert np.isclose(stats[f], getattr(r, f), atol=1e-10)


def test_marker_maps_are_full_oof_and_numerically_aligned():
    table = frame("markers")
    assert len(table) == 70 and table.seed.eq(17).all()
    with np.load(RES / "marker_maps.npz", allow_pickle=False) as maps:
        for r in table.itertuples():
            prefix = f"{r.tissue}__{r.gene}__"
            a, b = maps[prefix+"truth"].astype(float), maps[prefix+r.model].astype(float)
            assert len(a) == r.n == len(maps[r.tissue+"__xy"])
            assert np.isclose(np.corrcoef(a, b)[0, 1], r.r, atol=1e-9)
            assert np.isclose(np.mean((a-b)**2)**.5, r.rmse, atol=1e-9)
    embryo = table[(table.tissue == MUX) & (table.gene == "Myh3") & (table.model == GF)]
    assert embryo.n.item() == 2133 and abs(embryo.r.item() - .598791074116585) < 1e-9
    gf = frame("paired_sections").query("model == @GF and tissue == @MUX").iloc[0]
    assert np.isclose(gf.fine_energy_ratio, .395323, atol=1e-6)
    assert np.isclose(gf.fine_h1_w1, 5.700064, atol=1e-6)


def test_patient_macro_and_integration_guardrails():
    raw = frame("patient_runs")
    assert len(raw) == 900
    assert raw.sample_accession.nunique() == 25 and raw.donor_group.nunique() == 18
    prior = pd.read_csv(PHASE4 / "patient_scaling/gse293065_matched_epoch_scaling.csv")
    keys = ["sample_accession", "protocol", "donor_group", "seed"]
    old = prior[prior.model == PATIENT_GF].set_index(keys).rmse.sort_index()
    # Unseeded controls introduce missing values in the shared CSV seed column.
    frozen = raw.loc[raw.model == PATIENT_GF].copy()
    assert frozen.seed.notna().all() and frozen.seed.mod(1).eq(0).all()
    frozen["seed"] = frozen.seed.astype(prior.seed.dtype)
    new = frozen.set_index(keys).rmse.sort_index()
    pd.testing.assert_series_equal(old, new)
    for protocol, rmse in (("contiguous", .3309), ("tile_holdout", .3144)):
        part = raw[raw.protocol == protocol]
        section = part.groupby(["model", "donor_group", "sample_accession"]).rmse.mean()
        by_patient = section.groupby(level=[0, 1]).mean()
        observed = by_patient.groupby(level=0).mean()
        assert abs(observed.loc[PATIENT_GF] - rmse) < 5e-5
        summary = frame("patient_summary")
        actual = summary[summary.protocol == protocol].set_index("model").rmse.sort_index()
        pd.testing.assert_series_equal(observed, actual)
    it = frame("integration_runs")
    assert len(it) == 120 and (it.source == "M2 official").sum() == 75
    assert it.groupby(["dataset", "model"]).seed.nunique().eq(5).all()
    assert set(it.dataset) == {"DBiT", "Osteo", "HumanCITE"}
    passed = (it.bio_retention >= .90) & ((it.dataset != "HumanCITE") |
                                         (it.organ_marker_r2_retention >= .85))
    assert (it.guardrail_pass == passed).all()
    assert np.allclose(.6 * it.bio_score + .4 * it.batch_score, it.scib_total)


def test_local_artifacts_when_mounted():
    # Clones contain the release index. The execution workspace additionally
    # verifies each byte in the ignored cache. CI can require the latter explicitly.
    need = os.environ.get("M2_REQUIRE_CACHE") == "1"
    if need or (CACHE / "paired").exists():
        for r in frame("artifact_index").itertuples():
            p = CACHE / Path(r.path).relative_to("archives/m2")
            assert p.stat().st_size == r.bytes and file_sha(p) == r.sha256
        rotations = 0
        with np.load(RES / "paired_assignments.npz", allow_pickle=False) as manifest:
            for tissue in PAIRED:
                folds = [f"{tissue}__{fold}__" for fold in range(5)]
                ids = np.concatenate([manifest[k + "query"] for k in folds])
                order = np.argsort(ids)
                labels = np.concatenate([np.full(len(manifest[k+"query"]), fold)
                                         for fold, k in enumerate(folds)])
                mm = np.vstack([manifest[k+"mm"][len(manifest[k+"train"]):] for k in folds])
                panels = [manifest[k+"genes"] for k in folds]
                assert len(ids) == len(np.unique(ids))
                if tissue == MUX:
                    assert len(ids) == 2133
                for m in models_for(tissue):
                    for seed in SEEDS:
                        a = load_oof(tissue, m, seed)
                        assert np.array_equal(a["query_id"], ids[order])
                        assert np.array_equal(a["coords_mm"], mm[order])
                        assert np.array_equal(a["fold"], labels[order])
                        assert a["assayed"].sum() == len(ids) * (256 if tissue == MUX else 128)
                        assert np.isfinite(a["latent"]).all()
                        assert np.array_equal(np.isfinite(a["prediction"]), a["assayed"])
                        for fold, panel in enumerate(panels):
                            assert np.all(a["assayed"][a["fold"] == fold] == np.isin(a["gene"], panel))
                        rotations += 1
        assert rotations == 350
        _, gp = load_patient_gp("contiguous", "GSM8875081")
        assert gp["prediction"].shape[0] == 91
        for protocol in ("contiguous", "tile"):
            for seed in PATIENT_SEEDS:
                pooled = load_patients(protocol, "scVI", seed)
                sections = load_patients(protocol, "MEFISTO", seed)
                assert set(pooled) == set(sections) and len(pooled) == 25
                assert len({v["donor"] for v in pooled.values()}) == 18
                for gsm in pooled:
                    p, q = pooled[gsm], sections[gsm]
                    for key in ("gene", "query_id", "local_id", "coords_mm"):
                        assert np.array_equal(p[key], q[key])
                    expected = (len(p["local_id"]), len(p["gene"]))
                    assert p["prediction"].shape == q["prediction"].shape == expected
    assert len(read_json("measurement_hashes.json")) == 52


def test_offline_explorers_and_publication_assets():
    for file in (RES / "Explorer.html", ROOT / "results/SMFVI_GF_Explorer.html"):
        src = file.read_text()
        block = re.search(r'<script type="application/json" id="m2-data">(.*?)</script>', src, re.S)
        assert block and not re.search(r'<script\s+src=', src, re.I)
        d = json.loads(block.group(1))
        assert d["counts"]["verified_fits"] == 2085 and d["verified"] == 1470
        assert len(d["maps"]) == 10 and d["rawRows"] == 25807
        assert len(d["rotations"]) == 350 and {r["seed"] for r in d["rotations"]} == set(SEEDS)
        assert d["cacheHash"] == file_sha(RES / "artifact_index.csv")
        assert len(d["pairedDeltas"]) == 240 and len(d["policy"]) == 4
        assert [f["code"] for f in d["figures"]] == ["M2A", "M2B", "M2C", "M2D"]
        for f in d["figures"]:
            for ext in ("svg", "pdf"):
                raw = (ROOT / "results/figures" / f"m2_{f['stem']}.{ext}").read_bytes()
                assert base64.b64decode(f[ext], validate=True) == raw
    for stem in ("reconstruction", "marker_maps", "integration", "patients"):
        for ext in ("pdf", "png", "svg"):
            p = ROOT / f"results/figures/m2_{stem}.{ext}"
            assert p.stat().st_size > 6000
    assert "M2A" in (ROOT / "PAPER_BLUEPRINT.md").read_text()


def test_publication_tables_match_release_and_local_links_resolve():
    sys.path.insert(0, str(ROOT / "scripts"))
    from m2_report import material
    report, abstract, results = material()
    assert report == (RES / "REPORT.md").read_text()
    manuscript = (ROOT / "PAPER_BLUEPRINT.md").read_text()
    assert abstract in manuscript and results.strip() in manuscript
    for key in ("abstract", "results", "figures", "checks"):
        assert manuscript.count(f"<!-- M2 {key} -->") == manuscript.count(f"<!-- /M2 {key} -->") == 1
    for doc in (ROOT / "M2_PROTOCOL.md", ROOT / "PAPER_BLUEPRINT.md", RES / "REPORT.md"):
        for name in re.findall(r"\]\(([^)]+)\)", doc.read_text()):
            if not name.startswith(("https://", "http://", "#")):
                link = (doc.parent / name.split("#")[0]).resolve()
                assert link.is_relative_to(ROOT) and link.is_file(), (doc, name)
    marker = read_json("reference_hashes.json")
    assert "data/gse293065_compact/manifest.json" in marker
    checks = frame("paired_splits")
    assert len(checks) == 70 and checks.poison_invariant.all()
    assert checks.max_target_error.max() < 2e-6
    patients = frame("patient_splits")
    assert len(patients) == 50 and patients.poison_invariant.all()
    assert patients.support_mean_rmse_abs_diff.max() < 1e-9


def test_patient_contrasts_use_identical_defined_pairs():
    data = frame("patient_runs")
    tests = frame("patient_tests")
    pairs = frame("patient_paired_donors")
    assert len(tests) == 8 and len(pairs) == 8 * 18
    gp = data[data.model == "MEFISTO_GP"]
    assert (gp.n_varying_genes.eq(0) == gp.gene_pearson_macro.isna()).all()
    assert (gp.n_varying_genes <= gp.n_assayed_genes).all()
    assert np.allclose(holm(tests.p_flip), tests.p_holm)
    for r in tests.itertuples():
        use = (data.protocol == r.protocol) & data.model.isin([PATIENT_GF, r.model])
        vals = data.loc[use].pivot(index=["donor_group", "sample_accession", "seed"],
                                   columns="model", values=r.metric)
        assert len(vals) == 125
        common = vals.dropna()
        sections = common.groupby(level=[0, 1]).mean()
        donors = sections.groupby(level=0).mean()
        other = pairs[(pairs.protocol == r.protocol) & (pairs.metric == r.metric)
                      & (pairs.model == r.model)].set_index("donor_group")
        assert len(other) == 18
        assert r.paired_runs == other.n_runs.sum() == len(common)
        assert r.paired_sections == other.n_sections.sum() == len(sections)
        assert r.n == len(donors)
        assert np.allclose(donors[PATIENT_GF], other.loc[donors.index, "gf"])
        assert np.allclose(donors[r.model], other.loc[donors.index, "external"])
        assert np.isclose(r.gf_mean - r.external_mean, r.gf_minus_method)
        assert np.isclose(r.gf_minus_method, (donors[PATIENT_GF] - donors[r.model]).mean())
        if r.metric == "rmse":
            assert r.n == 18 and r.paired_runs == 125 and r.paired_sections == 25
        if r.model == "MEFISTO_GP" and r.metric == "gene_pearson_macro":
            assert r.paired_runs == {"contiguous": 115, "tile_holdout": 120}[r.protocol]


def test_reference_overlap_policy_includes_both_moderate_settings():
    from smfvi_ft.m2.integration import COHORTS
    policy = frame("integration_m1_policy")
    assert len(policy) == 4
    assert policy.groupby("dataset").guardrail_passes.sum().to_dict() == {
        "DBiT": 4, "Osteo": 10, "HumanCITE": 1}
    for r in policy.itertuples():
        base = pd.read_csv(ROOT / "results/m1" / COHORTS[r.dataset][1])
        v = base[base.model == r.model]
        assert np.allclose(v.mean_c1_overlap_est, r.overlap) and set(v.seed) == set(SEEDS)
        for k in ("bio_retention", "bio_score", "batch_score"):
            assert np.isclose(v[k].mean(), getattr(r, k))
        assert v.guardrail_pass.sum() == r.guardrail_passes
        if r.overlap >= .50:
            assert r.setting in ("λ = 0.015", "λ = 0.04")
        elif r.overlap < .25:
            assert r.setting == "λ = 0"
            assert np.isclose(r.organ_marker_r2_retention, v.organ_marker_r2_retention.mean())
        else:
            assert r.setting == "C1"


def test_constant_profiles_keep_errors_and_have_no_spatial_correlations():
    from smfvi_ft.m2.evaluation import CORRELATIONS, check_reconstruction
    import pytest
    data = frame("official_runs")
    check_reconstruction(data)
    assert data.rmse.notna().all()
    const = data.n_varying_genes.eq(0)
    keys = ["tissue", "model", "fold", "seed"]
    assert set(map(tuple, data.loc[const, keys].to_numpy())) == {
        ("humanspleen", "MEFISTO", 0, 7), ("humanspleen", "MEFISTO", 2, 29),
        ("humanspleen", "MEFISTO", 3, 59)}
    assert data.loc[const].matched_reference.sum() == 1
    assert data.loc[const, CORRELATIONS].isna().all().all()
    assert data.loc[~const, CORRELATIONS].notna().all().all()
    assert len(data[data.model == "SpaMosaic"]) == 350
    assert data[data.model == "SpaMosaic"].n_varying_genes.min() > 0
    seed_rows = frame("official_oof_by_seed")
    assert seed_rows.n_folds.sum() == 1750 and seed_rows.n_folds_r.sum() == 1747
    changed = data.copy()
    changed.loc[const, "gene_r"] = 0.
    with pytest.raises(ValueError, match="unexplained missing score"):
        check_reconstruction(changed)
    changed = data.copy()
    changed.loc[~const, "gene_r"] = np.nan
    with pytest.raises(ValueError, match="unexplained missing score"):
        check_reconstruction(changed)



def test_assay_calibration_uses_uncorrected_external_outputs():
    raw = frame("official_runs")
    summary = frame("paired_calibration")
    assert len(summary) == 10
    assert np.allclose(raw.gene_bias_mse + raw.centered_mse, raw.rmse**2, rtol=1e-10, atol=1e-10)
    assert (raw.gene_bias_mse + 1e-10 >= (raw.predicted_mean - raw.observed_mean)**2).all()
    for r in summary.itertuples():
        select = raw[(raw.model == r.model) & ((raw.tissue == MUX) == (r.assay == "Histone"))]
        assert len(select) == r.n_sections * 25
        assert select.tissue.nunique() == (1 if r.assay == "Histone" else 13)
        assert np.isclose(select.gene_bias_mse.mean() / (select.rmse**2).mean(), r.bias_share)
        assert np.isclose(select.observed_mean.mean(), r.observed_mean)
        assert np.isclose(select.predicted_mean.mean(), r.predicted_mean)
    assert summary.groupby("assay").observed_mean.std().max() < 1e-12
