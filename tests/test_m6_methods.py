"""M6 method checks use the compact discovery panel or synthetic observations."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import copy

import numpy as np
import pytest
from scipy import sparse
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from smfvi_ft.m2.protocol import digest
from smfvi_ft.m6.common import (CONTROL, LUNG, RESULT, fingerprint, records, threads)
from smfvi_ft.m6.discovery import signflip_p
from smfvi_ft.m6.field import Field
from smfvi_ft.m6.lock import NAMES, RULES, vectors, verify_document
from smfvi_ft.m6.scoring import coverage, empirical, panel_matrix, score
from smfvi_ft.m6.smfvi_fast_ops import (chebyshev_bandpass_filter, fast_morans_i_sparse,
                                       fast_rff_hsic, physical_adjacency, sparse_landmark_coupled_ph)
from smfvi_ft.m6.spatial_data import assay, manifest, panel_names, panels, prepare
from smfvi_ft.m6.spatial_eval import folds, patches
from smfvi_ft.m6.states import (Discovery, auc_per_row, holm, marker_weights, randomizations)
from smfvi_ft.m6.survival import (auc_batch, c_index, cox_batch, efron_risks, km_curve,
                                 logrank, metastasis, strata)
from smfvi_ft.sparse_diffusion import build_coupled_graph


def test_m6_workspace_roles_and_geometry():
    rows = records(RESULT / "sections.csv")
    assert len(rows) == 26 and len({r["patient_id"] for r in rows}) == 19
    keep = [r for r in rows if int(r["included"])]
    assert len(keep) == 25 and len({r["patient_id"] for r in keep}) == 18
    assert {r["gsm"] for r in keep} == {s["sample_accession"] for s in manifest()["sections"]}
    assert sum(r["primary_contrast"] == "1" for r in rows) == 20
    assert sum(r["is_metastatic"] == "1" for r in rows) == 14
    assert [r["title"] for r in rows if r["exclusion"]] == ["PT6"]
    for row in keep:
        _, _, xy = assay(row["gsm"])
        edges = physical_adjacency(xy)
        i, j = edges.nonzero()
        assert np.allclose(np.linalg.norm(xy[i]-xy[j], axis=1), .1)
        assert np.max(edges.sum(1)) <= 6
    assert threads()["torch"] == 1


def test_m6_held_gene_poison_and_spatial_buffer():
    a, b, held = panels()
    assert (len(a), len(b), len(held)) == (128, 273, 100)
    assert len(set(np.r_[a, b, held])) == 501
    assert set(CONTROL) <= set(np.concatenate(panel_names()[:2]))
    c, lib, mm = assay("GSM8875100")
    x = prepare(c, lib, mm)
    assert len(c) == x.n+1 and not np.any(lib[x.train] == 0)
    fake = c.copy()
    fake[:, held] += 137
    y = prepare(fake, lib + 137*len(held), mm)
    assert digest(x.pack()) == digest(y.pack())
    validation = []
    for tr, va in folds(x.mm):
        validation.extend(va)
        assert cKDTree(x.mm[tr]).query(x.mm[va])[0].min() > .10001
    np.testing.assert_array_equal(np.sort(validation), np.arange(x.n))


def test_m6_pointwise_not_just_global_centering():
    torch.manual_seed(42)
    model = Field()
    assert model.bio.c1_guardrail
    z = torch.randn(41, 16)
    t = torch.eye(4)[torch.tensor([0]*7+[1]*4+[2]*10+[3]*20)]
    err = model.anchor_error(z, t)
    assert err < 1e-6
    with torch.no_grad():
        values = torch.stack([model.technical(z, k.repeat(len(z), 1)) for k in torch.eye(4)])
        assert values.abs().max() > .1
        assert (values*t.mean(0)[:, None, None]).sum(0).abs().max() < 1e-6


def test_m6_sparse_operators_and_topology_identity():
    _, _, mm = assay("GSM8875081")
    graph = physical_adjacency(mm)
    rng = np.random.default_rng(6280)
    x = rng.normal(size=(len(mm), 5))
    assert sparse.isspmatrix_csr(graph)
    g = build_coupled_graph(mm, x, sigma=.15, k=12)
    assert g.normalized.nnz <= len(mm)*25
    band = chebyshev_bandpass_filter(g, x)
    assert np.linalg.norm(band) > .01
    np.testing.assert_allclose(chebyshev_bandpass_filter(g, np.ones(len(mm))), 0., atol=1e-9)
    np.testing.assert_allclose(chebyshev_bandpass_filter(g, x+2.), band, atol=1e-9)
    with pytest.raises(ValueError):
        chebyshev_bandpass_filter(g, x, low=.9, high=.1)
    v = x[:, 0] - x[:, 0].mean()
    expected = len(mm)/graph.sum() * (v @ (graph @ v)) / (v @ v)
    assert np.isclose(fast_morans_i_sparse(x, graph)[0], expected)
    assert np.isnan(fast_morans_i_sparse(np.ones(len(mm)), graph)[0])
    assert fast_rff_hsic(x, x) > fast_rff_hsic(x, rng.normal(size=x.shape))
    assert fast_rff_hsic(x, np.ones(len(mm))) == 0.
    d = sparse_landmark_coupled_ph(mm, x, x, landmarks=48)
    assert d["h0_bottleneck"] < 1e-6 and d["h1_bottleneck"] < 1e-6
    assert d["h0_truth_persistence"] > 0


def test_m6_no_bridge_between_islands():
    line = sparse.diags([np.ones(17), np.ones(17)], [-1, 1], shape=(18, 18), format="csr")
    ids, coherence = patches(np.r_[np.zeros(7), np.ones(4), np.zeros(7)], line)
    assert np.all(ids[7:11] == -1)
    assert ids[0] != ids[-1] and coherence == 15/17


def test_m6_exchangeability_and_exact_null():
    rows = records(RESULT / "sections.csv")
    keys = sorted({(r["patient_id"], r["lesion_site"]) for r in rows if int(r["primary_contrast"])})
    y = randomizations(keys)
    assert y.shape == (3360, 18) and np.unique(y, axis=0).shape == y.shape
    assert np.all(y.sum(1) == 10)
    assert np.all(y[0] == [s == LUNG for _, s in keys])
    for p in {k[0] for k in keys}:
        indices = [i for i, k in enumerate(keys) if k[0] == p]
        if len(indices) == 2:
            assert (y[:, indices].sum(1) == 1).all()
    rng = np.random.default_rng(7)
    scores = rng.integers(-2, 3, y[:8].shape)
    expected = [roc_auc_score(a, b) for a, b in zip(y[:8], scores, strict=True)]
    np.testing.assert_allclose(auc_per_row(scores, y[:8]), expected)
    assert signflip_p(np.ones(4)) == 2/16 and signflip_p(np.zeros(4)) == 1.
    np.testing.assert_allclose(holm([.03, .5, .01, .04]), [.09, .5, .04, .09])


def test_m6_patient_holdout_is_invariant_to_all_held_patches():
    sections = [r for r in records(RESULT / "sections.csv") if int(r["included"])]
    rng = np.random.default_rng(7)
    genes = np.asarray([f"g{i}" for i in range(81)])
    data = {r["gsm"]: dict(profile=rng.normal(size=(10, 81)), detect=rng.random(81),
                            counts=np.repeat(12, 10), patch_ids=np.repeat(np.arange(10), 12),
                            bulk=rng.normal(size=81)) for r in sections}
    model = Discovery(sections, data, genes)
    p = "STUDY_DONOR_01"
    tr = model.patients != p
    fit = model.fit(exclude=p)
    for k, (name, _) in model.info.items():
        if name == p:
            data[k]["detect"][:] = 0
            data[k]["bulk"][:] = 50
            data[k]["profile"] *= -100
    modified = model.fit(exclude=p)
    np.testing.assert_array_equal(fit.centers, modified.centers)
    np.testing.assert_array_equal(fit.area[tr], modified.area[tr])
    assert model.signature(fit, tr)[0] == model.signature(modified, tr)[0]
    assert model.signature(fit, tr, bulk=True)[0] == model.signature(modified, tr, bulk=True)[0]


def test_m6_signed_vectors_and_lock_reject_tampering():
    genes = sorted(set(np.concatenate(panel_names()[:2]))-set(CONTROL))
    w = marker_weights(genes, np.linspace(-1., 1., len(genes)))
    entries = {s: w.copy() for s in NAMES}
    entries["Proliferation"] = dict.fromkeys(CONTROL, .125)
    signed = vectors(entries)
    doc = dict(schema=1, cohort="GSE293065", signatures=signed, rules=RULES)
    doc["sha256"] = fingerprint(doc)
    assert verify_document(doc, check_files=False) == entries
    bad = copy.deepcopy(doc)
    bad["signatures"]["SMFVI_GF"]["weights"][next(iter(w))] *= -1
    with pytest.raises(ValueError, match="digest"):
        verify_document(bad, check_files=False)
    bad["sha256"] = fingerprint({k: v for k, v in bad.items() if k != "sha256"})
    with pytest.raises(ValueError, match="imbalance"):
        verify_document(bad, check_files=False)


def test_m6_random_controls_and_a_missing_arm():
    rng = np.random.default_rng(80)
    genes = [str(i) for i in range(401)]
    mat = rng.normal(size=(401, 37)) + np.arange(401)[:, None]
    panel = panel_matrix(genes, mat, genes)
    w = dict(zip(genes[::16][:24], np.r_[np.ones(12), -np.ones(12)] / 24, strict=True))
    observed, null, info, ids = score(panel, w, "mock", "A")
    assert null.shape == (1000, 37) and info["fraction_exact_bin"] == 1.
    np.testing.assert_allclose(null.std(1, ddof=1), 1., atol=1e-10)
    assert np.isclose(observed.std(ddof=1), 1.)
    assert not set(panel["genes"][ids].ravel()).intersection(w)
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    assert (score(panel, w, "mock", "A")[3] == ids).all()
    assert not coverage(w, {"genes": np.asarray(list(w)[:12])})["eligible"]
    assert empirical(-3., np.r_[np.zeros(998), 4., -3.])["empirical_p"] == 3/1001


def test_m6_tied_cox_and_signed_concordance_reference():
    # Frozen R survival 3.8.6 coxph(ties='efron') results for the first synthetic row.
    rng = np.random.default_rng(1972)
    n = 91
    t = rng.integers(0, 36, size=n)
    e = (rng.random(n) < .5).astype(int)
    rng.normal(1.5, .3, n)
    rng.integers(0, 2, (2, n))
    x = rng.normal(size=n)+e*.2
    x = (x-x.mean())/x.std(ddof=1)
    b, s, z = cox_batch(t, e, np.vstack([x, -x]))
    np.testing.assert_allclose([b[0], s[0], z[0], c_index(t, e, x)],
                               [.116615378769109, .174051981561543, .670003166426895,
                                .565495207667732], atol=1e-8)
    assert np.isclose(b[0], -b[1]) and np.isclose(s[0], s[1])
    assert c_index(t, e, -x) < .5
    r = efron_risks(np.array([1, 1, 1, 3]), np.array([True, True, False, True]))
    np.testing.assert_array_equal(r, [[1, 1, 1, 1], [.5, .5, 1, 1], [0, 0, 0, 1]])


def test_m6_fixed_cuts_km_and_auc_direction():
    x = np.arange(7)
    half, third, cut = strata(x)
    np.testing.assert_array_equal(cut, [2, 3, 4])
    np.testing.assert_array_equal(half, [0, 0, 0, 0, 1, 1, 1])
    np.testing.assert_array_equal(third, [0, 0, 0, 1, 1, 2, 2])
    steps = km_curve([1, 1, 2, 3], [1, 0, 1, 0])
    np.testing.assert_allclose([v["survival"] for v in steps], [.75, .375, .375])
    assert [s["risk"] for s in steps] == [4, 2, 1]
    test = logrank(np.arange(1, 8), np.ones(7, int), half)
    assert np.isclose(test["trend_p"], test["p"])
    case = np.array([1, 1, 0, 0])
    tied = np.array([0., 1., 1., 2.])
    np.testing.assert_allclose(auc_batch(case, [tied, -tied]), [.125, .875])
    assert metastasis(case, tied)["auc"] == .125


def test_m6_paired_discrimination_against_resampled_patients():
    from smfvi_ft.m6.survival import paired_discrimination
    seed = 6012
    rng = np.random.default_rng(544)
    n = 20
    t = rng.integers(0, 10, n)
    e = np.array([1, 1, 0, 1, 0] * 4)
    a, b = rng.integers(0, 12, size=(2, n))
    scores = dict(SMFVI_GF=a, Proliferation=b, Same=a.copy())
    c = paired_discrimination(scores, time=t, event=e, seed=seed)
    assert c["SMFVI_GF"]["fixed"] == pytest.approx(c_index(t, e, a))
    assert c["Same"]["gf_minus_score"] == c["Same"]["gf_minus_score_hi"] == 0
    assert c["SMFVI_GF"]["minus_proliferation_lo"] == c["Proliferation"]["gf_minus_score_lo"]
    rng = np.random.default_rng(seed)
    delta = []
    for counts in rng.multinomial(n, np.full(n, 1/n), size=2000):
        k = np.repeat(np.arange(n), counts)
        delta.append(c_index(t[k], e[k], a[k])-c_index(t[k], e[k], b[k]))
    np.testing.assert_allclose([c["Proliferation"][k] for k in ("gf_minus_score_lo", "gf_minus_score_hi")],
                               np.quantile(delta, [.025, .975]))
    roc = paired_discrimination(scores, case=e, seed=seed)
    assert roc["SMFVI_GF"]["fixed"] == pytest.approx(roc_auc_score(e, a))
    assert roc["SMFVI_GF"]["minus_proliferation"] == pytest.approx(roc_auc_score(e, a)-roc_auc_score(e, b))
    assert roc["Proliferation"]["minus_proliferation_hi"] == 0 and roc["Same"]["informative"] == 2000


def test_m6_symbol_join_keeps_locked_spelling():
    genes = np.concatenate(panel_names()[:2]).tolist()
    assert "C5orf46" in genes
    values = np.random.default_rng(694).normal(size=(len(genes), 5))
    same = panel_matrix(genes, values, genes)
    upper = panel_matrix([" " + s.upper() + " " for s in genes], values, genes)
    for key in ("genes", "expr", "average", "bins"):
        np.testing.assert_array_equal(same[key], upper[key])
    assert coverage({"C5orf46": 1.}, upper)["mass"] == 1.
    with pytest.raises(ValueError, match="duplicate"):
        panel_matrix(genes+["C5ORF46"], np.vstack([values, values[0]]), genes)


def test_m6_before_scoring_requires_unique_matched_survival_and_valid_covariates():
    from smfvi_ft.m6.validation import Cohort
    n = 81
    c = Cohort("TARGET-OS", list(range(n)), ["A"], np.ones((1, n)), np.arange(n, dtype=float),
               np.arange(n, dtype=float) % 2, {"age10": np.repeat(1.5, n),
                                              "male": np.arange(n, dtype=float) % 2})
    assert c.validate().all()
    c.covariates["age10"][0] = np.nan
    assert c.validate().all()  # Complete cases are defined separately per adjusted model.
    c.covariates["male"][0] = 2
    with pytest.raises(ValueError, match="binary covariate"):
        c.validate()
    c.covariates["male"][0] = 0
    c.months[-1] = -1
    with pytest.raises(ValueError, match="known survival"):
        c.validate()
    c.deaths[0] = np.nan
    with pytest.raises(ValueError, match="insufficient"):
        c.validate()
    c.identifiers[1] = c.identifiers[0]
    with pytest.raises(ValueError, match="duplicates"):
        c.validate()


def test_m6_null_failures_are_counted_conservatively_and_scores_stay_signed():
    null = np.r_[np.zeros(997), np.nan, -3., 3.]
    result = empirical(3., null)
    assert result["failed"] == 1 and result["extreme"] == 3
    assert result["empirical_p"] == 4/1001
    assert empirical(.3, np.r_[np.repeat(.5, 998), .7, .29], .5)["extreme"] == 2
    genes = [f"g{i:03d}" for i in range(401)]
    mat = np.random.default_rng(281).normal(size=(401, 44))
    panel = panel_matrix(genes, mat, genes)
    w = {genes[0]: .20, genes[2]: .30, genes[4]: -.10, genes[31]: -.40}
    observed, random, _, draws = score(panel, w, "synthetic", "control")
    from smfvi_ft.m6.scoring import standard
    ordered = sorted(w)
    weights = np.array([w[g] for g in ordered])
    np.testing.assert_allclose(observed, standard(weights @ standard(mat[[0, 2, 4, 31]])))
    np.testing.assert_allclose(random[23], standard(weights @ standard(mat[draws[23]])))
    assert coverage(w, {"genes": np.array([genes[0], genes[31]])})["eligible"]
    assert not coverage(w, {"genes": np.array([genes[2], genes[4]])})["eligible"]


def test_m6_missing_lock_prevents_even_an_attempt_to_contact_a_source(tmp_path, monkeypatch):
    from smfvi_ft.m6 import acquisition, lock
    monkeypatch.setattr(lock, "LOCK", tmp_path/"absent.json")
    monkeypatch.setattr(acquisition, "CLINICAL", tmp_path/"empty")

    def offline(*args, **kwargs):
        pytest.fail("a command ran before lock verification")

    monkeypatch.setattr(acquisition.subprocess, "run", offline)
    with pytest.raises(FileNotFoundError):
        acquisition.Archive("a"*40)
    assert not (tmp_path/"empty").exists()


def test_m6_archive_checks_the_released_hash_even_when_the_local_index_is_edited(tmp_path, monkeypatch):
    from datetime import datetime, timezone, timedelta
    from smfvi_ft.m6 import acquisition
    from smfvi_ft.m6.common import sha
    monkeypatch.setattr(acquisition, "CLINICAL", tmp_path)
    monkeypatch.setattr(acquisition, "require_commit", lambda commit: {})
    arch = object.__new__(acquisition.Archive)
    arch.commit = "0"*40
    arch.boundary = datetime(2000, 1, 1, tzinfo=timezone.utc)
    path = tmp_path/"synthetic.tsv"
    path.write_text("a\tb\n")
    time = (arch.boundary + timedelta(days=1)).isoformat()
    receipt = dict(bytes=path.stat().st_size, sha256=sha(path), http_code=200,
                   url="https://example.invalid/synthetic.tsv", started_utc=time, finished_utc=time)
    arch.book = {"downloads": {path.name: receipt}}
    arch.expected = {path.name: receipt.copy()}
    assert arch.verify() == arch.book
    receipt["started_utc"] = arch.boundary.isoformat()
    with pytest.raises(ValueError, match="pre-lock"):
        arch.verify()
    receipt["started_utc"] = time
    path.write_text("x\ty\n")
    receipt["sha256"] = sha(path)
    with pytest.raises(ValueError, match="release archive mismatch"):
        arch.verify()


def test_m6_reproduction_detects_numeric_categorical_and_draw_changes(tmp_path, monkeypatch):
    from smfvi_ft.m6.common import ROOT
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from m6_validate import compare_csv, compare_controls
    a, b = tmp_path/"a.csv", tmp_path/"b.csv"
    a.write_text("score,status\n0.338,ok\n")
    b.write_text("score,status\n0.3380000001,ok\n")
    assert compare_csv(a, b)["max_absolute_error"] < 2e-10
    b.write_text("score,status\n0.38,ok\n")
    with pytest.raises(ValueError, match="estimate changed"):
        compare_csv(a, b)
    b.write_text("score,status\n0.338,failed\n")
    with pytest.raises(ValueError, match="non-numeric discrepancy"):
        compare_csv(a, b)
    x, y = tmp_path/"x.npz", tmp_path/"y.npz"
    common = dict(names=np.array(["a", "b", "c"]), z=np.array([.16, np.nan]))
    np.savez(x, **common, draws=np.array([[1, 2], [0, 2]]))
    np.savez(y, **common, draws=np.array([[1, 2], [0, 2]]))
    assert compare_controls(x, y) == dict(arrays=3, max_absolute_error=0.)
    np.savez(y, **common, draws=np.array([[1, 2], [2, 0]]))
    with pytest.raises(ValueError, match="control draws changed"):
        compare_controls(x, y)
