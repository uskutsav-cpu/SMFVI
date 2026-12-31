"""Exact identifiability, stability and implementation-level leakage checks for M5."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)


import re
import shutil
import subprocess
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from smfvi_ft.m5.cohorts import membership, occupied_grid, regions
from smfvi_ft.m5.design import K, detail, graph_for, highpass_coefficients
from smfvi_ft.m5.fit import canary, fit, inspect_design, response
from smfvi_ft.m5.mosaic import missing_view
from smfvi_ft.m5.panels import Assay, Panel, Visible, publish
from smfvi_ft.m5.phase import sweep
from smfvi_ft.m5.physical import aperture, simulate
from smfvi_ft.m5.scoring import score
from smfvi_ft.transferability import (
    TransferOperator,
    critical_overlap,
    transferability_certificate,
)

ROOT = Path(__file__).resolve().parents[1]
LIMITS = dict(noise=.05, radius=1., drift=.02, tolerance=.25)


def test_lean415_resolution_proofs_and_axiom_audit():
    lean = shutil.which("lean") or str(Path.home() / ".elan/bin/lean")
    env = dict(os.environ, ELAN_TOOLCHAIN="leanprover/lean4:v4.15.0")
    version = subprocess.check_output([lean, "--version"], env=env, text=True)
    assert "version 4.15.0," in version
    path = ROOT / "formal/IdentifiabilityResolution.lean"
    source = path.read_text()
    run = subprocess.run([lean, "-DwarningAsError=true", str(path)], capture_output=True,
                         text=True, env=env, timeout=120, check=True)
    assert not run.stderr and not re.search(r"warning:|error:|sorryAx", run.stdout)
    assert not re.search(r"(?m)^\s*(?:axiom|opaque|unsafe)\b|\b(?:sorry|admit)\b", source)
    thms = re.findall(r"^theorem (\w+)", source, flags=re.M)
    audit = re.findall(r"^'SMFVI.Resolution\.(\w+)'", run.stdout, flags=re.M)
    assert len(thms) == len(audit) and set(thms) == set(audit)
    assert {"kernel_criterion", "linear_dimension_obstruction", "resolution_coverage_iff",
            "identifiability_resolution_phase_transition", "two_world_lower_bound",
            "sharp_noisy_block_threshold",
            "transfer_stability", "sharp_critical_overlap", "redundant_overlap_fails",
            "postprocessing_preserves_ambiguity", "nested_threshold_exists",
            "critical_budget_monotone", "linear_operator_error_budget", "spatial_band_iff"} <= set(thms)
    for group in re.findall(r"depends on axioms: \[([^\]]*)\]", run.stdout):
        assert set(group.replace("\n", "").replace(" ", "").split(",")) <= {
            "Classical.choice", "propext", "Quot.sound"}


def test_critical_overlap_and_averaging_counterexample():
    assert [critical_overlap(1, q*q) for q in range(1, 6)] == [0, 3, 8, 15, 24]
    assert critical_overlap(5, 2) == 0
    for bad in [-1, np.nan, True, 1.5]:
        with pytest.raises(ValueError):
            critical_overlap(bad, 3)
    a = np.tile([[.5, .5]], (200, 1))
    t = np.array([[1., -1.]])
    op = TransferOperator.from_design(a)
    cert = op.certificate(t, **LIMITS)
    assert not cert.identifiable and not cert.certified and cert.rank == 1
    h = op.blind_direction(t)
    np.testing.assert_allclose(a @ h, 0., atol=1e-12)
    assert np.linalg.norm(t @ h) == pytest.approx(cert.defect)
    assert op.certificate(a[:1], **LIMITS).identifiable
    assert op.blind_direction(a[:1]) is None
    assert transferability_certificate(np.vstack([a, t]), np.eye(2), **LIMITS).identifiable


@pytest.mark.parametrize("shape", [(3, 8), (8, 8), (14, 8)])
@pytest.mark.parametrize("cut", [0., .3])
def test_gain_bound_minimum_norm_and_truncation_vs_dense_oracle(shape, cut):
    rng = np.random.default_rng(571)
    a = rng.normal(size=shape)
    t = rng.normal(size=(7, shape[1]))
    op = TransferOperator.from_design(a, rcond=cut)
    cert = op.certificate(t, **LIMITS)
    inv = np.linalg.pinv(a, rcond=max(op.rtol, cut))
    assert cert.noise_gain == pytest.approx(np.linalg.norm(t @ inv, ord=2))
    assert cert.defect == pytest.approx(np.linalg.norm(t - t @ inv @ a, ord=2), abs=1e-11)
    for _ in range(5):
        def draw(n, radius):
            v = rng.normal(size=(n, 3))
            return radius * v / np.linalg.norm(v)
        w, noise, drift = draw(shape[1], 1.), draw(shape[0], .05), draw(7, .02)
        obs = a @ w + noise
        pred = t @ op.solve(obs)
        np.testing.assert_allclose(pred, t @ inv @ obs, atol=1e-12)
        assert np.linalg.norm(pred - (t @ w + drift)) <= cert.error_bound + 1e-11


def test_exact_identification_does_not_imply_stability():
    a = np.diag([1., 1e-6])
    exact = transferability_certificate(a, np.eye(2), **LIMITS)
    cut = transferability_certificate(a, np.eye(2), rcond=.01, **LIMITS)
    assert exact.identifiable and not exact.certified and exact.noise_gain > 1e5
    assert cut.identifiable and cut.retained_rank == 1 and cut.defect == 1.
    assert cut.noise_gain == 1.
    op = TransferOperator.from_design(np.zeros((2, 3)))
    assert not op.certificate(np.eye(3), **LIMITS).identifiable
    assert op.certificate(np.zeros((1, 3)), **LIMITS).identifiable
    np.testing.assert_array_equal(op.solve(np.ones(2)), np.zeros(3))


def test_sharp_minimax_error_and_indistinguishable_cancellation():
    # Full-rank and rank-deficient designs, including an uncaptured column
    # outside the right basis returned by a thin SVD.
    rng = np.random.default_rng(55016)
    for matrix in (np.diag([5., .2, .5]), np.ones((4, 2)), np.eye(2, 3),
                   np.zeros((2, 2)), rng.normal(size=(11, 4))):
        p = matrix.shape[1]
        op = TransferOperator.from_design(matrix, rcond=.95)
        basis = np.eye(p)
        weak = op.blind_direction(basis) if op.rank < p else op.right[:, -1]
        smallest = np.linalg.norm(matrix @ weak)
        assert op.minimum_stretch == pytest.approx(smallest, abs=1e-12)
        for radius, eps in ((0., 3.), (1., 0.), (.7, .01), (2., 5.)):
            b = op.full_field_minimax(radius=radius, noise=eps)
            assert 0. <= b <= radius
            plus = weak * b
            # Both states can be observed as zero. Any proposed answer
            # makes at least the minimax error in one of those states.
            assert np.linalg.norm(matrix @ plus) <= eps + 1e-12
            for decision in (np.zeros(p), rng.normal(size=p), plus):
                assert max(np.linalg.norm(decision + sign * plus) for sign in [-1, 1]) >= b - 1e-12
            # The inverse uses the full numerical rank, even if op is truncated.
            gain = np.linalg.norm(np.linalg.pinv(matrix), 2)
            assert b == pytest.approx(min(radius, gain * eps) if op.rank == p else radius)
    with pytest.raises(ValueError):
        op.full_field_minimax(noise=-1., radius=3.)


def test_fail_closed_for_invalid_operators():
    for mat in (np.ones((0, 3)), np.ones(3), [[np.inf]], [[1j]]):
        with pytest.raises(ValueError):
            TransferOperator.from_design(mat)
    op = TransferOperator.from_design(np.eye(2))
    with pytest.raises(ValueError):
        op.solve([1])
    with pytest.raises(ValueError):
        op.certificate(np.eye(3), **LIMITS)
    with pytest.raises(ValueError):
        op.certificate(np.eye(2), **dict(LIMITS, drift=-.1))
    with pytest.raises(ValueError):
        TransferOperator.from_design(np.eye(2), rcond=1.)


def test_phase_boundary_noise_and_redundancy():
    rows = list(sweep(factors=[3], widths=[7, 8, 15], seeds=[101], noises=[0., .05]))
    assert len(rows) == 24
    for row in rows:
        assert row["max_error"] <= row["bound"] + 1e-10
        assert row["witness_residual"] < 1e-10
        expected = row["family"] != "blind" and row["overlap"] >= (
            15 if row["family"] == "duplicated" else 8)
        assert row["identifiable"] == expected
        if expected and row["noise"] == 0:
            assert row["max_error"] < 1e-10


def test_single_thread_entrypoints():
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    for path in (ROOT / "scripts").glob("m5_*.py"):
        code = path.read_text()
        assert code.index("OMP_NUM_THREADS") < code.index("import torch")
        head = code[:code.index("torch.set_num_interop_threads(1)")]
        assert not re.search(r"(?m)^(?:from|import) (?:numpy|scipy|sklearn|ripser|pandas)", head)
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
            assert key in head and os.environ[key] == "1"


def test_graph_uses_physical_bins_and_no_cross_section_edges():
    rng = np.random.default_rng(92)
    xy = rng.normal(size=(37, 2)) * 100.
    labels = np.arange(len(xy)) % 3
    g = graph_for(xy, rng.normal(size=(37, 5)), 55., labels)
    i, j = g.normalized.nonzero()
    assert np.all(labels[i] == labels[j])
    assert len(i) <= len(xy) * (2 * K + 1)
    np.testing.assert_allclose(detail(g, np.ones(len(xy))), 0., atol=1e-12)
    # Small independent dense eigensystem oracle for the Jackson polynomial.
    s, v = np.linalg.eigh(g.normalized.toarray())
    h = np.polynomial.chebyshev.chebval(s, highpass_coefficients())
    x = rng.normal(size=(len(xy), 2))
    root = np.sqrt(g.degree)[:, None]
    np.testing.assert_allclose(detail(g, x), (v * h) @ (v.T @ (x * root)) / root, atol=1e-11)
    centers, idx = occupied_grid(np.array([[0, 0], [11.9, 0], [12, 17]]), 12.)
    np.testing.assert_array_equal(centers, [[6., 6.], [18., 18.]])
    np.testing.assert_array_equal(idx, [0, 0, 1])
    assert len(np.unique(regions(xy, 24))) == 24


def fixture():
    rng = np.random.default_rng(171)
    names = tuple(f"g{j}" for j in range(15))
    a = Assay(names, sparse.csr_matrix(rng.poisson(5., (72, 15))), rng.random((72, 2))*800)
    b = Assay(names, sparse.csr_matrix(rng.poisson(2., (128, 15))), rng.random((64, 2))*100,
              membership(np.repeat(np.arange(64), 2), 64))
    panel = Panel(names[:8], names[8:13])
    return a, b, panel


def test_poisoned_target_bit_for_bit_before_normalization_pca_graph_fit_and_transport():
    a, b, p = fixture()
    # Include even genes that never enter the benchmark. Poison before binning.
    altered = b.poisoned(b.names[8:])
    assert not np.isfinite(altered.read(p.hidden)).all()
    clean = publish(a, b, p, 100., 12.)
    poison = publish(a, altered, p, 100., 12.)
    assert {f.name for f in fields(Visible) if f.name.startswith("b_")} == {"b_x", "b_xy", "b_pitch"}
    fit_design = inspect_design(clean)
    assert fit_design.audit == inspect_design(replace(clean, a_y=clean.a_y * 7)).audit
    predictions = fit(fit_design, response(clean), 57, epochs=4)
    result = canary(clean, poison, fit_design, predictions, 57, epochs=4)
    assert result["max_abs_diff"] == 0.0
    one = missing_view(clean, fit_design)
    two = missing_view(poison, inspect_design(poison))
    assert one.n == len(clean.a_x) == len(one.target) == len(one.counts) == len(one.library)
    for k, value in one.pack().items():
        assert value.tobytes() == two.pack()[k].tobytes()
    # Positive control. The graph and estimator must actually use allowed genes.
    changed = clean.b_x.copy()
    changed[:, 0] = 0.
    other = inspect_design(replace(clean, b_x=changed))
    assert other.fingerprint() != fit_design.fingerprint()
    assert other.b.graph.normalized.nnz > 0
    assert not np.array_equal(other.b.local, fit_design.b.local)
    assert np.max(np.abs(other.b.basis - fit_design.b.basis)) > 0.


def test_physically_absent_B_targets_and_reordered_overlap_have_the_same_release():
    from smfvi_ft.m5.certificate import panel_certificate

    a, b, p = fixture()
    order = np.arange(len(p.overlap))[::-1]
    only = Assay(tuple(p.overlap[j] for j in order), b.raw[:, order], b.xy, b.bins)
    assert not set(only.column).intersection(p.hidden)
    unmeasured = publish(a, only, p, 100., 12.)
    masked = publish(a, b, p, 100., 12.)
    assert unmeasured.fingerprint() == masked.fingerprint()
    check = panel_certificate(a_x=unmeasured.a_x, a_xy=a.xy, b_x=unmeasured.b_x,
                              b_xy=only.xy, a_pitch=100., b_pitch=12.,
                              hidden=p.hidden, overlap=p.overlap, **LIMITS)
    assert check["design_sha256"] == inspect_design(masked).fingerprint()
    assert check["source_check"] is None


def test_mask_and_score_failure_modes():
    with pytest.raises(ValueError):
        Panel(("x", "y"), ("y",))
    with pytest.raises(ValueError):
        Panel(("x", "x"), ("z",))
    a, b, p = fixture()
    x = publish(a, b, p, 100., 12.)
    with pytest.raises(ValueError):
        replace(x, b_x=np.column_stack((x.b_x, b.read(p.hidden))))
    with pytest.raises(ValueError):
        replace(x, a_y=np.vstack((x.a_y, b.read(p.hidden))))
    y = b.read(p.hidden)
    y[:, 0] = 0.
    metrics, _ = score(y, {"exact": np.log1p(y), "constant": np.zeros_like(y)},
                       x.b_xy, x.b_x.sum(1), 12., 55.)
    assert metrics["exact"][0]["n_scored"] == 4
    assert metrics["exact"][0]["r"] == pytest.approx(1.)
    assert metrics["constant"][0]["r"] == 0.


def test_physical_simulator_twin_and_aperture():
    freq = np.array([[0., 0.], [1./16., 0.]])
    np.testing.assert_allclose(aperture(freq, 16., disk=False), [1., 0.], atol=1e-12)
    assert aperture(freq, 55., disk=True)[0] == 1.
    shared = simulate(16, 2, "shared", 101)
    blind = simulate(16, 2, "blind", 101)
    assert shared.oracle(8).identifiable and not shared.oracle(4).identifiable
    assert not blind.oracle(64).identifiable and blind.twin_gap > 0.
    np.testing.assert_array_equal(shared.b.read(shared.hidden), blind.b.read(blind.hidden))


def test_every_band_in_resolution_frontier_must_pass():
    from smfvi_ft.transferability import resolution_frontier

    a = np.diag([1., 0., 1.])
    rows = resolution_frontier(a, [(j, v[None, :]) for j, v in enumerate(np.eye(3))], **LIMITS)
    assert [r["identifiable"] for r in rows] == [True, False, True]
    for key in ("prefix_identifiable", "prefix_certified"):
        assert [r[key] for r in rows] == [True, False, False]
    with pytest.raises(ValueError):
        resolution_frontier(a, [], **LIMITS)


def test_source_budget_rejection_and_active_radius():
    # The source feasibility test considers every coefficient in the model,
    # including singular directions omitted from the regularized decoder.
    op = TransferOperator.from_design(np.array([[1., 0.], [0., .01], [0., 0.]]), rcond=.2)
    assert op.retained == 1
    y = np.array([[0., 3., 0.], [.01, 0., 0.], [0., 4., .7]])
    np.testing.assert_allclose(op.minimum_source_noise(y, radius=1.),
                               [0., np.sqrt(20.), .7], atol=1e-12)
    np.testing.assert_allclose(op.minimum_source_noise(y, radius=0.), np.linalg.norm(y, axis=0))
    with pytest.raises(ValueError):
        op.minimum_source_noise(y, radius=-.1)
    null = TransferOperator.from_design(np.zeros((3, 9)))
    assert null.minimum_source_noise(y[:, 1], radius=3.) == pytest.approx(5.)
    rng = np.random.default_rng(17)
    a = rng.standard_normal((40, 5))
    u = rng.standard_normal((5, 7))
    u /= np.linalg.norm(u, axis=0)
    # Construct y with a known positive Lagrange multiplier for each column.
    nu = np.arange(1., 8.)
    exact = a @ u
    obs = exact + np.linalg.pinv(a).T @ (nu * u)
    measured = TransferOperator.from_design(a).minimum_source_noise(obs, radius=1.)
    np.testing.assert_allclose(measured, np.linalg.norm(obs - exact, axis=0), rtol=1e-12)


def test_source_residual_with_widely_separated_stretches():
    # At the constrained optimum the first coordinate is 0.5 up to
    # roundoff and the second is sqrt(3)/2. A fixed 80 bisections would
    # return an apparent residual of about 0.169 instead of 0.0866.
    a = np.diag([1e12, .1])
    observed = np.array([5e11, .1 * np.sqrt(3.)])
    op = TransferOperator.from_design(a)
    for joint in (False, True):
        assert op.minimum_source_noise(observed, radius=1., joint=joint) == pytest.approx(
            .05 * np.sqrt(3.), abs=1e-12)


def test_read_order_before_graph_and_scoring(monkeypatch):
    from smfvi_ft.m5 import benchmark
    from smfvi_ft.m5.cohorts import Case

    a, b, panel = fixture()
    case = Case("cross", "A", "B", "example", a, b, 100., 12., a.names)
    observed = []
    read = Assay.read
    original = benchmark.fit

    def record_read(self, names):
        if self is b:
            observed.append(tuple(names))
        return read(self, names)

    def record_fit(*args, **kwargs):
        assert observed == [panel.overlap]
        result = original(*args, **kwargs)
        observed.append("predictions_frozen")
        return result

    monkeypatch.setattr(Assay, "read", record_read)
    monkeypatch.setattr(benchmark, "fit", record_fit)
    got = benchmark.experiment(case, panel, 101, epochs=1)
    assert observed == [panel.overlap, "predictions_frozen", panel.hidden]
    assert got["scores"].keys() == got["predictions"].keys()


def test_gene_chunked_whole_slide_score_agrees_with_single_pass():
    rng = np.random.default_rng(238)
    xy = np.indices((91, 91)).reshape(2, -1).T * 16.
    counts = rng.poisson(1., (len(xy), 5)).astype(float)
    depth = rng.poisson(10., len(xy))
    pred = {"random": rng.normal(size=counts.shape)}

    def run(chunk):
        result, _ = score(counts, pred, xy, depth, 16., 55., chunk=chunk)
        return result["random"][1]

    sliced, dense = run(2), run(None)
    for metric in dense:
        np.testing.assert_allclose(sliced[metric], dense[metric], atol=1e-12)


def test_joint_budget_matches_vectorized_block_problem():
    rng = np.random.default_rng(440)
    for shape in ((7, 3), (4, 8)):
        a = rng.normal(size=shape)
        y = rng.normal(size=(len(a), 5))
        op = TransferOperator.from_design(a)
        stacked = TransferOperator.from_design(np.kron(np.eye(5), a))
        for radius in (0., .2, 3., 1000.):
            expected = stacked.minimum_source_noise(y.T.ravel(), radius=radius)
            assert op.minimum_source_noise(y, radius=radius, joint=True) == pytest.approx(
                expected, abs=1e-11)


def test_program_certificate_and_training_free_prediction():
    from smfvi_ft.m5.programs import Dictionary, frontier, infer

    rng = np.random.default_rng(700)
    p = Panel(tuple(f"x{i}" for i in range(32)), tuple(f"y{i}" for i in range(16)))
    w, _ = np.linalg.qr(rng.normal(size=(48, 8)))
    lib = Dictionary(p, w)
    grid = list(frontier(lib, 8))
    assert [row["identifiable"] for row in grid] == [False] * 7 + [True] * 25
    x = rng.normal(size=(40, 8))
    a, t = lib.operators(8, 8)
    np.testing.assert_allclose((t @ a.solve(w[:8] @ x.T / np.sqrt(8))).T * 4,
                               x @ w[-16:].T, atol=1e-12)
    data = rng.poisson(3., size=(80, 32))
    pred, check = infer(lib, data, 8)
    assert check["identifiable"] and not check["feasible"]
    assert pred.shape == (80, 16)
    # Even a wide panel can be blind to a requested program.
    v = w.copy()
    v[:32, -1] = 0.
    assert not any(row["identifiable"] for row in frontier(Dictionary(p, v), 8))


def test_count_panel_preflight_rejects_extra_B_fields_before_read(tmp_path):
    from smfvi_ft.m5.certificate import from_archive, panel_certificate

    a, b, panel = fixture()
    x = publish(a, b, panel, 100., 12.)
    arrays = dict(a_x=x.a_x, a_xy=x.a_xy, a_pitch=x.a_pitch,
                  b_x=x.b_x, b_xy=x.b_xy, b_pitch=x.b_pitch,
                  overlap=panel.overlap, hidden=panel.hidden)
    bare = panel_certificate(**arrays, **LIMITS)
    assert bare["source_check"] is None
    path = tmp_path / "observed.npz"
    np.savez(path, **arrays, a_y=x.a_y)
    result = from_archive(path, **LIMITS)
    assert result["design_sha256"] == bare["design_sha256"] == inspect_design(x).fingerprint()
    assert set(result["source_check"]) == set(panel.hidden)
    assert result["error_bound"] == pytest.approx(
        result["defect"] + .05 * result["noise_gain"] + .02)
    for item in result["source_check"].values():
        lower = result["defect"] + result["noise_gain"] * item["minimum_noise"] + .02
        assert item["least_compatible_bound"] == pytest.approx(lower)
    allowed = panel_certificate(**arrays, a_y=x.a_y, **dict(LIMITS, noise=2., tolerance=100.))
    assert all(v["operator_and_source"] for v in allowed["source_check"].values())
    assert panel_certificate(**arrays, a_y=x.a_y*11, **LIMITS)["noise_gain"] == result["noise_gain"]
    for field in ("b_y", "b_total", "hvg", "b_cluster", "b_protein"):
        # An object array would fail to load with allow_pickle=False. The
        # allow-list must reject the key before trying to decode its payload.
        np.savez(path, **arrays, **{field: np.array([None], dtype=object)})
        with pytest.raises(ValueError, match="only the documented"):
            from_archive(path, **LIMITS)
    with pytest.raises(ValueError):
        panel_certificate(**dict(arrays, b_x=np.c_[x.b_x, b.read(panel.hidden)]), **LIMITS)
