"""C1 model API, sparse loss, one-section identity and label isolation."""
from __future__ import annotations

import ast
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from smfvi_ft import SMFVI_GF, SMFVI_GF_C1_Guardrailed, SMFVIGF_Paired
from smfvi_ft.c1 import (
    c1_guardrailed_alignment_loss, estimate_unsupervised_c1_overlap, support_preserving_readout,
)
from smfvi_ft.paired import LaplacianConsistency, PairedFold, train_paired
from smfvi_ft.sparse_diffusion import build_coupled_graph

ROOT = Path(__file__).resolve().parents[1]


def toy_data():
    rng = np.random.default_rng(913)
    coords = rng.random((96, 2), dtype=np.float32)
    m = rng.normal(size=(96, 12)).astype(np.float32)
    y = rng.normal(size=(96, 16)).astype(np.float32)
    batch = np.repeat([0, 1, 2], 32)
    return coords, m, y, batch


def test_default_is_c1_and_global_requires_explicit_false():
    assert SMFVI_GF is SMFVI_GF_C1_Guardrailed is SMFVIGF_Paired
    xy, m, y, b = toy_data()
    net = SMFVI_GF(12, 3, 16)
    assert net.c1_guardrail is True
    with pytest.raises(TypeError, match="True or False"):
        SMFVI_GF(12, 3, 16, c1_guardrail=None)
    with pytest.raises(ValueError, match="c1_guardrail=False"):
        net.fit_integration(xy, m, y, b, seed=7, epochs=2, global_hsic_weight=.35)

    def fit(**kwargs):
        torch.manual_seed(7)
        model = SMFVI_GF(12, 3, 16, **kwargs)
        return model.fit_integration(xy, m, y, b, seed=7, epochs=3)

    guarded, explicit = fit(), fit(c1_guardrail=True)
    control = fit(c1_guardrail=False)
    np.testing.assert_array_equal(guarded.embedding, explicit.embedding)
    np.testing.assert_array_equal(guarded.latent, explicit.latent)
    np.testing.assert_array_equal(control.embedding, control.latent)
    assert guarded.embedding.shape == guarded.latent.shape == (len(xy), 16)
    assert 0 < guarded.mean_overlap <= 1
    assert not np.allclose(guarded.latent, control.latent)
    assert np.isfinite(guarded.embedding).all()


def test_overlap_matches_dense_cosine_on_supported_points():
    _, x, _, b = toy_data()
    features = x.astype(float)
    features /= np.linalg.norm(features, axis=1)[:, None]
    cosine = features @ features.T
    np.fill_diagonal(cosine, -np.inf)
    same = b[:, None] == b[None]
    cross = np.where(same, -np.inf, cosine)
    within = np.where(same, cosine, -np.inf)
    ratio = np.sort(cross, axis=1)[:, -5:].mean(1) / np.sort(within, axis=1)[:, -5:].mean(1)
    for block in (1, 7, 256):
        scores = estimate_unsupervised_c1_overlap(x, b, block_size=block)
        np.testing.assert_allclose(scores["weights"], np.clip((ratio - .52) / .28, 0, 1), atol=1e-7)
        np.testing.assert_array_equal(scores["anchor_idx"], np.argsort(-cross, axis=1)[:, :3])
        assert (b[scores["anchor_idx"]] != b[:, None]).all()


def test_typed_integration_inputs_and_one_section_output():
    xy, m, y, b = toy_data()
    net = SMFVI_GF(12, 3, 16).double()
    with pytest.raises(ValueError, match="feature dimensions"):
        net.fit_integration(xy, m, y[:, :1], b, seed=7, epochs=2)
    with pytest.raises(ValueError, match="feature dimensions"):
        net.fit_integration(xy, m[:, :2], y, b, seed=7, epochs=2)
    with pytest.raises(ValueError, match="tech_dim"):
        net.fit_integration(xy, m, y, np.zeros_like(b), seed=7, epochs=2)
    fit = net.fit_integration(xy, m, y, b, seed=7, epochs=2)
    assert fit.latent.dtype == np.float64 and np.isfinite(fit.embedding).all()
    net = SMFVI_GF(12, 1, 16)
    lone = net.fit_integration(xy, m, y, np.zeros_like(b), seed=7, epochs=2)
    assert lone.mean_overlap == 0
    np.testing.assert_array_equal(lone.embedding, lone.latent)


def test_small_groups_no_cross_batch_and_no_overlap():
    b = np.repeat([0, 1], 5)
    x = np.eye(2)[b]
    for features, batches in ((x, b), (x, np.zeros(10)), (np.zeros_like(x), b),
                              (x[:1], b[:1]), (x, np.arange(10))):
        scores = estimate_unsupervised_c1_overlap(features, batches)
        assert scores["mean_weight"] == 0
        z = torch.randn(len(features), 5, requires_grad=True)
        penalty = c1_guardrailed_alignment_loss(
            z, torch.ones(len(z), 2), torch.from_numpy(scores["weights"]),
            torch.from_numpy(scores["anchor_idx"]), np.random.default_rng(42))
        penalty.backward()
        assert penalty.item() == 0 and torch.count_nonzero(z.grad).item() == 0
    # One possible cross-batch neighbor, no fictitious same-batch anchor.
    out = estimate_unsupervised_c1_overlap(np.ones((5, 2)), np.array([0, 0, 0, 0, 1]))
    np.testing.assert_array_equal(out["weights"], [1, 1, 1, 1, 0])
    np.testing.assert_array_equal(out["anchor_idx"][:4], np.tile([4, -1, -1], (4, 1)))


def test_guardrail_has_no_direct_gradient_on_unsupported_spots():
    torch.manual_seed(9)
    z = torch.randn(80, 6, requires_grad=True)
    b = torch.eye(2)[torch.arange(80) % 2]
    weights = torch.ones(80)
    weights[:20] = 0
    idx = (torch.arange(80)[:, None] + torch.tensor([1, 3, 5])) % 80
    loss = c1_guardrailed_alignment_loss(z, b, weights, idx, np.random.default_rng(19))
    loss.backward()
    assert loss.isfinite() and loss.item() > 0
    assert torch.count_nonzero(z.grad[:20]) == 0
    assert torch.count_nonzero(z.grad[20:]) > 0 and torch.isfinite(z.grad).all()


def test_support_readout_ignores_scale_and_uses_no_labels():
    _, m, y, _ = toy_data()
    z = y[:, :8]
    a = support_preserving_readout(z, m, .15)
    b = support_preserving_readout(z, m.astype(float) * 7., .15)
    np.testing.assert_allclose(a @ a.T, b @ b.T, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(support_preserving_readout(z, m, 1.), z)
    with pytest.raises(ValueError):
        support_preserving_readout(z, m, -1.)
    with pytest.raises(ValueError):
        estimate_unsupervised_c1_overlap(m, np.full(len(m), np.nan))


def test_optional_loss_dense_value_gradient_and_training_only_rows():
    xy, m, y, _ = toy_data()
    target = torch.tensor(y[:64], dtype=torch.float64)
    x = torch.tensor(y[8:72], dtype=torch.float64, requires_grad=True)
    module = LaplacianConsistency(xy[:64], m[:64], target, sigma=.19)
    assert module.laplacian.is_sparse and module.laplacian.size() == (64, 64)
    assert not module.reference.requires_grad
    graph = build_coupled_graph(xy[:64], m[:64], sigma=.19)
    lap = torch.tensor(np.eye(64) - graph.normalized.toarray())

    def amp(value):
        return ((lap @ (value @ module.basis)).square().mean(0) + 1e-6).sqrt()

    dense = (amp(x) - amp(target)).square().mean()
    sparse = module(x)
    torch.testing.assert_close(sparse, dense, atol=1e-13, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(sparse, x)[0], torch.autograd.grad(dense, x)[0],
                               atol=1e-13, rtol=0)
    assert module(target).item() == 0
    with pytest.raises(ValueError):
        LaplacianConsistency(xy, m, target, sigma=.19)


@pytest.mark.parametrize("mux", [False, True])
def test_chebyshev_training_uses_the_verified_walk(monkeypatch, mux):
    """Exercise the actual paired optimizer with and without the extra loss."""
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from m4a_equivalence import walk_generator
    from scipy.linalg import expm

    xy, m, y, _ = toy_data()
    fold = PairedFold(np.arange(64), np.arange(72, 96), xy.astype(float) * 30., xy,
                      m.astype(float), m[:, :2], y[:64], np.zeros(16), np.ones(16))
    sigma = 2. if mux else 2.2
    generator, _ = walk_generator(fold.xy_all, fold.mf_all, 20, sigma)
    dense = (expm(generator.toarray()) @ fold.mf_all).astype(np.float32)
    kwargs = dict(seed=7, mux=mux, epochs=4, laplacian_weight=.02 if mux else 0.,
                  diffusion="chebyshev")
    actual = train_paired(fold, **kwargs)
    calls = []

    def reference(model, xy_all, companion, **options):
        assert model.diffusion == "chebyshev" and options == {"sigma": sigma}
        np.testing.assert_array_equal(xy_all, fold.xy_all)
        np.testing.assert_array_equal(companion, fold.mf_all)
        calls.append(1)
        return dense

    monkeypatch.setattr(SMFVI_GF, "coupled_features", reference)
    expected = train_paired(fold, **kwargs)
    assert calls == [1]
    for prediction, oracle in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(prediction, oracle)


def test_training_boundary_excludes_guard_and_query_rna_with_and_without_laplacian():
    xy, m, y, _ = toy_data()
    data = dict(tr_idx=np.arange(64), va_idx=np.arange(72, 96), xy_all=xy*30,
                coord_all=xy, mf_all=m, tech_all=m[:, :2], y_tr=y[:64],
                y_mu=np.zeros(16, "f4"), y_sd=np.ones(16, "f4"), y_va_raw=y[72:])
    fold = PairedFold.from_phase4(data)
    assert not hasattr(fold, "y_va_raw")
    data["y_va_raw"] = np.full_like(y[72:], 1e6)
    poison = PairedFold.from_phase4(data)
    baseline, _ = train_paired(fold, seed=7, epochs=3)
    unguarded, _ = train_paired(poison, seed=7, epochs=3, c1_guardrail=False)
    # A single section supplies no alignment pairs. Only the Laplacian toggle changes the loss.
    np.testing.assert_array_equal(baseline, unguarded)
    ablation, _ = train_paired(fold, seed=7, epochs=3, laplacian_weight=.02)
    repeated, _ = train_paired(poison, seed=7, epochs=3, laplacian_weight=.02)
    np.testing.assert_array_equal(ablation, repeated)
    assert not np.array_equal(baseline, ablation)
    heat, _ = train_paired(fold, seed=7, epochs=3, diffusion="chebyshev")
    assert not np.allclose(heat, baseline) and np.isfinite(heat).all()
    with pytest.raises(ValueError, match="RNA outside training"):
        PairedFold.from_phase4(dict(data, y_tr=y))
    with pytest.raises(ValueError, match="Overlapping"):
        PairedFold.from_phase4(dict(data, va_idx=np.arange(60, 96)))


def test_scripts_and_workers_lock_single_thread_before_numerics():
    scripts = list((ROOT / "scripts").glob("*.py")) + [ROOT / "src/smfvi_ft/m2/worker.py"]
    for path in scripts:
        source = path.read_text()
        tree = ast.parse(source)
        imports = [(n.lineno, n.names[0].name if isinstance(n, ast.Import) else n.module or "")
                   for n in tree.body if isinstance(n, (ast.ImportFrom, ast.Import))]
        first = min(i for i, name in imports if name.split(".")[0] in
                    {"numpy", "scipy", "torch", "sklearn", "pandas", "matplotlib"})
        start = "\n".join(source.splitlines()[:first-1])
        assert all(key in start for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")), path
        assert (first, "torch") in imports, path
        for key in ("torch.set_num_threads(1)", "torch.set_num_interop_threads(1)"):
            assert key in source, path
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"set_num_threads", "set_num_interop_threads"}):
                assert ast.literal_eval(node.args[0]) == 1, path
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    for child in ("replay", "interpolation"):
        source = (ROOT / f"src/smfvi_ft/m2/{child}.py").read_text()
        assert source.index("from .worker import") < source.index("import numpy")


def test_historical_script_entry_points_include_m3_dependencies():
    previous = sys.path.copy()
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import phase4_gse263333_benchmark as mux
        import phase4_real_multiomics_benchmark as protein
        assert callable(mux._to_sparse_torch)
        assert protein.train_smfvi_gf_paired.__defaults__ == (95,)
    finally:
        sys.path[:] = previous


def test_prediction_cache_validates_keys_and_contents(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from m4a_paired import prediction

    def unexpected():
        raise AssertionError("Cache hit should not refit")

    value = np.arange(12, dtype=np.float32).reshape(4, 3)
    np.testing.assert_array_equal(prediction(tmp_path, "first", lambda: value), value)
    np.testing.assert_array_equal(prediction(tmp_path, "first", unexpected), value)
    path = tmp_path / "first.npz"
    path.rename(tmp_path / "second.npz")
    with pytest.raises(ValueError, match="cache integrity"):
        prediction(tmp_path, "second", unexpected)
    np.savez(path, pred=value + 1, key="first", checksum="bad")
    with pytest.raises(ValueError, match="cache integrity"):
        prediction(tmp_path, "first", unexpected)
