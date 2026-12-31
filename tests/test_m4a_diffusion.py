"""Numerical, sparsity and autograd contracts for the M4a spatial kernel."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse
from scipy.linalg import expm
from scipy.spatial.distance import cdist
import torch

from smfvi_ft.model_smfvi_gf import SMFVI_GF, coupled_modality_diffusion
from smfvi_ft.sparse_diffusion import (
    build_coupled_graph, chebyshev_filter, chebyshev_heat, chebyshev_trace,
    coupled_affinity, coupled_transition, heat_coefficients, lazy_power_coefficients, torch_sparse,
)
from smfvi_ft.spatial_topology import coupled_spectral_dimension


def fixture():
    rng = np.random.default_rng(56)
    xy = rng.normal(size=(57, 2))
    x = rng.normal(size=(57, 7))
    return xy, x


def dense(xy, x, k=7, sigma=.72, delta=3.):
    """An independent all-pairs oracle on distinct, untied positions."""
    ds, dx = (cdist(y, y, metric="sqeuclidean") for y in (xy, x))
    ix = np.argsort(ds, axis=1)[:, 1:k+1]
    rows = np.arange(len(xy))[:, None]
    dx_scale = np.median(dx[rows, ix]) if delta is None else delta**2
    w = np.exp(-.5 * (ds / sigma**2 + dx / dx_scale))
    mask = np.zeros_like(w)
    mask[rows, ix] = 1.
    w *= mask
    p = w / w.sum(1)[:, None]
    w = (w + w.T) / 2
    d = w.sum(1)
    return p, w / np.sqrt(d[:, None] * d[None, :]), w / d[:, None]


@pytest.mark.parametrize("delta", [None, 3.])
def test_coupled_graph_dense_oracle_and_block_independence(delta):
    xy, x = fixture()
    p, s, walk = dense(xy, x, delta=delta)
    kwargs = dict(sigma=.72, delta=delta, k=7)
    graph = build_coupled_graph(xy, x, block_edges=3, **kwargs)
    default = build_coupled_graph(xy, x, **kwargs)
    transition = coupled_transition(xy, x, **kwargs)
    assert sparse.isspmatrix_csr(graph.normalized) and sparse.isspmatrix_csr(transition)
    assert graph.nbytes == sum(a.nbytes for a in (graph.normalized.indices, graph.normalized.indptr,
                                                 graph.normalized.data, graph.degree))
    np.testing.assert_allclose(transition.toarray(), p, atol=1e-14, rtol=0)
    np.testing.assert_allclose(graph.normalized.toarray(), s, atol=1e-14, rtol=0)
    np.testing.assert_array_equal(default.normalized.toarray(), graph.normalized.toarray())
    np.testing.assert_allclose(graph.laplacian.toarray(), np.eye(len(s)) - s, atol=1e-14)
    np.testing.assert_allclose(graph.heat(x, 2.), expm(2 * (walk - np.eye(len(s)))) @ x, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(coupled_modality_diffusion(xy, x, **kwargs), (p @ x).astype("f4"))
    assert not np.allclose(p, walk)  # directed compatibility and reversible heat differ
    assert len(np.unique(graph.degree)) == len(x)
    assert graph.normalized.nnz <= 2 * len(x) * 7


def test_spatial_and_companion_bandwidths_both_matter():
    xy, x = fixture()
    baseline = coupled_transition(xy, x, sigma=1., delta=3., k=9)
    for p in (coupled_transition(xy, x, sigma=.1, delta=3., k=9),
              coupled_transition(xy, x, sigma=1., delta=1., k=9)):
        assert np.linalg.norm((baseline - p).data) > .1
    adapted = coupled_transition(xy, 12 * x, sigma=1., delta=36., k=9)
    np.testing.assert_allclose(adapted.data, baseline.data, rtol=1e-13, atol=1e-14)


def test_permutation_equivariance_and_disconnected_components():
    xy, x = fixture()
    xy[27:] += 1000.
    graph = build_coupled_graph(xy, x, sigma=2., k=6)
    assert graph.normalized[:27, 27:].nnz == 0
    q = np.random.default_rng(71).permutation(len(x))
    relabeled = build_coupled_graph(xy[q], x[q], sigma=2., k=6)
    np.testing.assert_allclose(relabeled.heat(x[q]), graph.heat(x)[q], atol=1e-13, rtol=0)
    v = np.r_[np.ones(27), np.zeros(30)]
    np.testing.assert_allclose(graph.heat(v, time=3), v, atol=1e-13)
    np.testing.assert_allclose(graph.heat(graph.heat(x)), graph.heat(x, 2.), atol=1e-13, rtol=0)


def test_duplicate_positions_tiny_sums_singletons_and_k_cap():
    xy = np.zeros((19, 2))
    x = np.zeros((19, 3))
    for k in (1, 3, 30):
        p = coupled_transition(xy, x, k=k, block_edges=6)
        assert p.nnz == len(x) * min(k, len(x)-1) and np.count_nonzero(p.diagonal()) == 0
        np.testing.assert_allclose(p.sum(1), 1.)
    # All real affinities underflow. Paired one-hop falls back to uniform
    # non-self weights, whereas heat on isolated spots acts as the identity.
    xy[:, 0] = np.arange(len(x))
    p = coupled_transition(xy, x, k=2, sigma=1e-6)
    np.testing.assert_array_equal(p.data, .5)
    g = build_coupled_graph(xy, x, k=2, sigma=1e-6)
    np.testing.assert_array_equal(g.degree, 0.)
    np.testing.assert_allclose(g.heat(xy), xy, atol=1e-13, rtol=0)
    assert coupled_transition(xy[:1], x[:1]).nnz == 0
    np.testing.assert_allclose(build_coupled_graph(xy[:1], x[:1], sigma=1.).heat(np.ones(1)), 1.)


def test_positive_mass_at_the_historical_cutoff_preserves_constants():
    xy = np.array([[0., 0.], [7.48, 0.], [14.88, 0.]])
    m = np.zeros((3, 2))
    g = build_coupled_graph(xy, m, sigma=1., k=2)
    assert 0 < g.degree[0] < 1e-12 < g.degree[1]
    np.testing.assert_allclose(g.heat(np.ones(3)), 1., atol=1e-13, rtol=0)
    np.testing.assert_array_equal(coupled_transition(xy, m, sigma=1e-200).data, .5)
    with pytest.raises(ValueError, match="Squared delta"):
        coupled_transition(xy, m, delta=1e-200)
    with pytest.raises(ValueError, match="feature distances"):
        coupled_transition(xy, np.array([[1e28], [0], [-1e28]], dtype="f4"))


@pytest.mark.parametrize("time", [0., .125, 1., 4., 8.])
def test_torch_forward_adjoint_and_scipy_match_matrix_exponential(time):
    xy, x = fixture()
    _, s, _ = dense(xy, x)
    g = build_coupled_graph(xy, x, sigma=.72, delta=3., k=7)
    kernel = expm(time * (s - np.eye(len(x))))
    expected = kernel @ x
    y = chebyshev_heat(g.normalized, x, time, order=32)
    np.testing.assert_allclose(y, expected, rtol=0, atol=1e-11)
    signal = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    operator = torch_sparse(g.normalized, dtype=torch.float64)
    fast = chebyshev_heat(operator, signal, time, order=32)
    dual = torch.randn_like(signal)
    grad, = torch.autograd.grad((fast * dual).sum(), signal)
    np.testing.assert_allclose(fast.detach().numpy(), expected, rtol=0, atol=1e-11)
    np.testing.assert_allclose(grad.numpy(), kernel.T @ dual.numpy(), rtol=0, atol=1e-11)
    np.testing.assert_allclose(chebyshev_filter(operator, signal[:, 0], [0., 1.]).detach(),
                               s @ x[:, 0], rtol=0, atol=1e-14)
    assert abs(heat_coefficients(time, 32).sum() - 1) < 1e-12


def test_fold_model_route_is_real_heat_and_preserves_high_pass_identity():
    xy, x = fixture()
    model = SMFVI_GF(7, 0, 12, diffusion="chebyshev")
    output = model.coupled_features(xy, x, sigma=.72, delta=3., k=7, time=2.)
    _, _, walk = dense(xy, x)
    oracle = expm(2 * (walk - np.eye(len(x)))) @ x
    np.testing.assert_allclose(output, oracle, rtol=1e-6, atol=1e-7)
    assert not np.allclose(output, SMFVI_GF(7, 0, 12).coupled_features(xy, x, sigma=.72, delta=3., k=7))
    np.testing.assert_allclose(x - output, x - oracle, rtol=0, atol=1e-7)


def test_exact_clipped_and_unclipped_spectral_references_and_seeded_probes():
    xy, x = fixture()
    _, s, _ = dense(xy, x)
    eig = np.linalg.eigvalsh(s)
    assert eig.min() < -.25
    taus = np.array([1, 2, 4, 8, 16, 24])
    kwargs = dict(sigma=.72, delta=3., k_neighbors=7, tau_values=taus)
    for rho in (.5, .8):
        exact = np.mean(np.clip(1-rho+rho*eig, 0, 1) ** taus[:, None], axis=1)
        ref = coupled_spectral_dimension(xy, x, lazy_rho=rho, **kwargs)
        np.testing.assert_allclose(ref["return_prob"], exact, atol=1e-12, rtol=0)
        poly = coupled_spectral_dimension(xy, x, lazy_rho=rho, backend="chebyshev", order=128,
                                          probes=None, **kwargs)
        np.testing.assert_allclose(poly["return_prob"], exact, atol=1e-11 if rho == .5 else 1e-4, rtol=0)
        np.testing.assert_array_equal(poly["return_se"], 0.)
    co = lazy_power_coefficients(taus, .8, 64)
    a, err = chebyshev_trace(sparse.csr_matrix(s), co, seed=17, probes=256, block_size=8)
    b, se = chebyshev_trace(sparse.csr_matrix(s), co, seed=17, probes=256, block_size=11)
    np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
    np.testing.assert_allclose(err, se, atol=1e-14, rtol=0)
    assert (se > 0).all() and (abs(a-exact) < 5*se).all()


def test_one_sparse_multiply_per_degree_and_shared_moments_across_times(monkeypatch):
    xy, x = fixture()
    graph = build_coupled_graph(xy, x, sigma=2., k=8)
    operations = []
    multiply = sparse.csr_matrix.__matmul__

    def counted(operator, signals):
        assert operator is graph.normalized and signals.shape[0] == len(x)
        operations.append(operator.nnz * signals.shape[1])
        return multiply(operator, signals)

    monkeypatch.setattr(sparse.csr_matrix, "__matmul__", counted)
    graph.heat(x, time=2., order=24)
    assert operations == [graph.normalized.nnz * x.shape[1]] * 24
    operations.clear()
    powers = lazy_power_coefficients([1, 2, 3, 4, 6, 8, 12, 16, 24], .8, 64)
    chebyshev_trace(graph.normalized, powers, probes=32, seed=17, block_size=8)
    assert operations == [graph.normalized.nnz * 8] * (64 * 4)


def test_sparse_auto_routing_and_live_100k_without_densification(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("dense spatial matrix or decomposition")
    for obj, key in ((sparse.csr_matrix, "toarray"), (sparse.csr_matrix, "todense"),
                     (np.linalg, "eigh"), (np.linalg, "eigvalsh")):
        monkeypatch.setattr(obj, key, reject)
    n = 100_000
    xy = np.column_stack(np.divmod(np.arange(n), 400))
    x = np.sin(xy / 9.)
    g = build_coupled_graph(xy, x, sigma=2., k=20)
    assert g.normalized.shape == (n, n) and g.normalized.nnz <= 40 * n
    assert g.nbytes < 52_000_000
    np.testing.assert_allclose(g.heat(np.ones(n), 2.), 1., atol=1e-12, rtol=0)
    y = coupled_spectral_dimension(xy[:2048], x[:2048], sigma=2., delta=1., probes=8)
    assert (y["return_se"] > 0).all() and np.isfinite(y["spectral_dim"]).all()
    with pytest.raises(ValueError, match="512"):
        coupled_spectral_dimension(xy, x, sigma=2., delta=1., backend="dense")
    with pytest.raises(ValueError, match="512"):
        chebyshev_trace(g.normalized, [1., 2.], probes=None)


@pytest.mark.parametrize("kwargs", [{"sigma": 0}, {"sigma": -1}, {"sigma": np.nan},
                                    {"sigma": 2., "delta": 0}, {"sigma": 1., "k": 0},
                                    {"sigma": 1., "k": 2.5}, {"sigma": 1., "block_edges": 0}])
def test_fail_closed_graph_parameters(kwargs):
    xy, x = fixture()
    with pytest.raises(ValueError):
        coupled_affinity(xy, x, **kwargs)


def test_fail_closed_shapes_and_numerics():
    xy, x = fixture()
    for a, b in ((xy[:0], x[:0]), (xy, x[:2]), (xy, x[:, :0]), (xy, x * np.nan)):
        with pytest.raises(ValueError):
            coupled_transition(a, b)
    g = build_coupled_graph(xy, x, sigma=1.)
    with pytest.raises(TypeError):
        chebyshev_filter(np.eye(len(x)), x, [1.])
    with pytest.raises(ValueError):
        chebyshev_heat(g.normalized, x, -1.)
    with pytest.raises(ValueError):
        chebyshev_filter(g.normalized, x[:-1], [1., 2.])
    with pytest.raises(ValueError):
        coupled_spectral_dimension(xy, x, sigma=1., delta=1., tau_values=[1., 1., 2.])
    with pytest.raises(ValueError):
        coupled_modality_diffusion(xy, x, diffusion="unknown")
