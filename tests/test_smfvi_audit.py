"""Unit tests for the model-agnostic three-tier `smfvi_audit` public API and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

for _key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_key] = "1"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import anndata as ad
import numpy as np
import pytest

import smfvi_audit as sa
from smfvi_gf import audit_api as gf_audit_api
from smfvi_gf.cli import main as cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_reexports_and_public_symbols():
    for name in (
        "project_c2nl_readout",
        "audit_gauge_perturbation",
        "certify_linear_resolution",
        "audit_graph_stability",
        "C2NLProjectionReport",
        "GaugeAuditReport",
        "ResolutionCertificateReport",
        "GraphStabilityReport",
    ):
        assert hasattr(sa, name)
        assert getattr(gf_audit_api, name) is getattr(sa, name)


def test_project_c2nl_readout_numpy_torch_anndata_and_gauge_invariance():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(32, 4))
    ref_h = np.eye(3)
    w = np.array([0.2, 0.5, 0.3])
    w_bio = rng.normal(size=(4, 5))
    w_tech = rng.normal(size=(3, 5))

    def decoder_base(zb, hb):
        return np.tanh(zb @ w_bio) + hb @ w_tech + 0.3 * (zb[:, :1] * (hb @ w_tech))

    # Arbitrary functional gauge shift psi(z) leaves F(z, h) invariant when subtracted from tech
    def decoder_shifted(zb, hb):
        psi = 0.7 * np.sin(zb[:, :1]) + 0.4
        return (np.tanh(zb @ w_bio) + psi) + (hb @ w_tech + 0.3 * (zb[:, :1] * (hb @ w_tech)) - psi)

    rep1 = sa.project_c2nl_readout(decoder_base, z, ref_h, ref_weights=w)
    rep2 = sa.project_c2nl_readout(decoder_shifted, z, ref_h, ref_weights=w)
    np.testing.assert_allclose(rep1.bio_readout, rep2.bio_readout, atol=1e-12)
    assert rep1.max_c2nl_residual < 1e-13
    assert rep1.idempotence_error < 1e-13
    assert rep1.bio_readout.shape == (32, 5)
    assert rep1.technical_residual.shape == (32, 3, 5)

    # PyTorch decoder & AnnData / SpatialData inputs
    w_bio_t = torch.from_numpy(w_bio.astype(np.float32))
    w_tech_t = torch.from_numpy(w_tech.astype(np.float32))
    rep_t = sa.project_c2nl_readout(
        lambda zb, hb: torch.tanh(zb @ w_bio_t) + hb @ w_tech_t,
        torch.from_numpy(z.astype(np.float32)),
        torch.eye(3, dtype=torch.float32),
        ref_weights=w,
    )
    assert rep_t.max_c2nl_residual < 1e-6
    assert rep_t.idempotence_error < 1e-6

    adata = ad.AnnData(np.zeros((32, 5), dtype=np.float32))
    adata.obsm["X_frozen"] = z.astype(np.float32)
    sdata = SimpleNamespace(tables={"table": adata})
    rep_sd = sa.project_c2nl_readout(decoder_base, sdata, ref_h, ref_weights=w, embedding_key="X_frozen")
    np.testing.assert_allclose(rep_sd.bio_readout, rep1.bio_readout, atol=1e-6)


def test_audit_gauge_perturbation_arrays_anndata_and_support_warning():
    rng = np.random.default_rng(17)
    n = 120
    z = rng.normal(size=(n, 6)).astype(np.float32)
    cond = (np.arange(n) % 3).astype(np.int64)
    y = (z @ rng.normal(0, 0.5, (6, 5)) + rng.normal(0, 0.6, (3, 5))[cond] + 0.05 * rng.normal(size=(n, 5))).astype(
        np.float32
    )

    rep = sa.audit_gauge_perturbation(
        z, cond, y, eps_budget=0.015, epochs=35, n_restarts=1, n_steps=25, seed=17
    )
    assert rep.projected_within_budget
    assert rep.max_c2nl_residual < 1e-6
    assert rep.n_samples == n and rep.embedding_dim == 6 and rep.target_dim == 5

    # AnnData & SpatialData interface with disjoint embeddings triggering support warning
    z_disjoint = np.zeros((n, 6), dtype=np.float32)
    z_disjoint[cond == 0, 0] = 5.0
    z_disjoint[cond == 1, 1] = 5.0
    z_disjoint[cond == 2, 2] = 5.0
    adata = ad.AnnData(y)
    adata.obsm["X_ext"] = z_disjoint
    adata.obs["batch"] = cond
    sdata = SimpleNamespace(tables={"table": adata})
    rep_warn = sa.audit_gauge_perturbation(
        sdata, "batch", embedding_key="X_ext", eps_budget=0.015, epochs=25, n_restarts=1, n_steps=20, seed=17
    )
    assert rep_warn.support_coverage_warning is not None
    assert rep_warn.projected_within_budget


def test_certify_linear_resolution_all_failure_modes():
    basis = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64) / 4.0

    # 1. Operator failure (missing modes -> deficit = 2)
    r_op = sa.certify_linear_resolution(basis[:2], np.eye(4), radius=1.0, noise_budget=0.05, tol=0.25)
    assert not r_op.operator_pass and not r_op.certified
    assert r_op.failure_reason == "operator_fail"
    assert r_op.missing_mode_deficit == 2 and r_op.null_space_dim == 2

    # 2. Certified when operator AND source pass
    y_ok = basis @ np.array([0.4, -0.3, 0.2, 0.1])
    r_ok = sa.certify_linear_resolution(basis, np.eye(4), y_ok, radius=1.0, noise_budget=0.05, tol=0.25)
    assert r_ok.operator_pass and r_ok.source_feasible and r_ok.certified
    assert r_ok.failure_reason == "certified"
    assert r_ok.missing_mode_deficit == 0

    # 3. Operator passes, source fails (infeasible under radius=1, noise_budget=0.05)
    y_bad = y_ok + np.array([0.5, -0.5, 0.5, -0.5])
    r_src = sa.certify_linear_resolution(basis, np.eye(4), y_bad, radius=1.0, noise_budget=0.05, tol=0.25)
    assert r_src.operator_pass and not r_src.source_feasible and not r_src.certified
    assert r_src.failure_reason == "source_infeasible"
    assert r_src.min_source_noise_max > 0.05


def test_audit_graph_stability_detects_tiny_degree_and_regularizes():
    rng = np.random.default_rng(17)
    grid = np.indices((8, 8)).reshape(2, -1).T.astype(np.float64) * 0.1
    feat = np.column_stack([np.sin(grid[:, 0] * 4.0), np.cos(grid[:, 1] * 4.0), rng.normal(0, 0.2, (len(grid), 4))])
    # Clean grid without distant isolated spots
    rep_clean = sa.audit_graph_stability(grid, feat, sigma=0.15, k=12, reg_lambda=1e-2, n_states=6)
    assert rep_clean.n_tiny_degree == 0
    assert rep_clean.partition_ari_canon_vs_thresholded == pytest.approx(1.0)

    # Inject a far-field boundary spot with 0 < degree <= 1e-12
    grid_out = np.vstack([grid, np.array([[2.6, 2.6]])])
    feat_out = np.vstack([feat, rng.normal(0, 1.0, (1, feat.shape[1]))])
    rep_fragile = sa.audit_graph_stability(grid_out, feat_out, sigma=0.15, k=12, reg_lambda=1e-2, n_states=6)
    assert rep_fragile.n_tiny_degree == 1
    assert not rep_fragile.stable and rep_fragile.warning is not None
    assert rep_fragile.partition_ari_reg_vs_reg_perturbed >= 0.95
    assert rep_fragile.max_regularized_band_norm < rep_fragile.max_canonical_band_norm


def test_cli_three_tier_demos_and_tutorial_03(capsys):
    for cmd in (
        ["audit-gauge", "--demo", "--epochs", "20", "--steps", "15"],
        ["certify-resolution", "--demo"],
        ["audit-graph", "--demo"],
    ):
        assert cli_main(cmd) == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload, dict)

    nb = json.loads((ROOT / "tutorials/03_audit_any_spatial_model.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"] and cell["execution_count"] is None
