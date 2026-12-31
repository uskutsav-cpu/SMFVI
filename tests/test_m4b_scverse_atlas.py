"""Live scverse checks and independent validation of the isolated M4b trials."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from statistics import linear_regression
from types import SimpleNamespace
from xml.etree import ElementTree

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
from PIL import Image
from scipy import sparse

import smfvi_gf as gf
from smfvi_ft import SMFVI_GF
from smfvi_ft.gauge_theory import hsic_rbf
from smfvi_ft.model_smfvi_gf import coupled_modality_diffusion
from smfvi_gf._engine import RFFHSIC, AnchoredField, Settings
from smfvi_gf.cli import main

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SIZES = [5_000, 25_000, 100_000, 250_000]
GF = "SMFVI_GF"
OFFICIAL = {"MEFISTO", "SpaMosaic", "SpatialGlue", "scVI"}
LAY = "smfvi_gf_reconstructed"
OPTS = {"epochs": 2, "batch_size": 64, "audit_rows": 24, "audit_steps": 3}


def receipt(name):
    return json.loads((RESULTS / f"m4b_{name}.json").read_text())


def example():
    rng = np.random.default_rng(7)
    data = ad.AnnData(rng.poisson(0.32, (191, 45)).astype(np.float32))
    data.obs["batch"] = np.arange(len(data)) % 3
    data.obsm["spatial"] = rng.uniform(0, 40, (len(data), 2))
    return data


def test_public_api_and_canonical_operators():
    assert gf.SMFVI_GF is SMFVI_GF
    assert gf.__version__ == "1.0.0"
    assert set(gf.__all__) == {
        "SMFVI_GF",
        "fit_anndata",
        "fit_spatialdata",
        "sparse_coupled_diffusion",
        "compute_transfer_certificate",
        "audit_gauge_identifiability",
        "__version__",
    }
    data = example()
    args = data.obsm["spatial"], data.X[:, :7]
    actual = gf.sparse_coupled_diffusion(*args)
    expected = coupled_modality_diffusion(*args, diffusion="chebyshev", order=12)
    np.testing.assert_array_equal(actual, expected)
    cert = gf.compute_transfer_certificate(
        np.eye(2), np.eye(2), noise=0.01, radius=1.0, drift=0.0, tolerance=0.03
    )
    assert cert.identifiable and cert.certified


@pytest.mark.parametrize("format_", ["csr", "csc", "dense"])
def test_scverse_outputs_and_sparse_row_blocks(format_, monkeypatch):
    data = example()
    reference = gf.fit_anndata(data, copy=True, batch_key="batch", **OPTS)
    assert "smfvi_gf" not in data.uns and LAY not in data.layers
    if format_ != "dense":
        data.X = getattr(sparse, f"{format_}_matrix")(data.X)
        for cls in (sparse.csr_matrix, sparse.csc_matrix):

            def block_only(matrix, *args, original=cls.toarray, **kwargs):
                assert matrix.shape[0] <= OPTS["batch_size"], "densified the full primary matrix"
                return original(matrix, *args, **kwargs)

            monkeypatch.setattr(cls, "toarray", block_only)
    old_state = torch.random.get_rng_state()
    assert gf.fit_anndata(data, batch_key="batch", **OPTS) is data
    assert torch.equal(old_state, torch.random.get_rng_state())
    if format_ != "dense":
        assert data.X.format == format_
    for name in ("X_smfvi_gf", "X_smfvi_gf_bio"):
        z = data.obsm[name]
        assert z.shape == (len(data), 16) and z.dtype == np.float32
        assert np.isfinite(z).all() and z.std() > 0
        np.testing.assert_allclose(z, reference.obsm[name], rtol=1e-5, atol=1e-6)
    y = data.layers[LAY]
    assert y.shape == data.shape and np.isfinite(y).all() and y.min() >= 0
    np.testing.assert_allclose(y, reference.layers[LAY], rtol=1e-5, atol=1e-6)
    meta = data.uns["smfvi_gf"]
    assert meta["version"] == gf.__version__
    assert meta["wall_clock_sec"] > 0 and meta["peak_rss_gib"] > 0
    assert meta["reference_levels"] == 3 and meta["c1_status"] == "active"
    assert meta["hyperparams"]["diffusion"] == "chebyshev"
    assert meta["training"]["spot_visits"] == 2 * len(data)
    assert meta["training"]["rff_hsic_steps"] > 0
    assert meta["c2nl_rows"] == len(data) and meta["c2nl_max_abs_error"] < 1e-5
    assert meta["max_abs_technical_effect"] > 1e-4
    gap = meta["delta_id"]
    assert gap["rows"] == 24 and 0 <= gap["obs_pred_drift_rmse"] <= gap["eps_budget"]


def test_spatialdata_table_companion_alignment_and_signed_layer():
    data = example()
    data.obsm["xy"] = data.obsm.pop("spatial")
    data.layers["signed"] = data.X - 1
    aux = ad.AnnData(sparse.csc_matrix(data.X[:, :6]))
    data.obsm["protein"] = aux.X
    container = SimpleNamespace(tables={"custom": data})
    options = dict(spatial_key="xy", layer="signed", **OPTS)
    result = gf.fit_spatialdata(container, "custom", adata_aux=aux, **options)
    assert result is data
    assert data.uns["smfvi_gf"]["c1_status"] == "single_batch"
    assert data.uns["smfvi_gf"]["hyperparams"]["transform"] == "identity"
    assert data.uns["smfvi_gf"]["c2nl_max_abs_error"] == 0
    expected = data.obsm["X_smfvi_gf"].copy()
    gf.fit_anndata(data, aux_key="protein", store_reconstructed=False, **options)
    assert LAY not in data.layers
    np.testing.assert_array_equal(data.obsm["X_smfvi_gf"], expected)
    with pytest.raises(ValueError, match="same observation names"):
        gf.fit_anndata(data, adata_aux=aux[::-1], **options)
    with pytest.raises(ValueError, match="either"):
        gf.fit_anndata(data, aux_key="protein", adata_aux=aux, **options)


def test_h5ad_roundtrip_cli_and_stale_audit(tmp_path, capsys):
    data = example()
    assert gf.audit_gauge_identifiability(data, batch_key="batch", **OPTS)["source"] == "fit"
    assert "smfvi_gf" not in data.uns
    gf.fit_anndata(data, batch_key="batch", **OPTS)
    path = tmp_path / "fitted.h5ad"
    data.write_h5ad(path)
    stored = gf.audit_gauge_identifiability(ad.read_h5ad(path))
    assert stored["source"] == "stored" and stored["c2nl_rows"] == len(data)
    assert main(["audit", str(path)]) == 0
    assert json.loads(capsys.readouterr().out) == stored
    with pytest.raises(ValueError, match="different rows"):
        gf.audit_gauge_identifiability(data[:10])
    with pytest.raises(ValueError, match="refit"):
        gf.audit_gauge_identifiability(data, epochs=3)
    assert main(["info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["torch_threads"] == info["torch_interop_threads"] == 1
    assert set(info["thread_config"].values()) == {"1"}


def test_c2nl_for_every_context_on_unbalanced_rows():
    """Re-evaluate the uncentered decoder independently at every one-hot context."""
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(72)
        model = AnchoredField(5, 11, 3, Settings()).eval()
        labels = torch.tensor([0] * 12 + [1, 2])
        n = len(labels)
        batch = torch.rand(n, 2), torch.randn(n, 5), torch.randn(n, 5)
        pred, bio, z, _, delta = model(*batch, labels)
        dec = model.field.dec
        raw = torch.stack([dec(torch.cat([z, h.expand(n, -1)], 1)) for h in torch.eye(3)], 1)
        torch.testing.assert_close(delta, raw - raw.mean(1, keepdim=True))
        torch.testing.assert_close(pred - bio, delta[torch.arange(n), labels])
        assert delta.mean(1).abs().max() < 1e-5 and delta.abs().max() > 1e-3
        assert (pred - bio).mean(0).abs().max() > 1e-3


def test_no_c1_pull_without_shared_support():
    data = example()
    data.obs["batch"] = np.arange(len(data)) % 2
    data.obsm["isolated"] = np.eye(2, dtype=np.float32)[data.obs["batch"].to_numpy()]
    gf.fit_anndata(data, batch_key="batch", aux_key="isolated", **OPTS)
    meta = data.uns["smfvi_gf"]
    assert meta["c1_status"] == "no_overlap"
    assert meta["c1"]["mean_weight"] == meta["training"]["rff_hsic_steps"] == 0
    assert meta["c2nl_max_abs_error"] < 1e-5


def test_hsic_approximation_has_gradients_and_matches_5k_oracle():
    x = torch.randn(256, 4, generator=torch.Generator().manual_seed(30), requires_grad=True)
    y = torch.eye(2)[(x[:, 0] > 0).long()]
    loss = RFFHSIC(4, 2, 512, 58)(x, y, sigma_x=2.0, sigma_y=1.0)
    exact = hsic_rbf(x.detach(), y, sigma_x=2.0, sigma_y=1.0)
    assert abs(float(loss.detach() - exact)) < 0.05
    loss.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
    oracle = receipt("atlas_scaling_stats")["hsic"]
    assert oracle["n"] == 5000 and oracle["features"] == 128 and oracle["draws"] == 16
    error = abs(oracle["exact"] - oracle["rff"])
    assert error == pytest.approx(oracle["absolute_error"])
    assert error < oracle["tolerance"] and error < 0.05 * oracle["exact"]
    assert abs(oracle["mean"] - oracle["exact"]) < oracle["sd"]


def test_full_atlas_coverage_ph_and_replay():
    stats = receipt("atlas_scaling_stats")
    replay = receipt("gf_replay")
    assert (
        replay["worker_sha256"]
        == hashlib.sha256((ROOT / "m4b_atlas_worker.py").read_bytes()).hexdigest()
    )
    assert stats["sizes"] == SIZES
    assert (stats["genes"], stats["proteins"], stats["batches"]) == (500, 32, 4)
    series = [r for r in stats["trials"] if r["method"] == GF]
    assert [r["n"] for r in series] == SIZES
    for r, old in zip(series, replay["trials"], strict=True):
        n = r["n"]
        assert r["status"] == old["status"] == "completed"
        for key in (
            "n",
            "input_sha256",
            "embedding_sha256",
            "training",
            "ph",
            "c2nl_max_abs_error",
            "delta_id",
        ):
            assert r[key] == old[key]
        assert r["embedding_shape"] == [n, 16]
        assert 0 < r["nnz"] < n * 500 and r["hyperparams"]["store_reconstructed"]
        assert r["c1"]["status"] == "active" and r["max_abs_technical_effect"] > 0
        assert r["c2nl_rows"] == n and 0 <= r["c2nl_max_abs_error"] < 1e-5
        assert r["delta_id"]["obs_pred_drift_rmse"] <= r["delta_id"]["eps_budget"]
        steps = r["training"]
        assert steps["dtype"] == "float32"
        assert steps["epochs"] == steps["min_visits"] == steps["max_visits"] == 20
        assert steps["spot_visits"] == 20 * n
        assert steps["steps"] == steps["rff_hsic_steps"] == 20 * math.ceil(n / 512)
        phases = r["phase_seconds"]
        assert set(phases) == {"graph_chebyshev", "training", "inference_audit", "landmark_ph"}
        assert min(phases.values()) > 0
        assert sum(phases.values()) == pytest.approx(r["wall_clock_sec"])
        ph = r["ph"]
        assert ph["landmarks"] == ph["strata"] * ph["per_stratum"] == 512
        assert ph["h0_finite"] == 511 and ph["h1_finite"] > 0
        assert all(0 < ph[f"h{i}_max_lifetime"] <= ph[f"h{i}_total_persistence"] for i in (0, 1))
    assert series[-1]["training"]["spot_visits"] == 5_000_000
    assert 0.1 < series[-1]["peak_rss_gib"] < 32
    assert 0 < stats["exponents"][GF]["alpha"] < 1.35


def test_scaling_table_rss_and_completed_only_exponents():
    stats = receipt("atlas_scaling_stats")
    rows = stats["trials"]
    assert stats["hardware"]["platform"] == "darwin" and stats["rss_unit"] == "bytes"
    assert stats["limits"]["peak_rss_gib"] == 8.0
    assert stats["limits"]["external_process_sec"] == 180
    with (RESULTS / "m4b_atlas_scaling_runs.csv").open() as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(rows) == 24
    methods = OFFICIAL | {GF, "Original_SMFVI"}
    for n in SIZES:
        subset = [r for r in rows if r["n"] == n]
        assert {r["method"] for r in subset} == methods
        assert len({r["input_sha256"] for r in subset}) == 1
    for row, txt in zip(rows, table, strict=True):
        for key in (
            "method",
            "n",
            "status",
            "loadavg_1m",
            "active_python_procs",
            "parallel_contention_detected",
        ):
            assert str(row[key]) == txt[key]
        for key in ("wall_clock_sec", "peak_rss_gib"):
            assert row[key] == float(txt[key]) > 0
        assert row["threads"] == row["interop_threads"] == 1 and row["nice"] >= 10
        busy = row["active_python_procs"] > 0 or row["loadavg_1m"] >= stats["hardware"]["cores"]
        assert row["parallel_contention_detected"] is busy
        kernel = max(row["ru_maxrss_self"], row["ru_maxrss_wait4"]) / 2**30
        assert 0 < row["peak_rss_gib"] == kernel <= 8
        assert 0 < row["psutil_peak_gib"] <= kernel + 0.01
        assert kernel == pytest.approx(row["psutil_peak_gib"], rel=0.1)
    for method in methods:
        fits = stats["exponents"][method]
        done = [r for r in rows if r["method"] == method and r["status"] == "completed"]
        assert len(done) == fits["n_completed"] >= 1
        for exp, key in (("alpha", "wall_clock_sec"), ("beta", "peak_rss_gib")):
            if len(done) < 2:
                assert fits[exp] is None
                continue
            x = [math.log(r["n"]) for r in done]
            y = [math.log(r[key]) for r in done]
            assert fits[exp] == pytest.approx(linear_regression(x, y).slope)


def test_official_provenance_and_stop_reasons():
    registry = json.loads((ROOT / "baselines_registry.json").read_text())["records"]
    official = {b["baseline_id"]: b for b in registry}
    for r in receipt("atlas_scaling_stats")["trials"]:
        method, n = r["method"], r["n"]
        if method == GF:
            continue
        if method in OFFICIAL:
            p = r["provenance"]
            assert p["verified"] is True
            for key in (
                "implementation",
                "version_or_commit",
                "implementation_sha256",
                "adapter_sha256",
                "environment_sha256",
                "parameters",
            ):
                assert p[key] == official[method][key]
        assert r["status"] in {"completed", "oom_guard", "timeout", "failed"}
        if r["status"] == "completed":
            assert r["exit_code"] == 0 and r["embedding_shape"][0] == n
            assert re.fullmatch("[0-9a-f]{64}", r["embedding_sha256"])
            assert 0 < r["wall_clock_sec"] <= r["process_wall_clock_sec"] <= 181
            continue
        assert r["reason"] and "embedding_sha256" not in r
        if r["status"] == "timeout":
            assert r["exit_code"] == -9 and 180 <= r["watchdog_stop_sec"] < 181
        elif r["status"] == "failed":
            assert r["exit_code"] != 0 or "Worker exit" in r["reason"]
        elif r["guard"] == "preflight":
            factor = {"Original_SMFVI": 2, "MEFISTO": 6, "SpatialGlue": 2}[method]
            assert r["required_gib"] == 8 * factor * n * n / 2**30 > 8
            assert r["exit_code"] == 0 and "watchdog_stop_sec" not in r
        elif r["guard"] == "host_pressure":
            assert r["exit_code"] == -9 and 0 < r["watchdog_stop_sec"] < 180
            assert r["pressure_peak"] >= 4 or (
                r["pressure_peak"] >= 2 and r["swap_growth_5s_gib"] >= 0.25
            )
        else:
            assert r["guard"] == "watchdog" and r["group_sampled_peak_gib"] >= 8


def test_fresh_wheel_install_and_cli_receipt():
    proof = receipt("install_verification")
    assert proof["wheel"] == "smfvi_gf-1.0.0-py3-none-any.whl"
    assert re.fullmatch("[0-9a-f]{64}", proof["sha256"])
    for key in (
        "outside_repo",
        "imports_from_venv",
        "isolated_venv",
        "pythonpath_unset",
        "passed",
        "bundled_engine_matches",
        "temporary_venv_and_build_removed",
        "h5ad_roundtrip",
        "pip_check",
        "spatialdata_duck",
    ):
        assert proof[key] is True
    assert proof["cwd"] == "/tmp" and proof["version"] == gf.__version__
    for kind in ("csr", "csc", "dense_float32"):
        check = proof["anndata"][kind]
        assert check["passed"] and check["finite"] and check["reconstructed"]
        assert check["shape"] == [128, 16] and check["c2nl_max_abs_error"] < 1e-5
    actual = proof["spatialdata_official"]
    assert actual["passed"] and actual["c2nl_max_abs_error"] < 1e-5
    for cmd in ("info", "audit", "benchmark"):
        assert proof["cli"][cmd + "_exit_code"] == 0


def test_vector_figure_and_print_resolution():
    fig = ROOT / "figures/fig_m4b_atlas_scaling"
    assert fig.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
    svg = ElementTree.parse(fig.with_suffix(".svg"))
    assert not svg.findall(".//{*}image")
    labels = " ".join(svg.getroot().itertext())
    for key in (
        "SMFVI-GF",
        "Original SMFVI",
        *OFFICIAL,
        "X_smfvi_gf_bio",
        LAY,
        "RFF-HSIC",
        "250,000",
    ):
        assert key in labels
    with Image.open(fig.with_suffix(".png")) as png:
        assert min(png.size) >= 2100 and png.info["dpi"] == pytest.approx((300, 300), abs=0.01)


@pytest.mark.parametrize("limit", ["time", "memory"])
def test_live_watchdog_stops_a_private_child(monkeypatch, tmp_path, limit):
    """Use a tiny cap or deadline to exercise real process-group termination safely."""
    monkeypatch.syspath_prepend(str(ROOT))
    import m4b_atlas_scaling_benchmark as bench

    monkeypatch.setattr(bench, "mac_pressure", lambda: 1)
    monkeypatch.setattr(bench, "TIMEOUT", 0.25 if limit == "time" else 5)
    if limit == "memory":
        monkeypatch.setattr(bench, "CAP", 1024)
    cmd = [sys.executable, "-I", "-B", "-c", "import os,time; os.nice(10); time.sleep(15)"]
    result = bench.supervise(cmd, "scVI", tmp_path)
    assert result["guard"] == "watchdog" and result["exit_code"] == -9
    assert result["status"] == ("timeout" if limit == "time" else "oom_guard")
    assert 0 < result["watchdog_stop_sec"] <= result["process_wall_clock_sec"]
    if limit == "memory":
        assert result["group_sampled_peak_gib"] >= bench.CAP / 2**30
    else:
        assert result["watchdog_stop_sec"] >= bench.TIMEOUT


def test_retime_rejects_changed_fixtures_and_parameters(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT))
    import m4b_atlas_scaling_benchmark as bench

    prior = receipt("atlas_scaling_stats")
    runs = receipt("atlas_scaling_stats")["trials"]
    monkeypatch.setattr(bench, "STATS", tmp_path / "out.json")
    monkeypatch.setattr(bench, "RUNS", tmp_path / "out.csv")
    first = next(r for r in runs if r["method"] == GF)
    digest = first["input_sha256"]
    first["input_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="different synthetic inputs"):
        bench.publish(runs, {}, tmp_path, prior)
    first["input_sha256"] = digest
    first["hyperparams"]["epochs"] += 1
    with pytest.raises(RuntimeError, match="Changed model settings"):
        bench.publish(runs, {}, tmp_path, prior)
    assert not bench.STATS.exists() and not bench.RUNS.exists()
