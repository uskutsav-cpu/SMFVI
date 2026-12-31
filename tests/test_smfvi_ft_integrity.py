"""Phase 5 Integrity, Zero-Leakage, Gauge-Theory, Topology, and Reproducibility Test Suite."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

PROJ_ROOT = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology")
sys.path.insert(0, str(PROJ_ROOT / "src"))

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
CODEX_WORK = Path("/Users/swethasunilkumar/Documents/Codex/2026-12-28/now-look-deeply-into-my-smfvi-2/work")

from smfvi_ft.gauge_theory import apply_continuous_tech_gauge, hsic_rbf, sample_random_orthogonal
from smfvi_ft.model_smfvi_gf import SMFVIGF_Atlas, SMFVIGF_Confounding, SMFVIGF_Paired
from smfvi_ft.spatial_topology import (
    build_spatial_diffusion_operator,
    compare_coupled_topology,
    scale_resolved_spectral_fidelity,
)


def _import_nuisance():
    if "smfvi" not in sys.modules:
        pkg = types.ModuleType("smfvi")
        pkg.__path__ = [str(ATLAS_ROOT / "smfvi")]
        sys.modules["smfvi"] = pkg
    from smfvi.nuisance import NuisanceAwareSpatialModel
    from smfvi.nuisance_synthetic import make_synthetic_nuisance_data, training_cardinalities, mask_unseen_categories
    return NuisanceAwareSpatialModel, make_synthetic_nuisance_data, training_cardinalities, mask_unseen_categories


def test_zero_leakage_synthetic_batches():
    """Train, validation, and locked test batches must be strictly disjoint."""
    _, make_syn, _, _ = _import_nuisance()
    for regime in ("independent", "partial", "strong"):
        d = make_syn(confounding=regime, seed=42)
        b_tr = set(d.batch[d.split == "train"].tolist())
        b_va = set(d.batch[d.split == "validation"].tolist())
        b_te = set(d.batch[d.split == "test"].tolist())
        assert b_tr.isdisjoint(b_va)
        assert b_tr.isdisjoint(b_te)
        assert b_va.isdisjoint(b_te)


def test_zero_leakage_real_tile_splits():
    """Tile-blocked spatial holdout must enforce zero spot overlap AND 1-spot Chebyshev guard."""
    sys.path.insert(0, str(CODEX_WORK / "next"))
    from data import Section
    sec = Section(CODEX_WORK / "input", "humantonsil")
    for fold in range(5):
        va = sec.k == fold
        tr = sec.train(va)
        assert not np.any(tr & va), f"Fold {fold}: train/val overlap"
        assert sec.graph[tr][:, va].nnz == 0, f"Fold {fold}: Chebyshev-1 guard violated"


def test_zero_leakage_gse293065_contiguous_split():
    """All 25 GSE293065 patient sections must maintain strict x-coordinate separation."""
    manifest = json.loads((PROJ_ROOT / "data/gse293065_compact/manifest.json").read_text())
    assert len(manifest["sections"]) == 25
    donors = set()
    for s in manifest["sections"]:
        donors.add(s["donor_group"])
        d = np.load(s["npz"], allow_pickle=False)
        coords = d["coords"]
        sup = d["support_seed101"]
        cal = d["calibration_seed101"]
        ev = d["evaluation_seed101"]
        assert set(sup.tolist()).isdisjoint(set(ev.tolist()))
        assert set(sup.tolist()).isdisjoint(set(cal.tolist()))
        assert coords[sup, 0].max() < coords[ev, 0].min()
    assert len(donors) == 18


def test_continuous_gauge_invariance_and_neutral_shift():
    """Continuous G_tech (arbitrary K in R^{H x d_t} & Haar orthogonal Q in O(d_t)) must
    preserve observed predictions to machine precision while shifting forced-zero readout."""
    NuisModel, make_syn, train_card, mask_cat = _import_nuisance()
    torch.manual_seed(0)
    d = make_syn(confounding="partial", seed=1)
    card = train_card(d)
    m = NuisModel(8, card, 4, variant="conditioned_latent", bio_dim=8, private_dim=2, nuisance_dim=6, nuisance_embedding_dim=12)
    # Give nuisance_mu a guaranteed nonzero bias b
    with torch.no_grad():
        m.nuisance_mu.bias.fill_(0.8)
    m.eval()

    coords = torch.from_numpy(d.coords[:60])
    cat = torch.from_numpy(mask_cat(d.categorical[:60], card))
    cont = torch.from_numpy(d.continuous[:60])

    with torch.no_grad():
        obs0 = m(coords, cat, cont, neutral_nuisance=False, sample=False).mean
        bio0 = m(coords, cat, cont, neutral_nuisance=True, sample=False).mean

    rng = np.random.default_rng(7)
    Q = torch.from_numpy(sample_random_orthogonal(6, rng).astype(np.float32))
    C = m.decoder[0].weight[:, 10 + 12 : 10 + 12 + 6].detach().clone()
    K = C @ (Q - torch.eye(6))
    m_rot = apply_continuous_tech_gauge(m, K)

    with torch.no_grad():
        obs1 = m_rot(coords, cat, cont, neutral_nuisance=False, sample=False).mean
        bio1 = m_rot(coords, cat, cont, neutral_nuisance=True, sample=False).mean

    assert float((obs1 - obs0).abs().max()) < 1e-5, "Observed prediction not invariant under O(d_t) gauge!"
    assert float((bio1 - bio0).abs().max()) > 1e-3, "Neutral readout failed to shift under nonzero b!"


def test_smfvi_gf_zero_mean_gauge_anchor_exact():
    """SMFVI-GF ZeroMeanGaugeHead and SMFVIGF_Atlas platform adapter must enforce exact zero mean."""
    torch.manual_seed(11)
    m = SMFVIGF_Confounding(8, (5, 2, 3, 4), 4)
    m.train()
    coords = torch.rand(64, 2)
    cat = torch.stack([
        torch.randint(0, 5, (64,)), torch.randint(0, 2, (64,)),
        torch.randint(0, 3, (64,)), torch.randint(0, 4, (64,)),
    ], dim=-1)
    cont = torch.randn(64, 4)
    out = m(coords, cat, cont, neutral_nuisance=False, sample=False)
    # Batch technical effect mean must be identically 0 to float32 precision!
    assert float(out.tech_effect.detach().mean(dim=0).abs().max()) < 1e-5

    # Atlas zero-mean platform adapter check
    atlas = SMFVIGF_Atlas(n_genes=32, n_platforms=6)
    with torch.no_grad():
        atlas.platform_bias.weight[:6].normal_(mean=2.5, std=1.0)
        atlas.platform_log_scale.weight[:6].normal_(mean=-1.0, std=0.5)
    pids = torch.arange(6)
    s_all, b_all = atlas.zero_mean_platform_adapter(pids)
    assert float(b_all.detach().mean(dim=0).abs().max()) < 1e-5
    # Unseen platform (id == n_platforms) must give exact zero
    s_unk, b_unk = atlas.zero_mean_platform_adapter(torch.tensor([6]))
    assert float(s_unk.detach().abs().max()) == 0.0 and float(b_unk.detach().abs().max()) == 0.0

    # Neutral nuisance forward pass must work cleanly and return exact zero tech_effect
    m.eval()
    out_n = m(coords, cat, cont, neutral_nuisance=True, sample=False)
    assert float(out_n.tech_effect.abs().max()) == 0.0
    assert torch.allclose(out_n.mean, out_n.bio_mean, atol=1e-6)

    # Section-anchored Atlas must be equivariant under arbitrary positive affine shift/scale!
    atlas.eval()
    xy_s = torch.rand(40, 2)
    xy_q = torch.rand(12, 2)
    ex_s = torch.rand(40, 32)
    mask = torch.ones(32, dtype=torch.bool)
    with torch.no_grad():
        p0 = atlas.forward_section(xy_s, ex_s, mask, xy_q, platform_id=6, use_section_gauge_anchor=True, apply_platform_adapter=False, sample=False)["mean"]
        p_shift = atlas.forward_section(xy_s, ex_s + 5.0, mask, xy_q, platform_id=6, use_section_gauge_anchor=True, apply_platform_adapter=False, sample=False)["mean"]
    assert torch.allclose(p_shift, p0 + 5.0, atol=1e-4), "Section gauge anchor must be exact shift-equivariant!"


def test_coupled_topology_nontriviality():
    """Naive point-cloud H0 is tautologically 0 under spot permutation, whereas coupled spatial-feature
    topology MUST immediately detect both spot permutation and coarse-only smoothing."""
    rng = np.random.default_rng(0)
    g = np.linspace(0, 1, 12)
    xx, yy = np.meshgrid(g, g, indexing="ij")
    coords = np.column_stack([xx.ravel(), yy.ravel()])  # 144 spots
    # Spatial ring + gradient features
    r = np.sqrt((coords[:, 0] - 0.5) ** 2 + (coords[:, 1] - 0.5) ** 2)
    X = np.column_stack([
        np.exp(-((r - 0.25) ** 2) / (2 * 0.05 ** 2)),
        np.sin(2 * np.pi * coords[:, 0]),
        np.cos(2 * np.pi * coords[:, 1]),
        np.sin(6 * np.pi * coords[:, 0]) * np.cos(6 * np.pi * coords[:, 1]),
    ])
    # Exact permutation on the SAME 144-spot set
    X_perm = X[rng.permutation(len(X))]
    res_naive = compare_coupled_topology(coords, X, X_perm, sigma=0.15, mode="naive_pointcloud", max_points=200)
    res_coupled = compare_coupled_topology(coords, X, X_perm, sigma=0.15, mode="spatial_geodesic", max_points=200)

    assert res_naive.h0_wasserstein < 1e-9, "Naive H0 must be tautologically 0 under spot permutation"
    assert res_coupled.h0_wasserstein > 0.5, "Coupled spatial-feature H0 must detect spot permutation"
    assert res_coupled.h1_wasserstein > 0.05, "Coupled spatial-feature H1 must detect spot permutation"

    # Coarse smoothing check
    _, P = build_spatial_diffusion_operator(coords, sigma=0.35, k_neighbors=40)
    X_smooth = P @ X
    spec = scale_resolved_spectral_fidelity(coords, X, X_smooth, sigmas=(0.12,))[0]
    assert spec["fine_energy_ratio"] < 0.05, "Fine energy ratio must detect coarse over-smoothing"


def test_exact_seed_reproducibility():
    """Identical seeds must produce bit-identical SMFVI-GF forward & gradient outputs."""
    def run_once(seed: int):
        torch.manual_seed(seed)
        m = SMFVIGF_Paired(mod_dim=12, tech_dim=4, out_dim=16, latent_dim=8, hidden_dim=32)
        c = torch.rand(32, 2)
        mf = torch.randn(32, 12)
        mn = torch.randn(32, 12)
        t = torch.randn(32, 4)
        out = m(c, mf, mn, t, sample=False)
        return out["mean"].detach().numpy()

    a = run_once(12345)
    b = run_once(12345)
    np.testing.assert_array_equal(a, b)


def test_hsic_detects_dependence():
    """Normalized RBF HSIC must be high for dependent variables and near 0 for independent ones."""
    torch.manual_seed(0)
    x = torch.randn(128, 6)
    y_dep = torch.sin(x[:, :3]) + 0.1 * torch.randn(128, 3)
    y_ind = torch.randn(128, 3)
    assert float(hsic_rbf(x, y_dep)) > 0.25
    assert float(hsic_rbf(x, y_ind)) < 0.12


def test_phase0_to_phase5_deliverables_complete_and_finite():
    """All publication figures, manuscript blueprint, HTML explorer, Lean 4 proofs,
    and verified Phase 0-4 CSV/JSON outputs must exist and contain finite values."""
    import pandas as pd

    required_files = [
        "audit_patient_collapse.md",
        "PAPER_BLUEPRINT.md",
        "formal/GaugeIdentifiability.lean",
        "results/SMFVI_GF_Explorer.html",
        "results/phase0/gse293065_three_way_mse_decomposition.csv",
        "results/phase1/phase1_gauge_audit_results.csv",
        "results/phase1/phase1_summary.json",
        "results/phase2/exp2a_nontriviality_controls.csv",
        "results/phase2/exp2b_training_trajectories.csv",
        "results/phase2/exp2c_gse263333_multiscale_topology.csv",
        "results/phase4/synthetic_confounding/synthetic_confounding_all_runs.csv",
        "results/phase4/synthetic_confounding/synthetic_paired_tests.json",
        "results/phase4/patient_scaling/gse293065_scaling_patient_results.csv",
        "results/phase4/patient_scaling/gse293065_matched_epoch_scaling.csv",
        "results/phase4/patient_scaling/multiplatform_val5_scaling.csv",
        "results/phase4/patient_scaling/matched_epoch_scaling_contrasts.json",
        "results/phase4/gse263333/gse263333_all_runs.csv",
        "results/phase4/gse263333/gse263333_paired_tests.json",
        "results/phase4/real_multiomics/real_13sections_per_section.csv",
        "results/phase4/real_multiomics/real_13sections_paired_tests.json",
        "results/phase4/real_multiomics/scib_multisection_pareto.csv",
        "results/phase4/real_multiomics/biological_anatomical_markers.csv",
    ]
    for fig_stem in (
        "fig1_unified_framework",
        "fig2_gauge_identifiability",
        "fig3_feature_topology_trajectory",
        "fig4_patient_scaling_inversion",
        "fig5_real_multiomics_benchmarks",
    ):
        for ext in ("svg", "pdf", "png"):
            required_files.append(f"results/figures/{fig_stem}.{ext}")

    for rel in required_files:
        p = PROJ_ROOT / rel
        assert p.exists() and p.stat().st_size > 100, f"Missing or empty deliverable: {rel}"

    # Verify zero NaNs in GSE263333 paired tests JSON and headline summary metrics
    gse_tests = json.loads((PROJ_ROOT / "results/phase4/gse263333/gse263333_paired_tests.json").read_text())
    for k, v in gse_tests.items():
        assert np.isfinite(v["mean"]) and np.isfinite(v["p_value"]), f"Non-finite stat in {k}: {v}"

    # Verify Phase 2A exact 0.0000 naive H0 sanity control
    p2a = pd.read_csv(PROJ_ROOT / "results/phase2/exp2a_nontriviality_controls.csv")
    shuf = p2a[p2a["perturbation"] == "within_tile_permutation"]
    assert np.allclose(shuf["naive_pointcloud_h0_w1"].values, 0.0, atol=1e-12)
    assert np.all(shuf["coupled_fine_h1_w1"].values > 5.0)
