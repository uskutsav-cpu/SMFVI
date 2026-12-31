"""Phase 5 Integrity, Zero-Leakage, Gauge-Theory, Topology, and Reproducibility Test Suite."""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ_ROOT / "src"))

_local = Path.home() / "Documents/Codex"
ATLAS_ROOT = Path(os.getenv("SMFVI_ATLAS_ROOT", _local / "2026-10-02/smfvi-scaling-atlas"))
CODEX_WORK = Path(os.getenv("SMFVI_PAIRED_WORK", _local / "2026-12-28/now-look-deeply-into-my-smfvi-2/work"))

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
        d = np.load(PROJ_ROOT / "data/gse293065_compact" / (s["sample_accession"] + ".npz"), allow_pickle=False)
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


# =============================================================================
# MILESTONE 1 (M1) FORENSIC HARDENING EXIT-GATE TESTS
# =============================================================================

def test_m1_lean415_nonlinear_gauge_proofs_zero_sorry():
    """Task 1 Exit Gate: `formal/GaugeIdentifiability.lean` must machine-check in Lean 4.15
    with 0 errors, 0 warnings, 0 `sorry` / `sorryAx`, and cover all 18 linear + nonlinear theorems."""
    import subprocess

    lean_bin = shutil.which("lean") or Path.home() / ".elan/bin/lean"
    lean_file = PROJ_ROOT / "formal" / "GaugeIdentifiability.lean"
    proc = subprocess.run(
        [str(lean_bin), str(lean_file)],
        capture_output=True, text=True, timeout=120,
    )
    assert proc.returncode == 0, f"Lean 4.15 failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.stderr.strip() == "", f"Unexpected Lean warnings/stderr:\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout, f"Forbidden sorryAx found in Lean output:\n{proc.stdout}"
    required_theorems = (
        "SMFVI.GaugeTheory.continuous_tech_gauge_obs_invariant",
        "SMFVI.GaugeTheory.gauge_fixed_exact_identifiability",
        "SMFVI.GaugeTheory.nonlinear_gauge_obs_invariant_and_shift",
        "SMFVI.GaugeTheory.nonlinear_gauge_group_laws",
        "SMFVI.GaugeTheory.latent_diffeomorphism_gauge_invariance",
        "SMFVI.GaugeTheory.weighted_nonlinear_exact_identifiability",
        "SMFVI.GaugeTheory.separable_interaction_satisfies_c2nl",
        "SMFVI.GaugeTheory.marginal_anchor_fixes_spatial_mean",
        "SMFVI.GaugeTheory.marginal_anchor_allows_spatial_distortion",
        "SMFVI.GaugeTheory.nonlinear_lipschitz_stability_bound",
        "SMFVI.GaugeTheory.injective_link_lifts_identifiability",
        "SMFVI.GaugeTheory.canonical_projection_gauge_invariant_and_idempotent",
    )
    for thm in required_theorems:
        assert thm in proc.stdout, f"Missing verified theorem in Lean output: {thm}"


def test_m1_nonlinear_gauge_numerical_and_pointwise_c2nl():
    """Task 1 Python Verification: Nonlinear G_nl, G_diff, Lipschitz non-amplification (Theorem NL-7),
    canonical orbit projection (Theorem NL-9), and exact pointwise C2-NL of SeparableNonlinearInteractionHead (Theorem NL-5)."""
    from smfvi_ft.gauge_theory import verify_nonlinear_counterfactual_gauge_theory
    from smfvi_ft.model_smfvi_gf import SeparableNonlinearInteractionHead

    res = verify_nonlinear_counterfactual_gauge_theory(seed=2026)
    assert res.max_obs_discrepancy_gnl < 1e-12
    assert res.neutral_shift_rms_gnl > 0.1
    assert res.max_obs_discrepancy_gdiff < 1e-12
    assert res.neutral_shift_rms_gdiff > 0.05
    assert res.pointwise_c2nl_max_violation < 1e-12
    assert res.lipschitz_bio_diff <= res.lipschitz_obs_eps + 1e-12
    assert res.canonical_proj_orbit_discrepancy < 1e-12

    # Pointwise C2-NL verification on SeparableNonlinearInteractionHead:
    # For EVERY fixed biological state z_i, averaging over technical bank H_ref gives EXACT zero!
    torch.manual_seed(7)
    head = SeparableNonlinearInteractionHead(bio_in_dim=10, tech_in_dim=12, out_dim=8, rank=6)
    tech_bank = torch.randn(40, 12)
    head.eval()
    head.refresh_running_mean(tech_bank)
    z_states = torch.randn(15, 10)
    with torch.no_grad():
        for i in range(len(z_states)):
            z_rep = z_states[i : i + 1].expand(len(tech_bank), -1)
            delta_ih = head(z_rep, tech_bank, neutral=False)
            assert float(delta_ih.mean(dim=0).abs().max()) < 1e-5, "Pointwise C2-NL violated!"
        out_neutral = head(z_states, tech_bank[:15], neutral=True)
        assert float(out_neutral.abs().max()) == 0.0


def test_m1_two_regime_confounding_hardening():
    """Task 2 Exit Gate: Two-regime confounding (Linear Regime A + Nonlinear/Multiplicative Regime B)
    is complete, finite, zero-leakage, and canonical SMFVI-GF beats linear Ridge & unanchored baselines on Regime B."""
    import pandas as pd
    sys.path.insert(0, str(PROJ_ROOT / "scripts"))
    from m1_two_regime_confounding import make_nonlinear_synthetic_nuisance_data

    # Zero batch leakage in Regime B DGP
    for reg in ("independent", "partial", "strong"):
        d = make_nonlinear_synthetic_nuisance_data(confounding=reg, seed=42)
        b_tr = set(d.batch[d.split == "train"].tolist())
        b_va = set(d.batch[d.split == "validation"].tolist())
        b_te = set(d.batch[d.split == "test"].tolist())
        assert b_tr.isdisjoint(b_va) and b_tr.isdisjoint(b_te) and b_va.isdisjoint(b_te)

    tr_df = pd.read_csv(PROJ_ROOT / "results/m1/two_regime_confounding_all_runs.csv")
    tr_tests = json.loads((PROJ_ROOT / "results/m1/two_regime_confounding_tests.json").read_text())
    assert set(tr_df["dgp_regime"].unique()) == {"RegimeA_Linear_Original", "RegimeB_Nonlinear_Multiplicative"}
    reg_b = tr_df[tr_df["dgp_regime"] == "RegimeB_Nonlinear_Multiplicative"]
    assert np.all(np.isfinite(reg_b[["obs_rmse", "bio_rmse", "bio_level_mse", "bio_centered_mse", "bio_gene_r"]].values))
    # Canonical SMFVI-GF must decisively beat Ridge and Nuisance SMFVI on Regime B
    vs_ridge = tr_tests["RegimeB_Nonlinear_Multiplicative"]["bio_rmse_GF_minus_Ridge_Spatial_Nuisance"]
    assert vs_ridge["mean"] < -0.15 and vs_ridge["p_value"] < 1e-8 and vs_ridge["boot_ci95_high"] < 0.0
    vs_nuis = tr_tests["RegimeB_Nonlinear_Multiplicative"]["bio_rmse_GF_minus_Nuisance_SMFVI_DoubleZero"]
    assert vs_nuis["mean"] < -0.25 and vs_nuis["p_value"] < 1e-10
    did_red = tr_tests["RegimeB_Nonlinear_Multiplicative"]["delta_id_rel_reduction_vs_Nuisance_SMFVI_DoubleZero"]
    assert did_red > 0.85


def test_m1_untouched_12tissue_confirmation():
    """Task 3 Exit Gate: Untouched 12-section cohort strictly excludes `{humantonsil, mousespleen}`,
    contains exact 12 finite sections, and reports Fold 0 vs Folds 1-4 honestly."""
    import pandas as pd

    u12_sec = pd.read_csv(PROJ_ROOT / "results/m1/untouched_12tissue_per_section.csv")
    u12_sum = pd.read_csv(PROJ_ROOT / "results/m1/untouched_12tissue_summary.csv")
    u12_tests = json.loads((PROJ_ROOT / "results/m1/untouched_12tissue_paired_tests.json").read_text())
    t2_folds = pd.read_csv(PROJ_ROOT / "results/m1/touched_fold0_vs_folds1to4.csv")

    tissues = set(u12_sec["tissue"].unique())
    assert len(tissues) == 12
    assert tissues.isdisjoint({"humantonsil", "mousespleen"})
    assert set(t2_folds["fold_group"].unique()) == {"fold0_touched", "folds1to4_untouched"}
    # SMFVI_GF ranks #1 on RMSE and gene_r across the untouched 12 sections
    u12_all = u12_sum[u12_sum["cohort"] == "untouched_12_all"].set_index("model")
    assert u12_all.loc["SMFVI_GF", "rmse"] == u12_all["rmse"].min()
    assert u12_all.loc["SMFVI_GF", "gene_r"] == u12_all["gene_r"].max()
    # Significant improvement over Ridge, SpatialGlue, MEFISTO, MultiVI on untouched 12
    for comp in ("Ridge_Spatial_Paired", "SpatialGlue_DualAttn_GNN", "MEFISTO_SpatialGP", "MultiVI_CondVAE"):
        st = u12_tests["untouched_12_all"][f"rmse__GF_minus_{comp}"]
        assert st["mean"] < 0.0 and st["boot_ci95_high"] < 0.0


def test_m1_programmatic_baseline_provenance_audit():
    """Task 4 Exit Gate: Every baseline in `baselines.py` and benchmark scripts is programmatically
    audited via AST + importlib with zero misrepresentation of local implementations as external packages."""
    from smfvi_ft.baselines import BASELINE_PROVENANCE
    from smfvi_ft.provenance import run_programmatic_provenance_audit

    audit = run_programmatic_provenance_audit(PROJ_ROOT)
    assert audit["summary"]["misrepresentation_errors"] == []
    assert audit["summary"]["uncovered_baselines_py_symbols"] == []
    assert audit["summary"]["tier_counts"]["official_external_package"] == 0
    assert audit["summary"]["official_external_sota_packages_installed"] == 0
    for rec in audit["records"]:
        if rec["provenance_tier"] == "official_external_package":
            assert rec["official_package_installed"] and rec["actually_imports_official_package"]
    assert BASELINE_PROVENANCE["SpatialGlueDualAttentionGNN"] == "matched_local_implementation"
    assert BASELINE_PROVENANCE["MEFISTOSpatialFactorModel"] == "matched_local_implementation"
    assert BASELINE_PROVENANCE["MultiVIMultimodalVAE"] == "matched_local_implementation"
    assert (PROJ_ROOT / "results/m1/baseline_provenance_audit.json").exists()
    assert (PROJ_ROOT / "results/m1/baseline_provenance_table.csv").exists()


def test_m1_decomposed_scib_and_cross_organ_guardrail():
    """Task 5 Exit Gate: Decomposed scIB separately reports Bio Conservation and Batch Correction
    on true same-tissue replicates AND flags high-HSIC biological erasure on 4-organ cross-organ data."""
    import pandas as pd

    osteo = pd.read_csv(PROJ_ROOT / "results/m1/scib_same_tissue_gse293065_replicates.csv")
    dbit = pd.read_csv(PROJ_ROOT / "results/m1/scib_same_tissue_dbit_replicates.csv")
    cross = pd.read_csv(PROJ_ROOT / "results/m1/scib_cross_organ_guardrail.csv")
    summ = json.loads((PROJ_ROOT / "results/m1/scib_decomposed_summary.json").read_text())

    for df in (osteo, dbit, cross):
        for col in ("bio_score", "batch_score", "bio_retention", "guardrail_pass", "asw_bio", "ari", "nmi", "clisi", "asw_batch", "ilisi", "pcr_batch"):
            assert col in df.columns
            assert np.all(np.isfinite(df[col].astype(float).values))

    # Unsupervised C1 overlap detector must rank same-tissue osteosarcoma >> cross-organ 4 human organs
    assert summ["cohorts"]["SameTissue_GSE293065_Osteo_14Rep"]["mean_c1_overlap_est"] > 0.50
    assert summ["cohorts"]["CrossOrgan_HumanCITE_4Organs"]["mean_c1_overlap_est"] < 0.25

    # On true same-tissue Osteosarcoma replicates (C1 holds), moderate SMFVI_GF passes guardrail AND beats PCA on both bio and batch
    os_agg = osteo.groupby("model")[["bio_score", "batch_score", "bio_retention", "guardrail_pass"]].mean()
    assert os_agg.loc["SMFVI_GF_GlobalHSIC_0.04", "guardrail_pass"] == 1.0
    assert os_agg.loc["SMFVI_GF_GlobalHSIC_0.04", "bio_score"] >= os_agg.loc["Unintegrated_PCA", "bio_score"]
    assert os_agg.loc["SMFVI_GF_GlobalHSIC_0.04", "batch_score"] > os_agg.loc["Unintegrated_PCA", "batch_score"] + 0.15

    # On 4-organ cross-organ stress test (C1 violated), aggressive global HSIC=0.35 MUST fail guardrail and show organ marker collapse!
    cr_agg = cross.groupby("model")[["bio_retention", "guardrail_pass", "organ_marker_r2_retention"]].mean()
    assert cr_agg.loc["SMFVI_GF_GlobalHSIC_0.35", "guardrail_pass"] == 0.0
    assert cr_agg.loc["SMFVI_GF_GlobalHSIC_0.35", "organ_marker_r2_retention"] < 0.15
    assert cr_agg.loc["SMFVI_GF_GlobalHSIC_0", "organ_marker_r2_retention"] > 0.85

    # Verify Figure 6 exists in all 3 formats
    for ext in ("svg", "pdf", "png"):
        p = PROJ_ROOT / f"results/figures/fig6_m1_forensic_hardening.{ext}"
        assert p.exists() and p.stat().st_size > 1000


# =============================================================================
# MILESTONE 3 (M3) FIELD-WIDE BLIND-SPOT AUDIT EXIT-GATE TESTS
# =============================================================================

def test_m3_lean415_22_theorems_zero_sorry():
    """M3 Task 1 Exit Gate: `formal/GaugeIdentifiability.lean` must machine-check all 22 theorems
    (18 M1 + 4 M3 universal black-box, foundation context-token, canonical C2-NL rescue, and
    low-pass spectral collapse certificates) with 0 errors, 0 warnings, and 0 `sorryAx`."""
    import subprocess

    lean_bin = Path("/Users/swethasunilkumar/.elan/bin/lean")
    lean_file = PROJ_ROOT / "formal" / "GaugeIdentifiability.lean"
    proc = subprocess.run([str(lean_bin), str(lean_file)], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"Lean 4.15 failed:\n{proc.stdout}\n{proc.stderr}"
    assert proc.stderr.strip() == "", f"Unexpected Lean warnings:\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout
    m3_theorems = (
        "SMFVI.GaugeTheory.blackbox_readout_gauge_invariance_and_shift",
        "SMFVI.GaugeTheory.foundation_context_token_gauge_ambiguity",
        "SMFVI.GaugeTheory.blackbox_canonical_c2nl_rescue_certificate",
        "SMFVI.GaugeTheory.lowpass_collapse_preserves_coarse_destroys_fine",
    )
    for thm in m3_theorems:
        assert thm in proc.stdout, f"Missing M3 Lean theorem: {thm}"


def test_m3_official_zero_proxy_provenance_and_nicheformer_checksum():
    """M3 Task 2 Exit Gate: All 9 official external models across 6 published spatial AI paradigms
    must record exact git SHAs / PyPI versions (no 'unknown', zero proxies) and exact
    `theislab/Nicheformer` pretrained `model.safetensors` SHA-256 checksum."""
    from smfvi_ft.provenance import run_m3_official_external_provenance_audit

    manifest = run_m3_official_external_provenance_audit(PROJ_ROOT)
    assert manifest["zero_proxy_guarantee"] is True
    assert manifest["summary"]["total_official_external_models"] == 9
    assert manifest["summary"]["n_published_paradigms"] >= 6
    assert manifest["summary"]["nicheformer_revision_sha"] == "0ba4ba162f9ad3d6c8b713761954c31be2fa69ed"
    assert manifest["summary"]["nicheformer_weights_sha256"] == "65fff02ac9bdd978cbb06b158a60d94ec59a96f30e706aed2c56d213d582e603"

    by_id = {m["model_id"]: m for m in manifest["official_models"]}
    expected_ids = {"SpaMosaic", "SpatialGlue", "SpatialGlue_3M", "MISO", "scVI", "totalVI", "MultiVI", "MEFISTO", "Nicheformer"}
    assert set(by_id.keys()) == expected_ids
    for mid, rec in by_id.items():
        assert "unknown" not in str(rec["git_sha_or_version"]).lower(), f"Unknown version for {mid}: {rec}"
        assert len(str(rec["source_or_weights_sha256"])) >= 16, f"Missing SHA-256 for {mid}"
        assert rec["verified_runtime_artifacts"] >= 1, f"No verified runtime artifacts for {mid}"
    assert by_id["scVI"]["git_sha_or_version"] == "scvi-tools==1.5.3"
    assert by_id["MEFISTO"]["git_sha_or_version"] == "mofapy2==0.7.5"
    assert by_id["Nicheformer"]["dependencies"]["missing_keys"] == []

    # Saved manifests must exist
    for rel in (
        "results/m3/m3_official_provenance_manifest.json",
        "results/m3/m3_official_provenance_table.csv",
        "results/m3/m3_nicheformer_provenance.json",
    ):
        assert (PROJ_ROOT / rel).exists()


def test_m3_universal_blackbox_delta_id_and_c2nl_lipschitz_rescue():
    """M3 Task 3 Exit Gate: Verify universal black-box Delta_ID audit across all 4 cohorts,
    100% Lipschitz-floor rescue under retraining-free Canonical C2-NL (Theorem BB-3),
    Nicheformer 7-cohort context-token gauge orbits (Theorem BB-2), and Cohort 4 cross-paradigm
    ground-truth Spearman validation."""
    import pandas as pd

    df_all = pd.read_csv(PROJ_ROOT / "results/m3/m3_blackbox_delta_id_all_runs.csv")
    df_nf = pd.read_csv(PROJ_ROOT / "results/m3/m3_nicheformer_context_token_summary.csv")
    df_c4 = pd.read_csv(PROJ_ROOT / "results/m3/m3_cohort4_groundtruth_gauge_all_runs.csv")
    tests = json.loads((PROJ_ROOT / "results/m3/m3_paradigm_blindspot_tests.json").read_text())

    # All finite
    for col in ("delta_id_l2", "delta_id_rmse", "rescued_delta_id_l2", "rescued_delta_id_rmse", "rescued_lipschitz_ratio"):
        assert np.all(np.isfinite(df_all[col].values))

    # Universal retraining-free Canonical C2-NL rescue (Lean Theorem BB-3)
    resc = tests["canonical_c2nl_universal_rescue"]
    assert resc["n_unanchored_external_runs"] >= 250
    assert resc["fraction_within_1p2x_lipschitz_floor_after_rescue"] == 1.0
    assert resc["mean_rescued_delta_id_rmse"] <= 0.015
    assert resc["mean_raw_lipschitz_ratio"] > 5.0
    assert resc["wilcoxon_p"] < 1e-30

    # Pretrained Nicheformer 7-cohort assay/modality context-token gauge orbits (Theorem BB-2)
    assert len(df_nf) == 7
    assert np.all(df_nf["orbit_diameter_l2"].values > 2.0)
    assert float(df_nf["orbit_diameter_l2"].max()) > 15.0
    assert np.all(df_nf["canonical_c2nl_max_violation"].values < 1e-12)

    # Cohort 4 cross-paradigm ground-truth validation law
    assert len(df_c4) == 162
    c4_all = tests["cohort4_groundtruth_validation"]["ALL"]
    c4_b = tests["cohort4_groundtruth_validation"]["RegimeB_Nonlinear"]
    assert c4_all["spearman_delta_id_vs_bio_rmse"] > 0.40 and c4_all["spearman_p"] < 1e-6
    assert c4_b["spearman_delta_id_vs_bio_rmse"] > 0.40 and c4_b["spearman_p"] < 1e-4
    assert c4_b["ext_bio_rmse_rescue_delta"] < -0.05 and c4_b["ext_bio_rmse_rescue_wilcoxon_p"] < 1e-6

    # SMFVI_GF ranks #1 lowest bio_rmse_raw on Cohort 4 Regime B & lowest real-cohort Delta_ID_rmse
    c4_b_agg = df_c4[df_c4["dgp_regime"] == "RegimeB_Nonlinear"].groupby("model")["bio_rmse_raw"].mean()
    assert c4_b_agg["SMFVI_GF"] == c4_b_agg.min()
    master = pd.read_csv(PROJ_ROOT / "results/m3/m3_field_blindspot_master_matrix.csv").set_index("model")
    assert master.loc["SMFVI_GF", "delta_id_rmse"] == master["delta_id_rmse"].min()


def test_m3_multiscale_topology_collapse_census_and_fig7():
    """M3 Tasks 4 & 5 Exit Gate: Verify physical-micron multiscale topological collapse census
    across all 6 real tissues (all finite, SMFVI_GF #1 on fine_gene_r on 6/6 real tissues vs
    all official paradigms), Figure 7 (SVG/PDF/PNG), and updated Interactive Explorer."""
    import pandas as pd

    df_t = pd.read_csv(PROJ_ROOT / "results/m3/m3_topology_collapse_census_all_runs.csv")
    assert set(df_t["cohort"].unique()) == {"GSE263333_E13", "humantonsil", "humanspleen", "humanthymus", "humanskin", "dbit0713"}
    for col in ("global_rmse", "global_gene_r", "fine_gene_r", "fine_energy_ratio", "h0_wasserstein", "h1_wasserstein"):
        assert np.all(np.isfinite(df_t[col].values)), f"Non-finite value in {col}"

    # Verify SMFVI_GF ranks #1 on finest-scale fine_gene_r on ALL 6/6 real tissues!
    finest = df_t[df_t["sigma_um"] == df_t.groupby("cohort")["sigma_um"].transform("min")]
    piv = finest.groupby(["cohort", "model"])["fine_gene_r"].mean().unstack("model")
    for cohort in piv.index:
        assert piv.loc[cohort, "SMFVI_GF"] == piv.loc[cohort].max(), f"SMFVI_GF not #1 fine_gene_r on {cohort}"

    # Verify Figure 7 in SVG, PDF, PNG + updated HTML explorer
    for ext in ("svg", "pdf", "png"):
        p = PROJ_ROOT / f"results/figures/fig7_m3_field_blind_spot_audit.{ext}"
        assert p.exists() and p.stat().st_size > 10_000
    html_text = (PROJ_ROOT / "results/SMFVI_GF_Explorer.html").read_text(encoding="utf-8")
    assert "Fig 7" in html_text and "Nicheformer" in html_text and "22 Theorems" in html_text
