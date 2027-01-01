"""Verification tests for Phase 1B Lean separation proofs, Phase 2 post-audit diagnostics, and Phase 3-4 NMI pack."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
POST_AUDIT = ROOT / "results" / "post_audit"
NMI_DIR = ROOT / "submission_pack" / "nmi"


def _lean_env() -> dict[str, str]:
    env = dict(os.environ)
    env["ELAN_TOOLCHAIN"] = "leanprover/lean4:v4.15.0"
    return env


def test_lean_hierarchy_separation_and_axiom_audit():
    lean_file = ROOT / "formal" / "HierarchySeparation.lean"
    assert lean_file.is_file()
    source = lean_file.read_text()
    code_only = re.sub(r"/-.*?-/", "", source, flags=re.S)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    assert re.search(r"\bsorry\b", code_only) is None
    assert re.search(r"(?m)^\s*axiom\b", code_only) is None

    audit_path = POST_AUDIT / "lean_axiom_audit.json"
    audit = json.loads(audit_path.read_text())
    assert audit["core_locked_theorems"] == 43
    assert audit["separation_extension_theorems"] == 9
    assert audit["total_theorems"] == 52
    assert audit["warnings"] == 0
    assert audit["warnings_as_errors"] is True
    assert set(audit["allowed_axioms"]) == {"propext", "Quot.sound", "Classical.choice"}

    for fname, expected_count in (
        ("GaugeIdentifiability.lean", 22),
        ("IdentifiabilityResolution.lean", 21),
        ("HierarchySeparation.lean", 9),
    ):
        entry = audit["sources"][fname]
        assert entry["count"] == expected_count
        digest = sha256((ROOT / "formal" / fname).read_bytes()).hexdigest()
        assert entry["sha256"] == digest
        for decl, axioms in entry["declarations"].items():
            assert set(axioms) <= set(audit["allowed_axioms"]), (decl, axioms)

    lean_bin = shutil.which("lean")
    if lean_bin is not None:
        proc = subprocess.run(
            [lean_bin, "-DwarningAsError=true", str(lean_file)],
            cwd=str(ROOT),
            env=_lean_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr


def test_post_audit_xenium_diagnosis_outputs():
    xdir = POST_AUDIT / "xenium_diagnosis"
    summary = json.loads((xdir / "xenium_diagnosis_summary.json").read_text())
    locked = json.loads((ROOT / "results" / "real_gate" / "xenium.json").read_text())

    assert summary["status"] == "post_audit_diagnostic"
    assert all(summary["matches_locked_xenium"].values())
    assert summary["input_sha256"] == locked["fit"]["input_sha256"]
    assert abs(summary["locked_original_run"]["loss_last"] - locked["fit"]["training"]["loss_last"]) < 1e-3
    assert summary["locked_original_run"]["converged"] is False

    stab = summary["post_audit_stabilized_run"]
    assert stab["converged"] is True
    assert stab["loss_last"] < stab["loss_first"] < 1.35
    assert stab["loss_last"] < 1.2
    assert stab["mse_last"] < 1.15
    assert stab["c2nl_max_abs_error"] < 1e-5
    assert stab["delta_id_rmse"] <= 0.015
    assert stab["max_abs_technical_effect"] > 0.5
    assert stab["peak_rss_gib"] < 8.0

    for fname in (
        "xenium_original_trace.json",
        "xenium_original_epochs.csv",
        "xenium_stabilized_trace.json",
        "xenium_stabilized_epochs.csv",
        "xenium_comparison_table.csv",
    ):
        assert (xdir / fname).is_file()


def test_post_audit_graph_stability_outputs():
    gdir = POST_AUDIT / "graph_stability"
    summary = json.loads((gdir / "graph_stability_summary.json").read_text())

    assert summary["status"] == "post_audit_diagnostic"
    assert summary["cohort"] == "GSE293065_discovery_only"
    assert summary["external_clinical_cohorts_accessed"] is False
    assert summary["n_sections"] == 25
    assert summary["total_spots"] == 52846
    assert summary["tiny_degree_spots_total"] == 34
    assert summary["changed_sections_canon_vs_prior"] == 11

    base = summary["baseline_verification"]
    assert abs(base["canonical_lopo_auc"] - 0.9375) < 1e-9
    assert abs(base["prior_lopo_auc"] - 0.8125) < 1e-9
    assert abs(base["state_ari_canon_vs_prior"] - 0.3489495355804737) < 1e-6
    assert abs(summary["root_cause_metrics"]["max_operator_norm_shift"] - 1.0) < 1e-6

    for key in ("lambda_0.01", "lambda_0.1"):
        reg = summary["regularized_laplacian"][key]
        assert reg["state_ari_under_cutoff_perturbation"] == 1.0
        assert reg["changed_sections_under_perturbation"] == 0
        assert reg["markers_same_sign_under_perturbation"] == 24
        assert abs(reg["lopo_auc"] - reg["lopo_auc_perturbed"]) < 1e-12

    for fname in ("tiny_degree_spots.csv", "section_spectral_diagnostics.csv"):
        assert (gdir / fname).is_file()


def test_nmi_submission_pack_completeness():
    required_files = [
        "manuscript_nmi.tex",
        "references_nmi.bib",
        "extended_data_nmi.tex",
        "SMFVI-GF-NMI-Article.pdf",
        "SMFVI-GF-NMI-ExtendedData.pdf",
        "MAIN_AND_EXTENDED_FIGURE_MAP.csv",
        "COVER_LETTER_NMI.md",
        "REPORTING_SUMMARY_NMI_DRAFT.md",
        "AUTHOR_DECLARATIONS_AND_AI_DISCLOSURE.md",
        "BIORXIV_AND_ZENODO_CHECKLIST.md",
    ]
    for name in required_files:
        path = NMI_DIR / name
        assert path.is_file() and path.stat().st_size > 1000, path

    for idx in range(1, 7):
        fig = NMI_DIR / "figures" / f"Fig{idx}_NMI.pdf"
        assert fig.is_file() and fig.stat().st_size > 10_000, fig

    with (NMI_DIR / "MAIN_AND_EXTENDED_FIGURE_MAP.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14
    for row in rows:
        nmi_target = (ROOT / row["nmi_file"].split("#", 1)[0]).resolve()
        hist_target = (ROOT / row["historical_disk_path"]).resolve()
        assert nmi_target.is_file(), row
        assert hist_target.is_file(), row

    tex = (NMI_DIR / "manuscript_nmi.tex").read_text()
    assert "**" not in tex
    assert r"\ker A \subseteq \ker T" in tex
    assert "0 of 18,000" in tex
    assert "0 of 25,200" in tex
    assert r"250\,\mu\mathrm{m}" in tex
    assert "SCVI" not in tex
    assert "GİB" not in tex
