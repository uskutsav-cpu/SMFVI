"""Cross-milestone release invariants. No numerical refits or remote I/O."""

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PACK = ROOT / "submission_pack"


def load(path):
    return json.loads((RES / path).read_text())


def test_evidence_and_scaled_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "release"))
    import release_checks
    import release_evidence

    summary = load("release_audit.json")
    assert release_checks.retime() == summary["timing"]
    assert release_checks.real_checks() == summary["real"]
    assert summary["lean"]["count"] == 43 and not summary["lean"]["warnings"]
    assert [summary["manifests"][k]["files"] for k in release_checks.MANIFESTS] == [
        198,
        27,
        10,
        89,
    ]
    assert release_evidence.ledger() == load("release_evidence.json")
    ledger = load("release_evidence.json")
    assert ledger["m3"]["official"]["rows"] == 258
    assert ledger["m3"]["local_nuisance"]["rows"] == 18
    assert ledger["m3"]["official"]["projected_larger"] == 9
    reg = ledger["m5b"]
    assert reg["gene_designs"] == 25200 and reg["source_feasible"] == 0
    assert len(reg["pooled_rows"]) == 6 and all(
        r["gf_minus_original"] < 0 for r in reg["pooled_rows"]
    )
    assert reg["contrasts"] == 18 and reg["adjusted_p"] == [0.1875]


def test_real_instability_is_disclosed():
    rec = load("xenium_loss_audit.json")
    gate = load("real_gate/xenium.json")
    assert gate["passed"] and all(rec["matches"].values())
    assert rec["fit"]["training"] == gate["fit"]["training"]
    assert rec["fit"]["embedding_sha256"] == gate["fit"]["embedding_sha256"]
    logs = rec["epoch_means"]
    assert len(logs) == 20 and all(r["n"] == 250000 for r in logs)
    assert logs[-1]["objective"] == gate["fit"]["training"]["loss_last"]
    assert logs[6]["alignment"] < 1 < logs[7]["alignment"]
    assert logs[-1]["alignment"] > 1_000_000
    assert (
        rec["script_sha256"]
        == hashlib.sha256(
            (ROOT / "release/xenium_loss_audit.py").read_bytes()
        ).hexdigest()
    )
    assert "1,642,688" in (PACK / "MANUSCRIPT_DRAFT.md").read_text()


def test_wheel_receipt_matches_clean_notebooks():
    rec = load("release_install_verification.json")
    assert rec["isolated_venv"] and rec["temporary_venv_and_build_removed"]
    assert rec["passed"] and rec["pip_check"] and rec["spatialdata_official"]["passed"]
    assert len(rec["tutorials_executed"]) == 2
    for name, value in rec["tutorials_executed"].items():
        nb = ROOT / "tutorials" / name
        assert hashlib.sha256(nb.read_bytes()).hexdigest() == value
        for cell in json.loads(nb.read_text())["cells"]:
            if cell["cell_type"] == "code":
                assert not cell["outputs"] and cell["execution_count"] is None


def test_pack_and_explorer_links():
    docs = sorted(PACK.glob("*.md"))
    assert {p.stem for p in docs} >= {
        "MANUSCRIPT_DRAFT",
        "COVER_LETTER",
        "REPORTING_NOTES",
        "JOURNAL_ROUTING_MATRIX",
        "BIOXRV_CHECKLIST",
        "FIGURE_MAP",
    }
    figures = sorted((PACK / "figures").glob("main_*.pdf"))
    assert [p.name[5:7] for p in figures] == [f"{i:02d}" for i in range(1, 7)]
    assert (
        figures[2].read_bytes()
        == (RES / "figures/fig11_m4b_atlas_scaling.pdf").read_bytes()
    )
    assert not list((RES / "figures").glob("fig8_m4a*"))
    assert "FIGURE 10" in (RES / "figures/fig10_m4a_sparse_scaling.svg").read_text()
    article = (PACK / "MANUSCRIPT_DRAFT.md").read_text()
    abstract = article.split("## Abstract")[1].split("---")[0]
    assert 100 <= len(abstract.split()) <= 150 and "[" not in abstract
    assert len(article.split("---", 1)[1].split("## Methods")[0].split()) <= 3500
    html = (RES / "SMFVI_GF_Explorer.html").read_text()
    for anchor in ("tabM4a", "tabM4b", "tabM5", "tabM5b", "tabM6"):
        assert html.count('id="' + anchor + '"') == 1
    for doc in [
        *docs,
        ROOT / "PROVENANCE_AND_LIMITATIONS.md",
        ROOT / "docs/M4B_SCVERSE_ATLAS.md",
    ]:
        s = doc.read_text()
        assert "REPLAY_SENTENCE" not in s and "XENIUM_SENTENCE" not in s
        for url in re.findall(r"\]\(([^)]+)\)", s):
            if url.startswith(("http://", "https://", "#")):
                continue
            path, _, anchor = url.partition("#")
            path = (doc.parent / path).resolve()
            assert path.is_relative_to(ROOT) and path.is_file(), (doc, url)
            if path.name == "SMFVI_GF_Explorer.html" and anchor:
                assert 'id="' + anchor + '"' in html
