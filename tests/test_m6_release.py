"""M6 release checks run entirely from tracked files, without external cohort requests."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from base64 import b64decode
from datetime import datetime
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from PIL import Image
import pytest

from smfvi_ft.m6 import replay
from smfvi_ft.m6.common import (COMPACT, LOCK, METHODS, PROVENANCE, RESULT, ROOT, fingerprint, records, sha)
from smfvi_ft.m6.lock import NAMES, read_lock, require_commit

FIG = ROOT/"results/figures/fig9_m6_osteosarcoma"
HTML = ROOT/"results/SMFVI_GF_Explorer.html"


@pytest.fixture(scope="module")
def locked():
    return read_lock()


def test_m6_published_lock_and_post_lock_chronology(locked):
    assert set(locked["signatures"]) == set(NAMES)
    assert sum(len(x["weights"]) for x in locked["signatures"].values()) == 7*24+8
    assert not any("clinical/" in s for s in locked["files"])
    assert all("GSE21257" not in f and "TARGET-OS" not in f for f in locked["files"])
    assert "M6_PROTOCOL.md" in locked["files"] and "scripts/m6_cox.R" in locked["files"]
    old = datetime.fromisoformat(locked["frozen_utc"])
    assert old.utcoffset().total_seconds() == 0
    published = json.loads(PROVENANCE.read_text())
    assert published["lock_sha256"] == locked["sha256"] and published["lock_file_sha256"] == sha(LOCK)
    assert re.fullmatch("[a-f0-9]{40}", published["lock_commit"])
    assert published["locked_utc"] == locked["frozen_utc"]
    assert all(sha(RESULT/name) == value for name, value in published["analysis_sha256"].items())
    assert all(sha(ROOT/name) == value for name, value in published["source_decoder_sha256"].items())
    started = datetime.fromisoformat(published["analysis_started_utc"])
    assert max(datetime.fromisoformat(d["finished_utc"]) for d in published["downloads"].values()) < started
    assert started < datetime.fromisoformat(published["analysis_finished_utc"])
    assert all(datetime.fromisoformat(d["started_utc"]) > old for d in published["unsuccessful_requests"])
    assert len(published["downloads"]) >= 4
    for name, item in published["downloads"].items():
        assert name == Path(name).name
        assert datetime.fromisoformat(item["finished_utc"]) >= datetime.fromisoformat(item["started_utc"]) > old
        assert item["url"].startswith("https://") and item["http_code"] == 200
        assert re.fullmatch("[a-f0-9]{64}", item["sha256"]) and item["bytes"] > 0
    with pytest.raises(ValueError, match="full commit ID"):
        require_commit("HEAD")


def test_m6_complete_official_and_field_fits():
    assert replay.receipts() == 375
    assert replay.readout() == 400
    engine = json.loads((RESULT/"engine.json").read_text())
    assert engine["field_parameters"]["c1_guardrail"] and engine["field_parameters"]["rank"] == 4
    assert engine["field_sources"]["field"] == sha(ROOT/"src/smfvi_ft/m6/field.py")
    assert all(p in (1, None) for p in engine["threads"].values())
    pilot = records(RESULT/"pilot_diagnostics.csv")
    assert len(pilot) == 18 and all(r["used_for_signature"] == "0" for r in pilot)


def test_m6_all_spatial_units_and_exact_label_tests(locked):
    assert replay.atlas(locked) == 52846
    assert replay.signatures(locked) == 36


def test_m6_graph_sensitivity_is_separate_from_external_validation(locked):
    seen = json.loads((RESULT/"retired_graph_weights.json").read_text())
    assert set(seen["methods"]) == set(METHODS)
    assert "retired_graph_weights.json" in {Path(fn).name for fn in locked["files"]}
    summaries = replay.csv("graph_sensitivity")
    sections = replay.csv("graph_sections")
    assert len(summaries) == 6 and len(sections) == 150
    for r in summaries:
        name = r["method"]
        previous = seen["methods"][name]
        assert previous["sha256"] == fingerprint(previous["weights"])
        frozen = locked["signatures"][name]["weights"]
        together = set(previous["weights"]) & set(frozen)
        assert len(together) == int(r["shared_genes"])
        assert sum(previous["weights"][g]*frozen[g] > 0 for g in together) == int(r["shared_same_sign"])
        parts = [s for s in sections if s["method"] == name]
        assert len(parts) == 25 and sum(int(s["tiny_degree"]) for s in parts) == int(r["tiny_degree"])
        assert sum(int(s["identical"]) == 0 for s in parts) == int(r["different_sections"])
        assert all(s["identical"] == "1" or int(s["tiny_degree"]) > 0 for s in parts)
        current = replay.row(replay.csv("site_tests"), method=name)
        for key in ("max_shift", "maxT_p", "lopo_auc", "lopo_p"):
            assert float(r["canonical_"+key]) == pytest.approx(float(current[key]))
    assert set(x["signature"] for x in replay.csv("cox")) <= set(NAMES)


def test_m6_all_clinical_scores_and_controls(locked):
    checks = json.loads((RESULT/"validation_checks.json").read_text())
    assert checks["lock_sha256"] == locked["sha256"]
    assert checks["comparisons"] == checks["univariate_crosschecks"]*8
    assert checks["max_absolute_error"] < 2e-6
    assert replay.km_consistency() == checks["univariate_crosschecks"]
    assert replay.matched_controls(locked) == checks["univariate_crosschecks"]*1000
    assert len(checks["skipped"])+checks["univariate_crosschecks"] == 16
    assert replay.effects() == len(records(RESULT/"cox.csv"))
    secondary = records(RESULT/"model_agreement.csv")
    reference = records(RESULT/"cox.csv")
    assert len(secondary) == len(reference)
    for r, v in zip(secondary, reference, strict=True):
        assert all(r[k] == v[k] for k in ("cohort", "signature", "model", "n", "deaths", "status"))
        differences = [x for k, x in r.items() if k.startswith("abs_")]
        if v["status"] == "ok":
            assert len(differences) == 5 and all(0 <= float(x) < 2e-6 for x in differences)
        else:
            assert not any(differences)
    cohort = records(RESULT/"logrank.csv")
    target = [r for r in cohort if r["cohort"] == "TARGET-OS"]
    assert min(int(r["n"]) for r in target) >= 80 and any(r["signature"] == "SMFVI_GF" for r in target)
    geo = records(RESULT/"metastasis.csv")
    assert any(r["signature"] == "SMFVI_GF" for r in geo)
    assert all(int(r["cases"])+int(r["controls"]) == 53 for r in geo)


def test_m6_raw_reconstruction_and_all_random_control_tails():
    coverage = {(r["cohort"], r["signature"]): r for r in replay.csv("coverage")}
    null = {(r["cohort"], r["signature"], r["endpoint"]): r for r in replay.csv("matched_null")}
    rows = replay.csv("raw_agreement")
    assert len(coverage) == len(rows) == 16
    assert {(r["cohort"], r["signature"]) for r in rows} == set(coverage)
    for row in rows:
        key = row["cohort"], row["signature"]
        geo = key[0] == "GSE21257"
        assert (int(row["n"]), int(row["deaths"])) == ((53, 23) if geo else (86, 29))
        assert all(row[k] == coverage[key][k] for k in ("matched", "universe"))
        assert row["draws"] == coverage[key]["n_draws"] == "1000"
        assert row["os_hits"] == null[(*key, "OS_Wald_z")]["extreme"]
        assert row["auc_hits"] == (null[(*key, "metastasis_AUC")]["extreme"] if geo else "")
        for field, value in row.items():
            if field in ("abs_auc", "abs_u", "abs_p", "abs_null_auc") and not geo:
                assert value == ""
            elif field.startswith("abs_"):
                assert 0 <= float(value) < 2e-6


def test_m6_exact_offline_measurements_in_both_explorers():
    local = (RESULT/"Explorer.html").read_text()
    combined = HTML.read_text()
    pattern = r'<script type="application/json" id="m6-data">(.*?)</script>'
    payload = re.findall(pattern, local, re.S)
    assert len(payload) == 1 and re.findall(pattern, combined, re.S) == payload
    for page in (local, combined):
        for a in ("view.html", "style.css", "explorer.js"):
            assert (ROOT/"scripts/m6_web"/a).read_text() in page
        assert not re.search(r'<(?:script|img|link)\b[^>]*\b(?:src|href)="https?://', page, re.I)
        assert "SIMULATED OUTCOMES" not in page and "/Users/" not in payload[0]
        for tab in ("atlas", "outcomes", "weights", "files"):
            assert f'data-m6-view="{tab}"' in page
    data = json.loads(payload[0])
    assert tuple(data["methods"]) == METHODS and tuple(data["names"]) == NAMES
    assert len(data["maps"]) == 25 and {x["gsm"] for x in data["sections"] if x["included"]} == set(data["maps"])
    assert {"cox.csv", "logrank.csv", "matched_null.csv", "state_support.csv", "site_tests.csv",
            "metastasis.csv", "paired_discrimination.csv", "m6_locked_signatures.json",
            "m6_cohort_provenance.json", "M6_PROTOCOL.md", "raw_agreement.csv",
            "CLINICAL_SOURCES.md", "ESTIMATES.md", "REPORT.md", "M6_REPRODUCE.md",
            "discovery_folds.json", "fit_receipts.json"} <= set(data["files"])
    assert set(data["arrays"]) == {"matched_controls.npz", "site_randomizations.npz", "spatial_atlas.npz"}
    for name, buf in data["arrays"].items():
        assert b64decode(buf, validate=True) == (RESULT/name).read_bytes()
    for name, text in data["files"].items():
        path = {LOCK.name: LOCK, PROVENANCE.name: PROVENANCE,
                "M6_PROTOCOL.md": ROOT/"M6_PROTOCOL.md",
                "M6_REPRODUCE.md": ROOT/"M6_REPRODUCE.md"}.get(name, RESULT/name)
        assert text.encode() == path.read_bytes()
    with np.load(RESULT/"spatial_atlas.npz", allow_pickle=False) as atlas:
        for g, info in data["maps"].items():
            with np.load(COMPACT/(g+".npz"), allow_pickle=False) as tissue:
                xy = tissue["coords"][atlas[g+"_row"]]
                assert xy.astype("u1").tobytes() == b64decode(info["xy"], validate=True)
            for method in METHODS:
                states = atlas[g+"_"+method]
                assert np.where(states < 0, 6, states).astype("u1").tobytes() == b64decode(info[method], validate=True)
    for kind in ("svg", "pdf"):
        assert b64decode(data["figure"][kind], validate=True) == FIG.with_suffix("."+kind).read_bytes()
    with np.load(RESULT/"matched_controls.npz", allow_pickle=False) as controls:
        assert set(data["nulls"]) == {s for s in controls.files if s.endswith(("__wald_z", "__auc"))}
        for k, v in data["nulls"].items():
            np.testing.assert_allclose(np.array(v, float), controls[k], atol=5.1e-8, rtol=0, equal_nan=True)


def test_m6_figure_is_vector_and_numbers_come_from_tables():
    svg = ElementTree.parse(FIG.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    text = " ".join(svg.getroot().itertext())
    assert "FIGURE 9" in text and "SIMULATED" not in text
    for word in ("SMFVI-GF", "SpaMosaic", "MISO", "scVI", "MEFISTO", "PCA", "Pseudobulk",
                 "Proliferation", "TARGET-OS", "GSE21257", "Mann-Whitney", "At risk", "Empirical P"):
        assert word in text
    for r in replay.csv("cox"):
        if r["model"] == "univariate":
            assert "%.2f (%.2f-%.2f)" % tuple(float(r[k]) for k in ("hr","lower","upper")) in text
    pdf = FIG.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/Subtype /Type3" not in pdf and b"/Subtype /Image" not in pdf
    with Image.open(FIG.with_suffix(".png")) as png:
        assert png.width >= 2800 and png.height >= 3700
        assert all(abs(d-400) < .1 for d in png.info["dpi"])
        png.verify()


def test_m6_estimate_appendix_matches_every_aggregate(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from m6_tables import material
    estimates = material()
    assert estimates == (RESULT/"ESTIMATES.md").read_text()
    assert all(name.replace("_GF", "-GF") in estimates for name in NAMES)
    assert "Max Holm P" in estimates and "Trend P" in estimates and "Fixed C" in estimates


def test_m6_release_inventory():
    inventory = {}
    for line in (RESULT/"SHA256SUMS").read_text().splitlines():
        checksum, name = line.split("  ", 1)
        path = (ROOT/name).resolve()
        assert path.is_relative_to(ROOT) and path not in inventory
        assert re.fullmatch("[a-f0-9]{64}", checksum) and sha(path) == checksum
        inventory[path] = checksum
    expected = {ROOT/"M6_REPRODUCE.md", ROOT/"M6_PROTOCOL.md", PROVENANCE, LOCK}
    expected.update(p for p in RESULT.iterdir() if p.suffix in {".md", ".html", ".csv", ".json", ".npz"})
    expected.update((ROOT/"src/smfvi_ft/m6").glob("*.py"))
    expected.update((ROOT/"tests").glob("test_m6*.py"))
    expected.update(p for p in (ROOT/"scripts").glob("m6_*") if p.is_file())
    expected.update(p for p in (ROOT/"scripts/m6_web").iterdir() if p.suffix in {".js", ".html", ".css"})
    expected.update(FIG.with_suffix(ext) for ext in (".svg", ".pdf", ".png"))
    assert set(inventory) == expected


def test_m6_release_links_and_scope():
    for doc in (ROOT/"README.md", ROOT/"PAPER_BLUEPRINT.md", ROOT/"M6_PROTOCOL.md",
                ROOT/"M6_REPRODUCE.md", RESULT/"REPORT.md", RESULT/"ESTIMATES.md"):
        text = doc.read_text()
        assert "M6" in text and "GSE293065" in text
        if doc.name != "M6_PROTOCOL.md":
            assert "GSE21257" in text and "TARGET-OS" in text
        for url in re.findall(r"\]\(([^)]+)\)", text):
            if not url.startswith(("https://", "http://", "#")):
                path = (doc.parent/url.split("#", 1)[0]).resolve()
                assert path.is_relative_to(ROOT) and path.is_file(), (doc, url)
