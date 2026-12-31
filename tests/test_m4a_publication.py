"""The reproducible offline release must expose the underlying measured rows."""
from __future__ import annotations

from base64 import b64decode
import json
from pathlib import Path
import re
from xml.etree import ElementTree

import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/m4a"
FIG = ROOT / "results/figures/fig10_m4a_sparse_scaling"
HTML = ROOT / "results/SMFVI_GF_Explorer.html"


def offline_data():
    source = HTML.read_text()
    match = re.findall(r'<script type="application/json" id="m4a-data">(.*?)</script>', source, re.S)
    assert len(match) == 1
    return json.loads(match[0])


def test_all_measurement_files_and_controls_in_the_offline_explorer():
    source = HTML.read_text()
    assert '<section id="tabM4a" class="tab active">' in source
    assert '<section id="tab9" class="tab">' in source
    assert '<script type="application/json" id="m2-data">' in source
    assert not re.search(r'<(?:script|img|link)\b[^>]*\b(?:src|href)="https?://', source, re.I)
    for asset in ("style.css", "view.html", "explorer.js"):
        assert (ROOT / "scripts/m4a_web" / asset).read_text() in source
    for view in ("scaling", "accuracy", "c1", "paired", "figure"):
        assert f'data-view="{view}"' in source

    data = offline_data()
    expected = {p.name for p in DATA.glob("*.csv")} | {"environment.json"}
    assert set(data["files"]) == expected and len(expected) == 20
    for name, content in data["files"].items():
        assert content.encode() == (DATA / name).read_bytes()
    assert data["env"] == json.loads((DATA / "environment.json").read_text())
    for name in expected:
        stem = Path(name).stem
        if stem in ("paired_folds", "paired_runs", "reference_runs", "environment"):
            continue
        table = pd.read_csv(DATA / name, float_precision="round_trip")
        assert data[stem] == table.astype(object).where(table.notna(), None).to_dict("records")
    assert len(data["spa"]) == 14 and len(data["patients"]) == 4
    assert {r["model"] for r in data["spa"]} == {"SpaMosaic"}
    assert {r["protocol"] for r in data["patients"]} == {"contiguous", "tile_holdout"}
    assert len(data["scaling_runs"]) == 55 and len(data["integration_controls"]) == 25
    assert len(data["paired_tests"]) == 20


def test_vector_downloads_and_publication_resolution():
    data = offline_data()
    for kind in ("svg", "pdf"):
        content = FIG.with_suffix("." + kind).read_bytes()
        assert len(content) > 12000
        assert b64decode(data["figure"][kind], validate=True) == content
    svg = ElementTree.parse(FIG.with_suffix(".svg"))
    assert not svg.findall(".//{http://www.w3.org/2000/svg}image")
    labels = " ".join(svg.getroot().itertext())
    for name in ("100,000 spots", "Wall time", "Graph storage", "Process memory", "Heat approximation",
                 "Four-organ preservation", "Global HSIC", "Canonical GF", "M1 latent"):
        assert name in labels
    pdf = FIG.with_suffix(".pdf").read_bytes()
    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert b"/Subtype /Type3" not in pdf and b"/Subtype /Image" not in pdf
    with Image.open(FIG.with_suffix(".png")) as png:
        assert png.width >= 4000 and png.height >= 2800
        assert all(abs(d - 300) < .1 for d in png.info["dpi"])
        png.verify()


def test_m4a_publication_links_and_separation_of_historical_claims(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from m4a_report import material
    assert material() == (DATA / "REPORT.md").read_text()
    for doc in (ROOT / "M4A_PROTOCOL.md", ROOT / "README.md", ROOT / "PAPER_BLUEPRINT.md", DATA / "REPORT.md"):
        text = doc.read_text()
        assert "M4a" in text
        for url in re.findall(r"\]\(([^)]+)\)", text):
            if not url.startswith(("https://", "http://", "#")):
                target = (doc.parent / url.split("#", 1)[0]).resolve()
                assert target.is_relative_to(ROOT) and target.is_file(), (doc, url)
    report = (DATA / "REPORT.md").read_text()
    for term in ("c1_guardrail=False", "0/5", "5/5", "4/5", "SpaMosaic", "MEFISTO", "0.009765625",
                 "H₁", "100,000", "iLISI", "protein PCA", "expm_multiply"):
        assert term in report
