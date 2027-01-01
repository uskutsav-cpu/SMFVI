"""Embed release and original M4b receipts verbatim, for offline downloads."""

import json
import os
from base64 import b64encode
from pathlib import Path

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

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "scripts/m4b_web"
RES = ROOT / "results"
FIG = RES / "figures/fig11_m4b_atlas_scaling"
TRIALS = "m4b_atlas_scaling_stats.json"
RUNS = "m4b_atlas_scaling_runs.csv"


def fragment():
    files = [
        RES / "m4b_retime" / TRIALS,
        RES / "m4b_retime" / RUNS,
        RES / TRIALS,
        RES / RUNS,
        RES / "m4b_gf_replay.json",
        RES / "m4b_host_stops.json",
        RES / "xenium_loss_audit.json",
        *sorted((RES / "real_gate").glob("*.json")),
    ]
    record = {
        "files": {p.relative_to(RES).as_posix(): p.read_text() for p in files},
        "figure": {
            ext: b64encode(FIG.with_suffix("." + ext).read_bytes()).decode()
            for ext in ("svg", "pdf")
        },
    }
    data = json.dumps(record, ensure_ascii=False, allow_nan=False).replace(
        "<", r"\u003c"
    )
    return (
        f"<style>{(WEB / 'style.css').read_text()}</style>\n"
        f"{(WEB / 'view.html').read_text()}\n"
        f'<script type="application/json" id="m4b-data">{data}</script>\n'
        f"<script>{(WEB / 'explorer.js').read_text()}</script>"
    )
