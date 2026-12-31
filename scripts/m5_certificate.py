#!/usr/bin/env python3
"""Check a visible M5 panel before training any reconstruction model."""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5.certificate import from_archive, panel_certificate
from smfvi_ft.m5.design import SCENARIO


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--input", type=Path, help="Visible count-panel NPZ as specified in M5_PROTOCOL.md")
    choice.add_argument("--demo", action="store_true", help="Use the 16 µm simulation at seed 101")
    parser.add_argument("--out", type=Path, help="Optional output JSON")
    for name, default in SCENARIO.items():
        parser.add_argument("--" + name, default=default, type=float, help="Conditional " + name + " assumption")
    args = parser.parse_args()
    limits = {key: getattr(args, key) for key in SCENARIO}
    if args.demo:
        from smfvi_ft.m5.panels import publish
        from smfvi_ft.m5.physical import simulate

        sample = simulate(16, 20, "shared", 101)
        x = publish(sample.a, sample.b, sample.plan(64), 100., 16.)
        result = panel_certificate(a_x=x.a_x, b_x=x.b_x, a_xy=x.a_xy, b_xy=x.b_xy, a_y=x.a_y,
                                   a_pitch=x.a_pitch, b_pitch=x.b_pitch,
                                   overlap=x.panel.overlap, hidden=x.panel.hidden, **limits)
    else:
        result = from_archive(args.input, **limits)
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
