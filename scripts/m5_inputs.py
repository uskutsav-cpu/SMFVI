#!/usr/bin/env python3
"""Audit all native M5 measurement files against their independent cache receipts."""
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
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m2.cache import file_sha
from smfvi_ft.m2.data import input_dir
from smfvi_ft.m2.protocol import require
from smfvi_ft.m5.cohorts import PAIRS


def audit(atlas, upstream):
    catalog = upstream / "manifests/top30_spatial.tsv"
    with catalog.open() as f:
        names = {row["dataset"]: row for row in csv.DictReader(f, delimiter="\t")}
    archive_file = "reports/full_smfvi_30_final/archive_sha256.tsv"
    with (upstream / archive_file).open() as f:
        archives = {r["dataset"]: r["sha256"] for r in csv.DictReader(f, delimiter="\t")}
    records = {}
    for slide in sorted(set(PAIRS) | set(PAIRS.values())):
        path = atlas / slide
        release = names[slide]
        receipt = json.loads((path / "cache_provenance.json").read_text())
        meta = json.loads((path / "metadata.json").read_text())
        files = {f: file_sha(path / f) for f in ("counts.npz", "arrays.npz", "metadata.json")}
        require(receipt["artifacts"] == files, f"Native measurement digest mismatch on {slide}")
        md5 = meta["metadata"].get("snapshot_md5", meta["metadata"].get("expected_md5"))
        require(receipt["source_dataset_md5"] == md5, f"Source MD5 mismatch on {slide}")
        require(receipt["source_dataset_sha256"] == archives[slide], f"Archive receipt for {slide}")
        require(receipt["processing"]["native_feature_space"], "Expected native feature names")
        require(meta["dataset_id"] == slide and meta["tissue"] == release["tissue"], "Slide identity")
        records[slide] = dict(platform=meta["platform"], tissue=meta["tissue"],
                              source_doi="10.5281/zenodo." + release["record_id"],
                              archive=release["filename"], matrix=meta["metadata"]["matrix_member"],
                              coordinates=meta["metadata"]["coordinate_member"],
                              archive_sha256_from_receipt=receipt["source_dataset_sha256"],
                              sha256=files)
    known = json.loads((ROOT / "results/m2/measurement_hashes.json").read_text())
    paths = sorted((ROOT / "data/gse293065_compact").glob("GSM*.npz"))
    paths.append(ROOT / "data/gse263333_compact.npz")
    checked = {f.relative_to(ROOT).as_posix(): file_sha(f) for f in paths}
    for slide in ("humantonsil", "humanspleen"):
        for f in ("metadata.npz", "rna.npz"):
            checked[f"data/m2_input/{slide}/{f}"] = file_sha(input_dir() / slide / f)
    require(len(checked) == 30 and all(known[n] == h for n, h in checked.items()),
            "M2 compact measurement mismatch")
    adapter = upstream / "smfvi/real_data.py"
    commit = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"],
                                     text=True).strip()
    subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD",
                    "--", "smfvi/real_data.py", "manifests/top30_spatial.tsv", archive_file], check=True)
    return dict(adapter=dict(repository="https://github.com/jefferyUstc/SMFVI", sha=commit,
                             source_sha256=file_sha(adapter), manifest_sha256=file_sha(catalog)),
                cross_platform=records, pairing=PAIRS, compact_sha256=checked,
                split_sha256={p: file_sha(ROOT / p) for p in (
                    "results/m2/mux_splits.npz", "data/gse293065_compact/manifest.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "results/m5/input_manifest.json")
    args = parser.parse_args()
    results = audit(args.atlas, args.upstream)
    text = json.dumps(results, sort_keys=True, indent=2) + "\n"
    if args.out.exists() and args.out.read_text() != text:
        raise ValueError("Input manifest changed. Write an independent audit with --out.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print("Verified", len(results["cross_platform"]), "atlas inputs and",
          len(results["compact_sha256"]), "compact measurements")


if __name__ == "__main__":
    main()
