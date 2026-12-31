#!/usr/bin/env python3
"""Pack or verify a local M2 cache ZIP against the checked-in release index.

Only verified production and smoke results are included. Do not publish this
archive with the source tree. It includes fitted states and per-spot predictions.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smfvi_ft.m2.cache import file_sha, read
from smfvi_ft.m2.protocol import CACHE, RESULTS, ROOT, require


def file_list():
    index = RESULTS / "artifact_index.csv"
    registry = json.loads((ROOT / "baselines_registry.json").read_text())
    require(file_sha(index) == registry["artifact_index_sha256"], "registry and index disagree")
    with index.open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == registry["summary"]["verified_fits"] == 2085, "incomplete cache ledger")
    files = {}
    for row in rows:
        name = row["path"]
        rel = PurePosixPath(name).relative_to("archives/m2")
        require(".." not in rel.parts and "\\" not in name and rel.suffix == ".npz"
                and name not in files and name == f"archives/m2/{rel}", "unsafe or duplicate path")
        files[name] = (CACHE / rel, int(row["bytes"]), row["sha256"])
    return files


def smoke_records():
    records = json.loads((RESULTS / "smoke_receipts.json").read_text())
    require(len(records) == 9 and all(r["smoke"] for r in records.values()), "invalid smoke receipts")
    return {f"archives/m2/smoke/{key}.npz": record for key, record in records.items()}


def verify_smoke(path, record):
    meta, arrays = read(path)
    expected = dict(meta, latent_shape=list(arrays["latent"].shape),
                    prediction_shape=list(arrays["prediction"].shape),
                    state_arrays=sum(k.startswith("state/") for k in arrays))
    require(expected == record, "smoke cache differs from recorded execution")


def verify(archive, files, smoke):
    with zipfile.ZipFile(archive) as z:
        expected = set(files) | set(smoke)
        require(set(z.namelist()) == expected and len(z.namelist()) == len(expected), "ZIP membership")
        for name, (_, size, digest) in files.items():
            require(z.getinfo(name).file_size == size, f"wrong length {name}")
            h = sha256()
            with z.open(name) as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
            require(h.hexdigest() == digest, f"wrong checksum {name}")
        for name, record in smoke.items():
            with z.open(name) as f:
                verify_smoke(f, record)


def pack(archive, files, smoke):
    require(not archive.exists() and not archive.is_symlink(), "choose an unused ZIP path")
    archive.parent.mkdir(exist_ok=True, parents=True)
    total = sum(entry[1] for entry in files.values())
    require(shutil.disk_usage(archive.parent).free > total + 128 * 2**20, "insufficient free space")
    with tempfile.TemporaryDirectory(dir=archive.parent) as folder:
        dest = Path(folder) / "cache.zip"
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for name in sorted(set(files) | set(smoke)):
                path = CACHE / PurePosixPath(name).relative_to("archives/m2")
                require(path.resolve().is_relative_to(CACHE), "cache entry outside cache root")
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o100600 << 16
                with path.open("rb") as src, z.open(info, "w") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
        verify(dest, files, smoke)
        dest.chmod(0o600)
        os.link(dest, archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--check", action="store_true", help="read and check an existing ZIP without extracting")
    args = parser.parse_args()
    archive = args.archive.expanduser()
    members, receipts = file_list(), smoke_records()
    if args.check:
        verify(archive, members, receipts)
    else:
        pack(archive, members, receipts)
    print(f"Verified {len(members)} fits and {len(receipts)} smoke outputs")
    print(file_sha(archive), archive.name)
