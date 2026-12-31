#!/usr/bin/env python3
"""Stream-download GSE293065 (25 eligible osteosarcoma sections, 18 patients)
and store a compact 512-gene projected cache (~15 MB total) without keeping
large temporary raw H5 files on disk.

Strictly reproduces the frozen QC, gene vocabulary, and 70/15/15 x-coordinate
spatial split of `prepare_gse293065_confirmatory_split.py`.
"""

from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import csv
import gzip
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path

import h5py
import numpy as np

ATLAS_ROOT = Path("/Users/swethasunilkumar/Documents/Codex/2026-10-02/smfvi-scaling-atlas")
REPORTS = ATLAS_ROOT / "reports" / "large_data_scaling"
MEMBERSHIP_PATH = REPORTS / "GSE293065_CONFIRMATORY_MEMBERSHIP.csv"
QC_PATH = REPORTS / "GSE293065_CONFIRMATORY_QC.csv"
MODEL_FEATURES = Path(
    "/Users/swethasunilkumar/Documents/Codex/2026-09-20/you-are-taking-ownership-of-this/"
    "SMFVI-data-ablation/reports/full_smfvi_52/frozen_30_feature_vocabulary.txt"
)
EXACT_FEATURE_HASH = "88d2576a59985281e527d1ce5c62ea8806600e99558223010c8925d5266394d4"

FILELIST_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE293nnn/GSE293065/suppl/filelist.txt"
BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/samples"

OUT_DIR = Path("/Users/swethasunilkumar/.gemini/antigravity/scratch/smfvi-feature-topology/data/gse293065_compact")
SEEDS = (101, 202, 303)
OBSERVATIONS_PER_DATASET = 10_000


def parse_filelist(payload: bytes) -> dict[str, tuple[int, str]]:
    lines = payload.decode("utf-8").splitlines()
    reader = csv.reader(lines, delimiter="\t")
    header = next(reader)
    if header != ["#Archive/File", "Name", "Time", "Size", "Type"]:
        raise ValueError(f"Unexpected GEO filelist header: {header!r}")
    return {
        row[1]: (int(row[3]), row[4])
        for row in reader
        if len(row) == 5 and row[0] == "File"
    }


def download_to(url: str, target: Path, expected_size: int) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "SMFVI-FT-Phase0/1.0"})
    digest = hashlib.sha256()
    with urllib.request.urlopen(req, timeout=120) as resp, target.open("wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
    actual = target.stat().st_size
    if actual != expected_size:
        raise ValueError(f"Size mismatch for {url}: got {actual}, expected {expected_size}")
    return digest.hexdigest()


def load_position(path: Path) -> dict[str, tuple[int, float, float]]:
    out: dict[str, tuple[int, float, float]] = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        first = stream.readline().rstrip("\r\n")
        standard = ("barcode", "in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres")
        observed = tuple(first.split(","))
        if observed == standard:
            reader = csv.DictReader(stream, fieldnames=standard)
        else:
            reader = csv.DictReader([first, *stream], fieldnames=standard)
        for row in reader:
            out[row["barcode"]] = (
                int(row["in_tissue"]),
                float(row["array_col"]),
                float(row["array_row"]),
            )
    return out


def sample_rows(pool: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(pool) <= limit:
        return np.sort(pool)
    return np.sort(rng.choice(pool, limit, replace=False))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    genes = MODEL_FEATURES.read_text(encoding="utf-8").splitlines()
    assert len(genes) == 512
    assert hashlib.sha256("\n".join(genes).encode()).hexdigest() == EXACT_FEATURE_HASH
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    with MEMBERSHIP_PATH.open(newline="", encoding="utf-8") as f:
        membership = list(csv.DictReader(f))
    with QC_PATH.open(newline="", encoding="utf-8") as f:
        qc_map = {r["sample_accession"]: r for r in csv.DictReader(f)}

    req = urllib.request.Request(FILELIST_URL, headers={"User-Agent": "SMFVI-FT-Phase0/1.0"})
    available = parse_filelist(urllib.request.urlopen(req, timeout=30).read())

    manifest = []
    with tempfile.TemporaryDirectory(prefix="gse293065_tmp_") as tmpdir:
        tmp = Path(tmpdir)
        for offset, sample in enumerate(membership):
            gsm = sample["sample_accession"]
            donor = sample["donor_group"]
            qc_row = qc_map[gsm]
            if qc_row["status"] != "PASS":
                print(f"Skipping {gsm} ({donor}): status={qc_row['status']} ({qc_row['failed_gates']})", flush=True)
                continue

            out_npz = OUT_DIR / f"{gsm}.npz"
            if out_npz.exists():
                print(f"Cached {gsm} ({donor})", flush=True)
                manifest.append({
                    "sample_accession": gsm,
                    "donor_group": donor,
                    "offset": offset,
                    "npz": str(out_npz),
                })
                continue

            matches = [
                name for name in available
                if name.startswith(gsm + "_") and (
                    name.endswith("_filtered_feature_bc_matrix.h5")
                    or re.search(r"_tissue_positions(?:_list)?\.csv\.gz$", name)
                )
            ]
            matrix_name = next(n for n in matches if n.endswith("_filtered_feature_bc_matrix.h5"))
            pos_name = next(n for n in matches if re.search(r"_tissue_positions(?:_list)?\.csv\.gz$", n))

            gsm_num = re.fullmatch(r"GSM(\d+)", gsm).group(1)
            group = f"GSM{gsm_num[:4]}nnn"
            mat_path = tmp / matrix_name
            pos_path = tmp / pos_name

            mat_sha = download_to(f"{BASE_URL}/{group}/{gsm}/suppl/{matrix_name}", mat_path, available[matrix_name][0])
            pos_sha = download_to(f"{BASE_URL}/{group}/{gsm}/suppl/{pos_name}", pos_path, available[pos_name][0])

            positions = load_position(pos_path)
            with h5py.File(mat_path, "r") as handle:
                m = handle["matrix"]
                barcodes = [v.decode() if isinstance(v, bytes) else str(v) for v in m["barcodes"][:]]
                source_names = [v.decode() if isinstance(v, bytes) else str(v) for v in m["features"]["name"][:]]
                indptr = m["indptr"][:]
                indices = m["indices"][:]
                data = m["data"][:]

            in_tissue = np.asarray([positions[b][0] == 1 for b in barcodes], dtype=bool)
            all_coords = np.asarray([[positions[b][1], positions[b][2]] for b in barcodes], dtype=np.float64)
            sel = np.flatnonzero(in_tissue)
            sel_coords = all_coords[sel]
            sel_barcodes = np.asarray([barcodes[i] for i in sel])

            # Project in-tissue spots to frozen 512 genes + full raw library total
            observed_mask = np.asarray([g in set(source_names) for g in genes], dtype=bool)
            # map source_row -> frozen_col (or -1)
            src_to_col = np.full(len(source_names), -1, dtype=np.int32)
            for si, name in enumerate(source_names):
                if name in gene_to_idx:
                    src_to_col[si] = gene_to_idx[name]

            counts_512 = np.zeros((len(sel), 512), dtype=np.float32)
            libraries = np.zeros(len(sel), dtype=np.float64)
            for row_i, orig_col in enumerate(sel):
                s0, s1 = int(indptr[orig_col]), int(indptr[orig_col + 1])
                frows = indices[s0:s1]
                vals = data[s0:s1].astype(np.float64)
                libraries[row_i] = vals.sum()
                tcols = src_to_col[frows]
                keep = tcols >= 0
                if keep.any():
                    np.add.at(counts_512[row_i], tcols[keep], vals[keep].astype(np.float32))

            # Exact frozen spatial split (70/15/15 by array_col = x)
            low, high = np.quantile(sel_coords[:, 0], [0.70, 0.85])
            support_idx = np.flatnonzero(sel_coords[:, 0] < low)
            calib_idx = np.flatnonzero((sel_coords[:, 0] >= low) & (sel_coords[:, 0] < high))
            eval_idx = np.flatnonzero(sel_coords[:, 0] >= high)

            # Verify split sizes match frozen QC table
            assert len(sel) == int(qc_row["in_tissue_spots"]), f"{gsm}: spots mismatch"
            assert len(support_idx) == int(qc_row["support_spots"]), f"{gsm}: support mismatch"
            assert len(calib_idx) == int(qc_row["calibration_spots"]), f"{gsm}: calib mismatch"
            assert len(eval_idx) == int(qc_row["evaluation_spots"]), f"{gsm}: eval mismatch"
            assert int(observed_mask.sum()) == int(qc_row["frozen_feature_overlap"]), f"{gsm}: feature overlap mismatch"

            # Reconstruct exact per-seed indices into sel (0..len(sel)-1)
            seed_splits = {}
            for seed in SEEDS:
                rng = np.random.default_rng(seed + 1009 * offset + sum(gsm.encode()))
                s_sub = sample_rows(support_idx, OBSERVATIONS_PER_DATASET, rng)
                aux_lim = max(256, min(OBSERVATIONS_PER_DATASET // 4, 4_000))
                c_sub = sample_rows(calib_idx, aux_lim, rng)
                e_sub = sample_rows(eval_idx, aux_lim, rng)
                seed_splits[f"support_seed{seed}"] = s_sub.astype(np.int32)
                seed_splits[f"calibration_seed{seed}"] = c_sub.astype(np.int32)
                seed_splits[f"evaluation_seed{seed}"] = e_sub.astype(np.int32)

            np.savez_compressed(
                out_npz,
                counts_512=counts_512,
                libraries=libraries.astype(np.float64),
                coords=sel_coords.astype(np.float32),
                barcodes=sel_barcodes,
                observed_mask=observed_mask,
                support_idx=support_idx.astype(np.int32),
                calib_idx=calib_idx.astype(np.int32),
                eval_idx=eval_idx.astype(np.int32),
                **seed_splits,
            )

            # Immediately delete raw temporary files to keep disk clean
            mat_path.unlink(missing_ok=True)
            pos_path.unlink(missing_ok=True)

            manifest.append({
                "sample_accession": gsm,
                "donor_group": donor,
                "offset": offset,
                "in_tissue_spots": int(len(sel)),
                "observed_features": int(observed_mask.sum()),
                "support_spots": int(len(support_idx)),
                "calibration_spots": int(len(calib_idx)),
                "evaluation_spots": int(len(eval_idx)),
                "matrix_sha256": mat_sha,
                "position_sha256": pos_sha,
                "npz": str(out_npz),
            })
            print(
                f"Projected {gsm} ({donor}): {len(sel)} spots, {int(observed_mask.sum())}/512 genes, "
                f"{out_npz.stat().st_size / 1024:.1f} KB",
                flush=True,
            )

    (OUT_DIR / "manifest.json").write_text(
        json.dumps({"feature_hash": EXACT_FEATURE_HASH, "genes": genes, "sections": manifest}, indent=2),
        encoding="utf-8",
    )
    total_mb = sum(p.stat().st_size for p in OUT_DIR.glob("*.npz")) / 1e6
    print(f"DONE: {len(manifest)} sections cached in {OUT_DIR} ({total_mb:.2f} MB total)", flush=True)


if __name__ == "__main__":
    main()
