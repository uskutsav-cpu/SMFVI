#!/usr/bin/env python3
"""Cross-check the stored archives and Phase 4, then poison every paired holdout."""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from pathlib import Path
import io
import json
import sys
import zipfile
from contextlib import contextmanager
from unittest.mock import patch
from hashlib import sha256
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smfvi_ft.m2.cache import file_sha
from smfvi_ft.m2.data import (PATIENT_DIR, PITCH, input_dir, mux_archive, mux_fold, mux_input,
                               patient_partition, patients, protein_fold, section)
from smfvi_ft.m2.protocol import (CITE, MUX, PAIRED, PROTOCOLS, RESULTS, ROOT,
                                   digest, require, schedule)


def verify_paired():
    archive = Path(os.getenv("M2_PAIR", ROOT / "archives/SMFVI-Paired-Full.zip"))
    kit = Path(os.getenv("M2_KIT", ROOT / "archives/SMFVI-Research-Kit.zip"))
    rows, assignments, mux_splits = [], {}, {}
    with zipfile.ZipFile(archive) as za, zipfile.ZipFile(kit) as zk:
        for name in PAIRED:
            seen = []
            for fold in range(5):
                if name == MUX:
                    a = mux_input()
                    x, e = mux_fold(fold, supplied=a, score=True)
                    prefix = f"SMFVI-Research-Kit/results/rotations/fold{fold}/"
                    data = np.load(io.BytesIO(zk.read(prefix + "heldout_targets.npz")))
                    split, genes = mux_archive(fold)
                    by_xy = {tuple(pt): i for i, pt in enumerate(split["validation"])}
                    align = [by_xy[tuple(pt)] for pt in e["xy"]]
                    ref = data["log1p_cp10k"][align]
                    require(np.array_equal(x.genes, genes), "Mux gene order differs")
                    # The compact file contains a wider, partially global panel.
                    # Check the legacy order independently using the training slice only.
                    c = a["rna_counts"][x.train].astype(float)
                    t = np.log1p(c * (1e4 / x.library[:, None]))
                    variance = np.mean(t**2, axis=0) - t.mean(0)**2
                    idx = np.argsort(-variance, kind="stable")[:256]
                    require(np.array_equal(a["gene_names"][idx], x.genes), "Mux training HVG drift")
                    for key in ("train", "validation", "guard"):
                        mux_splits[f"f{fold}_{key}"] = split[key]
                    mux_splits[f"f{fold}_genes"] = x.genes
                    # Change all non-training RNA rows, including guard and non-tissue.
                    poison = np.setdiff1d(np.arange(len(a["xy"])), x.train)
                    a["rna_counts"][poison] = 1e6
                    a["rna_lib"][poison] = 1.
                    alt = mux_fold(fold, supplied=a)
                    xy = a["xy"]
                else:
                    a, y = section(name)
                    x, e = protein_fold(name, fold, supplied=(a, y), score=True)
                    study, scores = ("results", "scores") if name in CITE else ("external", "external_scores")
                    prefix = "SMFVI-Paired-Full"
                    old = np.load(io.BytesIO(za.read(f"{prefix}/{study}/{name}/fold{fold}.npz")))
                    for field, val in (("training", x.train), ("query", x.query), ("gene_ids", x.genes),
                                       ("tiles", e["tiles"]), ("xy", e["xy"]),
                                       ("train_counts", x.counts.sum(0))):
                        require(np.array_equal(old[field], val), f"{name} {fold} {field}")
                    require(np.isclose(x.library.sum(), old["N"]), "support depth mismatch")
                    data = np.load(io.BytesIO(za.read(f"{prefix}/{scores}/{name}_{fold}.npz")))
                    ref = np.log1p(data["rna"] * (1e4 / np.maximum(data["n"][:, None], 1.)))
                    poison = np.setdiff1d(np.arange(y.shape[0]), x.train)
                    for row in poison:
                        y.data[y.indptr[row]:y.indptr[row+1]] = 1000000
                    alt = protein_fold(name, fold, supplied=(a, y))
                    xy = a["xy"]
                err = np.max(np.abs(e["truth"].astype(float) - ref))
                require(err < 2e-6, f"{name} fold {fold}: archived target drift {err}")
                h = digest(x.pack())
                require(h == digest(alt.pack()), "query/guard RNA changed a worker tensor")
                seen.extend(e["ids"])
                for key, value in (("train", x.train), ("query", x.query), ("genes", x.genes),
                                   ("mm", x.mm), ("tiles", e["tiles"]), ("tissue_id", e["ids"])):
                    assignments[f"{name}__{fold}__{key}"] = value
                dist = cKDTree(xy[x.query]).query(xy[x.train], p=np.inf)[0].min()
                rows.append(dict(tissue=name, fold=fold, training=x.n, validation=x.q,
                                 guard=e["total"]-x.n-x.q, n_genes=len(x.genes),
                                 nominal_um=PITCH[name], min_chebyshev=dist,
                                 n_reference_seeds=len(schedule(name, fold)), n_official_seeds=5, input_sha256=h,
                                 assignment_sha256=digest({"tr": x.train, "va": x.query, "gene": x.genes}),
                                 max_target_error=err, poison_invariant=True))
            require(sorted(seen) == list(range(e["total"])), "OOF must visit each row once")
            print(name, len(seen), "OOF rows verified", flush=True)
    df = pd.DataFrame(rows)
    require(len(df) == 70 and df.n_reference_seeds.sum() == 142 and df.n_official_seeds.sum() == 350 and df.validation.sum() == 25807, "scope")
    df.to_csv(RESULTS / "paired_splits.csv", index=False)
    np.savez_compressed(RESULTS / "paired_assignments.npz", **assignments)
    np.savez_compressed(RESULTS / "mux_splits.npz", **mux_splits)
    return {p.name: file_sha(p) for p in (archive, kit, ROOT / "data/gse263333_compact.npz")}


def poisoned_pool(protocol, manifest):
    """Rebuild the entire worker input with every non-support RNA/depth overwritten."""
    real_load = np.load
    offsets = {s["sample_accession"]: s["offset"] for s in manifest["sections"]}
    @contextmanager
    def poison(path, *args, **kwargs):
        with real_load(path, *args, **kwargs) as src:
            z = dict(src)
            tr, _ = patient_partition(z, protocol, offsets[Path(path).stem])
            mask = np.ones(len(z["coords"]), bool)
            mask[tr] = False
            z["counts_512"][mask], z["libraries"][mask] = 1e6, 0
            yield z
    with patch("smfvi_ft.m2.data.np.load", poison):
        return patients(protocol)


def verify_patients():
    base = ROOT / "results/phase4/patient_scaling"
    prior = pd.read_csv(base / "gse293065_scaling_section_results.csv")
    prior = prior[prior.model == "Support_Gene_Mean"].set_index(["protocol", "sample_accession"])
    manifest = json.loads((PATIENT_DIR / "manifest.json").read_text())
    frozen = np.load(base / "gsm8875083_example_maps.npz", allow_pickle=False)
    require(sha256("\n".join(manifest["genes"]).encode()).hexdigest() ==
            manifest["feature_hash"] == "88d2576a59985281e527d1ce5c62ea8806600e99558223010c8925d5266394d4",
            "patient panel changed")
    rows, assignments = [], {}
    for protocol in PROTOCOLS:
        x, sections = patients(protocol, score=True)
        h = digest(x.pack())
        require(digest(poisoned_pool(protocol, manifest).pack()) == h,
                "non-support RNA changed a patient worker tensor")
        label = "contiguous" if protocol == "contiguous" else "tile_holdout"
        offset = 0
        for i, s in enumerate(sections):
            a = x.batch[:x.n] == i
            q = x.batch[x.n:] == i
            lib = x.library[a]
            med = np.median(lib[lib > 0])
            z = np.zeros((a.sum(), len(x.genes)), dtype=float)
            z[lib > 0] = np.log1p(x.counts[a][lib > 0] * (med / lib[lib > 0, None]))
            truth = s["truth"]
            obs = s["observed"]
            rmse = float(np.sqrt(np.mean((truth[:, obs] - z[:, obs].mean(0)) ** 2)))
            err = abs(rmse - prior.loc[(label, s["gsm"]), "rmse"])
            require(err < 1e-9, f"{label} {s['gsm']} support scale mismatch {err}")
            with np.load(PATIENT_DIR / (s["gsm"] + ".npz")) as orig:
                ids = x.train[a] - offset
                query = x.query[q] - offset
                raw = orig["counts_512"]
                depth = orig["libraries"]
                mask = np.ones(len(raw), bool)
                mask[ids] = False
                raw[mask], depth[mask] = 1e6, 0
                require(np.array_equal(raw[ids], x.counts[a]) and np.array_equal(depth[ids], x.library[a])
                        and np.array_equal(query, s["local"]) and mask[query].all(),
                        "non-support query in patient encoder")
                offset += len(raw)
            if s["gsm"] == "GSM8875083":
                prefix = f"SMFVI_GF_Expanded_MultiPlat__{label}__"
                for k, arr in (("coords", s["xy"]), ("truth", truth), ("obs", obs)):
                    require(np.allclose(frozen[prefix + k], arr), "archived patient target mismatch")
            for key, value in (("train", ids), ("query", query), ("assayed", obs),
                               ("mm", x.mm[np.r_[a, q]])):
                assignments[f"{protocol}__{s['gsm']}__{key}"] = value
            rows.append(dict(protocol=label, section=s["gsm"], donor=s["donor"],
                             n_training=int(a.sum()), n_query=int(q.sum()), n_genes=int(obs.sum()),
                             nominal_um=100., input_sha256=h,
                             assignment_sha256=digest({"tr": ids, "va": query, "obs": obs}),
                             support_median=med, support_mean_rmse_abs_diff=err, poison_invariant=True))
        del x, sections
    df = pd.DataFrame(rows)
    require(len(df) == 50 and len(manifest["sections"]) == 25 and df.donor.nunique() == 18, "scope")
    df.to_csv(RESULTS / "patient_splits.csv", index=False)
    np.savez_compressed(RESULTS / "patient_assignments.npz", **assignments)
    print("50 patient partitions verified", flush=True)


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True, parents=True)
    hashes = verify_paired()
    verify_patients()
    measurements = {f"data/m2_input/{section}/{name}": file_sha(input_dir() / section / name)
                    for section in PAIRED if section != MUX for name in ("metadata.npz", "rna.npz")}
    for fn in [ROOT / "data/gse263333_compact.npz", *PATIENT_DIR.glob("GSM*.npz")]:
        measurements[fn.relative_to(ROOT).as_posix()] = file_sha(fn)
    require(len(measurements) == 52, "missing measurement files")
    (RESULTS / "measurement_hashes.json").write_text(json.dumps(measurements, sort_keys=True, indent=2) + "\n")
    (RESULTS / "archive_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
