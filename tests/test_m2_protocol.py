"""Train/query boundaries, actual routing, and score semantics in Milestone 2."""
from __future__ import annotations

import ast
import json
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m2 import cache
from smfvi_ft.m2.data import (coords_mm, mux_fold, mux_input, patient_partition,
                              protein_fold, tile_folds, validate_partition)
from smfvi_ft.m2.evaluation import (GF, MAIN, paired_references, guardrail,
                                    holm, paired_stat, use_topology)
from smfvi_ft.m2.protocol import (DEV, MUX, PAIRED, Inputs, counts_with_remainder, digest,
                                   models_for, plan, standardize)


def test_exact_schedule_and_assay_routing():
    all_fits = set(plan())
    reference = set(plan(matched_only=True))
    assert len(all_fits) == 1835
    assert len(reference) == 795
    assert reference < all_fits
    assert len([k for k in all_fits if k[0] in PAIRED]) == 1750
    assert len([k for k in reference if k[0] in PAIRED]) == 710
    assert len(PAIRED) == 14 and set(DEV) == {"humantonsil", "mousespleen"}
    assert "SpatialGlue_3M" in models_for(MUX) and "MultiVI" in models_for(MUX)
    assert "totalVI" not in models_for(MUX) and "SpatialGlue" not in models_for(MUX)
    for tissue in PAIRED:
        assert len(models_for(tissue)) == 5
        if tissue != MUX:
            assert "SpatialGlue" in models_for(tissue) and "totalVI" in models_for(tissue)
        for model in models_for(tissue):
            keys = {(fold, seed) for t, fold, m, seed in all_fits if t == tissue and model == m}
            assert len(keys) == 25 and sum(s == 17 for _, s in keys) == 5
    assert models_for("tile") == models_for("contiguous") == ("scVI",)
    with pytest.raises(KeyError):
        models_for("unregistered")


def test_production_imports_have_no_local_model_fallback():
    base = ROOT / "src/smfvi_ft/m2"
    paths = list(base.glob("*.py")) + list((ROOT / "scripts").glob("m2_*.py"))
    for path in paths:
        source = path.read_text()
        tree = ast.parse(source)
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                imports = [v.name for v in n.names]
            elif isinstance(n, ast.ImportFrom):
                imports = [n.module or ""] + [v.name for v in n.names]
            else:
                continue
            assert not any(name.split(".")[-1] in {
                "baselines", "model_smfvi_gf", "blackbox_audit", "gauge_theory"
            } for name in imports)
    for file in ("embedding.py", "native.py", "variational.py", "interpolation.py"):
        tree = ast.parse((base / file).read_text())
        assert not any(isinstance(node, (ast.ClassDef, ast.Try)) for node in ast.walk(tree))
    worker = (base / "worker.py").read_text()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert worker.index(key) < worker.index("import torch") < worker.index("import numpy")
    assert "torch.set_num_threads(1)" in worker
    assert "torch.set_num_interop_threads(1)" in worker


def example_protein():
    rng = np.random.default_rng(25)
    xy = np.array(list(product(range(1, 31), repeat=2)))
    a = {"xy": xy, "genes": np.array([f"g{i}" for i in range(176)] + ["MT-1", "RPL5", "ERCC-9"]),
         "x": rng.integers(0, 100, size=(len(xy), 13)),
         "proteins": np.array([f"p{i}" for i in range(12)] + ["isotype"])}
    rna = sparse.csr_matrix(rng.poisson(1.2, (len(xy), len(a["genes"]))))
    return a, rna


def test_poison_every_excluded_row_including_guard():
    a, y = example_protein()
    x, score = protein_fold("humanGBM", 0, supplied=(a, y), score=True)
    assert len(x.genes) == 128 and all(g.startswith("g") for g in x.genes)
    assert x.counts.shape[0] == x.target.shape[0] == x.library.shape[0] == x.n
    assert x.q == len(score["truth"]) and x.n + x.q < y.shape[0]
    altered = y.toarray()
    excluded = np.setdiff1d(np.arange(len(altered)), x.train)
    altered[excluded] = 0
    altered[excluded, 174] = 10**7
    other, changed = protein_fold("humanGBM", 0, supplied=(a, sparse.csr_matrix(altered)), score=True)
    assert not np.array_equal(score["truth"], changed["truth"])
    assert digest(x.pack()) == digest(other.pack())
    altered[x.train[0], 2] += 1000
    changed = protein_fold("humanGBM", 0, supplied=(a, sparse.csr_matrix(altered)))
    assert digest(x.pack()) != digest(changed.pack())
    assert x.raw[0].shape == (x.n + x.q, 12)
    assert np.allclose(counts_with_remainder(x).sum(1), x.library)


def test_mux_top_ranking_is_not_reselected_from_heldout():
    data = mux_input()
    x = mux_fold(2, supplied=data)
    mask = np.ones(len(data["xy"]), bool)
    mask[x.train] = False
    data["rna_counts"][mask] = 1.0e8
    data["rna_lib"][mask] = 0.
    other = mux_fold(2, supplied=data)
    assert digest(x.pack()) == digest(other.pack())
    assert len(x.views) == 2 and x.counts.shape == (x.n, 256)


def test_inputs_reject_overlap_bad_shapes_and_bad_depth():
    x = protein_fold("humanGBM", 1, supplied=example_protein())
    assert digest(x.pack()) == digest(Inputs.unpack(x.pack()).pack())
    for bad in [replace(x, query=x.train[:x.q]), replace(x, library=np.zeros(x.n)),
                replace(x, target=np.vstack([x.target, x.target[:1]])),
                replace(x, library=np.r_[x.library, 300]),
                replace(x, mm=x.mm[:-1]), replace(x, views=())]:
        with pytest.raises(ValueError):
            bad.pack()
    with pytest.raises(TypeError):
        Inputs.unpack(x.pack() | {"query_library": np.ones(x.q)})
    with pytest.raises(TypeError):
        digest({"pickle": np.array([object()], dtype=object)})


def test_tile_guards_mm_and_training_only_statistics():
    x = np.arange(40).reshape(20, 2).astype(float)
    stats = standardize(x, 10)
    x[10:] = 10**9
    altered = standardize(x, 10)
    assert all(np.array_equal(stats[i], altered[i]) for i in (1, 2))
    xy = example_protein()[0]["xy"]
    fold, tiles = tile_folds(xy)
    assert len(set(fold)) == 5
    assert all(len(np.unique(fold[tiles == t])) == 1 for t in set(tiles))
    mm = coords_mm(10 * xy + 2, 25.)
    assert np.isclose(np.median(cKDTree(mm).query(mm, k=2)[0][:, 1]), .025)
    with pytest.raises(ValueError):
        validate_partition(xy, np.array([0, 3]), np.array([1]))
    with pytest.raises(ValueError):
        validate_partition(xy, np.array([0, 2]), np.array([9]), tiles)
    with pytest.raises(ValueError):
        validate_partition(xy, np.array([0, 0]), np.array([45]))


def test_frozen_patient_protocols_and_calibration_exclusion():
    base = ROOT / "data/gse293065_compact"
    records = json.loads((base / "manifest.json").read_text())["sections"]
    assert len(records) == 25
    for record in records:
        file = base / (record["sample_accession"] + ".npz")
        with np.load(file, allow_pickle=False) as z:
            tr, va = patient_partition(z, "contiguous", 0)
            assert not np.intersect1d(np.r_[tr, va], z["calibration_seed101"]).size
            assert z["coords"][tr, 0].max() < z["coords"][va, 0].min()
            tr, va = patient_partition(z, "tile", record["offset"])
            dist = cKDTree(z["coords"][va]).query(z["coords"][tr])[0]
            assert len(tr) > 20 and dist.min() > 1.5


def test_phase4_scores_masks_and_inference_units():
    refs = paired_references()
    gf = refs[refs.model == GF]
    assert len(gf) == 142 and gf.fine_h1_w1.count() == 54
    got = gf.groupby("tissue")[MAIN].mean()
    assert np.allclose(got.mean().to_numpy(), [1.0701, .2532, .2201, .1371], atol=5e-5, rtol=0)
    assert len(got.drop(list(DEV))) == 12
    assert use_topology(MUX, 4, 29) and not use_topology("humanskin", 1, 17)
    assert paired_stat([-1, -1, -1, -1], lower=True)["p_flip"] == .125
    assert paired_stat(np.zeros(12), lower=False)["p_flip"] == 1.
    assert np.allclose(holm([.05, .01, .03]), [.06, .03, .06])
    with pytest.raises(ValueError):
        paired_stat([1., np.nan], lower=False)
    ref = dict(bio_score=.5, organ_marker_r2=.4)
    assert guardrail(dict(bio_score=.45, organ_marker_r2=.35), ref)["guardrail_pass"]
    assert not guardrail(dict(bio_score=.5, organ_marker_r2=.3), ref)["guardrail_pass"]
    assert not guardrail(dict(bio_score=.44), {"bio_score": .5})["guardrail_pass"]


def test_numpy_cache_rejects_tampering(tmp_path):
    x = protein_fold("humanGBM", 1, supplied=example_protein())
    dest = tmp_path / "example.npz"
    cache.save(dest, x, np.ones((x.q, len(x.genes))), np.ones((x.q, 2)), {"a": np.ones(2)},
               dict(model="MISO"))
    cache.read(dest)
    with np.load(dest, allow_pickle=False) as z:
        raw = dict(z)
    raw["prediction"][0, 0] += .01
    np.savez_compressed(dest, **raw)
    with pytest.raises(ValueError, match="corrupt cache"):
        cache.read(dest)


def test_saved_partitions_are_complete_and_poison_invariant():
    base = ROOT / "results/m2"
    paired = pd.read_csv(base / "paired_splits.csv")
    assert len(paired) == 70 and paired.validation.sum() == 25807
    assert paired.n_reference_seeds.sum() == 142 and paired.n_official_seeds.sum() == 350
    assert paired.poison_invariant.all() and paired.max_target_error.max() < 2e-6
    with np.load(base / "paired_assignments.npz", allow_pickle=False) as z:
        for t in PAIRED:
            ids = np.concatenate([z[f"{t}__{i}__tissue_id"] for i in range(5)])
            assert np.array_equal(np.sort(ids), np.arange(len(ids)))
            for i in range(5):
                tr, va = z[f"{t}__{i}__train"], z[f"{t}__{i}__query"]
                assert not np.intersect1d(tr, va).size
                assert len(z[f"{t}__{i}__mm"]) == len(tr) + len(va)
    pat = pd.read_csv(base / "patient_splits.csv")
    assert len(pat) == 50 and pat.section.nunique() == 25 and pat.donor.nunique() == 18
    assert pat.poison_invariant.all() and pat.support_mean_rmse_abs_diff.max() < 1e-9
