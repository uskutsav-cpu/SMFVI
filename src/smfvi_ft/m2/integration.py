"""Fully observed, independent M1 integration cohorts. Never used for prediction.

The six-cluster labels are data-derived surrogates. They are kept outside Inputs.
Organ purity and marker regressions are diagnostics, not held-out RNA predictions.
"""
from __future__ import annotations

from collections import defaultdict
import json
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, silhouette_score

from .data import PATIENT_DIR, PITCH, coords_mm, section
from .protocol import DBIT, Inputs, projection, require, standardize

MARKERS = "KRT10 KRT14 KRT5 DSP IGKC IGHG1 MS4A1 CD74 CD1A CD4 CD8A HBB HBA1 HBA2 CD163 MARCO".split()
HUMAN = ("humantonsil", "humanspleen", "humanthymus", "humanskin")
COHORTS = {
    "DBiT": ("SameTissue_DBiT_E10Embryo_4Rep", "scib_same_tissue_dbit_replicates.csv"),
    "Osteo": ("SameTissue_GSE293065_Osteo_14Rep", "scib_same_tissue_gse293065_replicates.csv"),
    "HumanCITE": ("CrossOrgan_HumanCITE_4Organs", "scib_cross_organ_guardrail.csv"),
}


def zscore(x):
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-4)


def joint_matrices(name):
    rng = np.random.default_rng(42)
    batches, ids, mm, counts, libs, aux, marker_expr, within = [], [], [], [], [], [], [], []
    if name == "Osteo":
        manifest = json.loads((PATIENT_DIR / "manifest.json").read_text())
        donors = defaultdict(list)
        for rec in manifest["sections"]:
            donors[rec["donor_group"]].append(rec["sample_accession"])
        names = [s for d in sorted(donors) if len(donors[d]) == 2 for s in sorted(donors[d])]
        require(len(names) == 14, "serial section count changed")
        shared = np.ones(512, bool)
        for gsm in names:
            with np.load(PATIENT_DIR / (gsm + ".npz")) as z:
                shared &= z["observed_mask"]
        for j, gsm in enumerate(names):
            with np.load(PATIENT_DIR / (gsm + ".npz")) as z:
                coords = z["coords"].astype(float)
                sel = np.sort(rng.choice(len(coords), min(150, len(coords)), replace=False))
                c = z["counts_512"][sel][:, shared].astype(float)
                lib = np.maximum(z["libraries"][sel].astype(float), 1.)
                counts.append(c)
                libs.append(lib)
                mm.append(coords_mm(coords, 100.)[sel])
                batches.append(np.full(len(sel), j, dtype=np.int32))
                ids.append(sel)
                within.append(zscore(np.log1p(c * (1e4 / lib[:, None]))))
        c, lib = np.vstack(counts), np.concatenate(libs)
        expr = np.log1p(c * (1e4 / lib[:, None]))
        keep = np.argsort(-expr.var(0))[:128]
        other = np.setdiff1d(np.arange(c.shape[1]), keep)
        view = projection(zscore(expr[:, other]).astype(np.float32), len(c))[0]
        raw, target = c[:, other], expr[:, keep]
        labels = np.asarray(manifest["genes"])[shared]
        gene, aux_names = labels[keep], labels[other]
        c = c[:, keep]
    else:
        require(name in ("DBiT", "HumanCITE"), "unknown joint task")
        names = DBIT if name == "DBiT" else HUMAN
        # First pass intersects identifiers only. The integration cohort is fully observed.
        maps, p_maps, totals = [], [], []
        for s in names:
            a, y = section(s)
            maps.append({str(g): i for i, g in enumerate(a["genes"])})
            p_maps.append({str(p): i for i, p in enumerate(a["proteins"])
                           if "isotype" not in str(p).lower()})
            totals.append(np.asarray(y.sum(axis=0)).ravel())
        shared = sorted(set.intersection(*(set(m) for m in maps)))
        aux_names = sorted(set.intersection(*(set(m) for m in p_maps)))
        mass = np.zeros(len(shared))
        for mapping, sums in zip(maps, totals, strict=True):
            mass += sums[[mapping[g] for g in shared]]
        gene = np.asarray(shared)[np.argsort(-mass)[:128]]
        markers = [g for g in MARKERS if g in shared]
        for j, s in enumerate(names):
            a, y = section(s)
            xy = a["xy"]
            sel = np.sort(rng.choice(len(xy), min(350, len(xy)), replace=False))
            prot = a["x"][sel][:, [p_maps[j][key] for key in aux_names]].astype(float)
            c = y[sel][:, [maps[j][g] for g in gene]].toarray().astype(float)
            lib = np.maximum(np.asarray(y[sel].sum(1)).ravel(), 1.)
            counts.append(c)
            aux.append(prot)
            libs.append(lib)
            mm.append(coords_mm(xy, PITCH[s])[sel])
            batches.append(np.full(len(sel), j, np.int32))
            ids.append(sel)
            zp = zscore(np.log1p(prot * (1e4 / np.maximum(prot.sum(1, keepdims=True), 1.))))
            if name == "DBiT":
                within.append(np.hstack([zp, zscore(np.log1p(c * (1e4 / lib[:, None])))]))
            else:
                within.append(zp)
                m = y[sel][:, [maps[j][g] for g in markers]].toarray().astype(float)
                marker_expr.append(np.log1p(m * (1e4 / lib[:, None])))
        raw, c, lib = np.vstack(aux), np.vstack(counts), np.concatenate(libs)
        target = np.log1p(c * (1e4 / lib[:, None]))
        view = zscore(np.log1p(raw * (1e4 / np.maximum(raw.sum(1, keepdims=True), 1.)))).astype(np.float32)
        if name == "HumanCITE":
            view = projection(view, len(view))[0]
    x = Inputs(name, 0, np.arange(len(c)), np.empty(0, int), np.asarray(gene), np.vstack(mm),
               np.concatenate(batches), c.astype(np.float32), lib, target,
               (view,), (raw.astype(np.float32),)).check()
    return x, dict(within=within, ids=np.concatenate(ids), names=list(names), aux_names=list(aux_names),
                   markers=zscore(np.vstack(marker_expr)) if marker_expr else None)


def cohort(name, *, score=False):
    x, info = joint_matrices(name)
    if not score:
        return x
    u, s, _ = np.linalg.svd(np.vstack(info.pop("within")), full_matrices=False)
    info["bio"] = KMeans(n_clusters=6, n_init=20, random_state=42).fit_predict(u[:, :16] * s[:16])
    rna = standardize(x.target, x.n)[0]
    u, s, _ = np.linalg.svd(np.hstack([x.views[0], rna]), full_matrices=False)
    info["reference"] = u[:, :16] * s[:16]
    return x, info


def organ_score(z, labels, marker):
    z = z.astype(float)
    nn = cKDTree(z).query(z, k=26)[1][:, 1:]
    folds = np.array_split(np.random.default_rng(42).permutation(len(z)), 5)
    pred = np.zeros_like(marker)
    for j, va in enumerate(folds):
        tr = np.concatenate([f for i, f in enumerate(folds) if i != j])
        pred[va] = Ridge(alpha=10.).fit(z[tr], marker[tr]).predict(z[va])
    r2 = [max(0., r2_score(marker[:, g], pred[:, g])) for g in range(marker.shape[1])
          if marker[:, g].std() > 1e-6]
    return dict(organ_knn_purity=float((labels[nn] == labels[:, None]).mean()),
                organ_asw=(silhouette_score(z, labels) + 1) / 2, organ_marker_r2=np.mean(r2))


def measures(x, info, z, seed):
    from smfvi_ft.metrics import scib_bio_batch_metrics
    result = scib_bio_batch_metrics(z, info["bio"], x.batch, k_lisi=25, seed=seed)
    if info["markers"] is not None:
        result.update(organ_score(z, x.batch, info["markers"]))
    return result
