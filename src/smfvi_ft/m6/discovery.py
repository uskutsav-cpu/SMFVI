"""Assemble the full spatial audit. This module has no external clinical loader."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import json
from importlib.metadata import version
import platform

import numpy as np

from ..m2.protocol import digest
from .common import (CACHE, CONTROL, LOCK, LUNG, METHODS, PRIMARY, RESULT, ROOT, SEEDS, check, dump, records,
                     sha, table, threads)
from .spatial_data import panel_names
from .states import Discovery, holm


def load_patches(sections, model, *, verify=True):
    info, patches = [], {}
    for row in sections:
        gsm = row["gsm"]
        file = CACHE / "patches" / model / f"{gsm}.npz"
        with np.load(file, allow_pickle=False) as f:
            data = dict(f)
        meta = json.loads(str(data.pop("metadata")))
        check(meta["sha256"] == digest(data), "patch payload mismatch")
        check(meta["stats"]["model"] == model and meta["stats"]["gsm"] == gsm, "wrong fit")
        check(len(data["train_id"]) == meta["stats"]["spots"], "spot alignment")
        if model != "PCA":
            check(tuple(m["seed"] for m in meta["fits"]) == SEEDS, "incomplete seed set")
            if verify:
                for m in meta["fits"]:
                    check(sha(CACHE / model / f"{gsm}_{m['seed']}.npz") == m["sha256"], "fit changed")
        info.append(meta)
        patches[gsm] = data
    return info, patches


def signflip_p(d):
    """Exact two-sided paired test on the mean of independent donor differences."""
    d = np.asarray(d, float)
    check(0 < len(d) <= 22, "invalid sign-flip size")
    values = np.zeros(1)
    for shift in d:
        values = np.r_[values-shift, values+shift]
    return float(np.mean(np.abs(values) >= abs(d.sum())-1e-12))


def readout_comparison(stats, sections):
    donor = {r["gsm"]: r["patient_id"] for r in sections}
    patients = sorted(set(donor.values()))
    boot = np.random.default_rng(6007).integers(len(patients), size=(2000, len(patients)))
    summary, grouped = [], []
    metrics = ("pearson", "relative_rmse", "moran_mae", "depth_hsic", "adjacency_agreement",
               "coverage", "band_energy", "h0_bottleneck", "h1_bottleneck", "seed_ari")
    for name in METHODS:
        rows = [d for d in stats if d["model"] == name]
        check(len(rows) == len(sections), "not a complete cohort")
        values = {}
        for m in metrics:
            if m == "seed_ari" and name == "PCA":
                continue
            values[m] = np.asarray([np.mean([d[m] for d in rows if donor[d["gsm"]] == p])
                                    for p in patients])
        for i, patient in enumerate(patients):
            grouped.append(dict(model=name, patient_id=patient, **{m: values[m][i] if m in values
                                                                   else None for m in metrics}))
        r = values["pearson"]
        if name == METHODS[0]:
            reference = r.copy()
        diff = reference - r
        lo, hi = np.quantile(r[boot].mean(1), [.025, .975])
        dlo, dhi = np.quantile(diff[boot].mean(1), [.025, .975])
        summary.append(dict(model=name, patients=len(patients), sections=len(rows),
                            **{m: np.mean(values[m]) if m in values else None for m in metrics},
                            pearson_lo=lo, pearson_hi=hi, gf_minus_model=diff.mean(),
                            delta_lo=dlo, delta_hi=dhi, gf_wins=int((diff > 1e-12).sum()),
                            ties=int((np.abs(diff) <= 1e-12).sum()),
                            gf_losses=int((diff < -1e-12).sum()),
                            exact_p=signflip_p(diff) if name != METHODS[0] else None, holm_p=None))
    for row, p in zip(summary[1:], holm([r["exact_p"] for r in summary[1:]]), strict=True):
        row["holm_p"] = p
    table(RESULT / "readout_patients.csv", grouped)
    table(RESULT / "readout_summary.csv", summary)


def state_support(patients):
    """Descriptive support among distinct patients, including each within-pair change."""
    output = []
    for m in METHODS:
        rows = {(r["patient_id"], r["lesion_site"]): r for r in patients if r["method"] == m}
        ids = {p for p, _ in rows}
        pairs = sorted(p for p in ids if (p, PRIMARY) in rows and (p, LUNG) in rows)
        check(len(pairs) == 4, "unexpected pair count")
        for j in range(1, 7):
            k = f"state{j}"
            selected = dict(method=m, state=j)
            for site, label in ((PRIMARY, "primary"), (LUNG, "lung")):
                values = np.array([r[k] for (_, group), r in rows.items() if group == site])
                selected[label+"_present"] = int((values > 0).sum())
                selected[label+"_n"] = len(values)
                selected[label+"_median"] = float(np.median(values))
                selected[label+"_max"] = float(values.max())
            changes = {p: rows[p, LUNG][k]-rows[p, PRIMARY][k] for p in pairs}
            selected.update({"change_patient_"+p.rsplit("_", 1)[1]: v for p, v in changes.items()})
            selected["paired_mean_change"] = float(np.mean(list(changes.values())))
            output.append(selected)
    return output


def assemble():
    from .field import PARAMETERS, source_hashes
    check(not LOCK.exists(), "locked release cannot be overwritten, use scripts/m6_replay.py")
    sources = source_hashes()
    canonical = {p: sha(ROOT/p) for p in ("src/smfvi_ft/c1.py", "src/smfvi_ft/gauge_theory.py",
                                          "src/smfvi_ft/model_smfvi_gf.py", "src/smfvi_ft/sparse_diffusion.py")}
    for key, module in (("c1", "c1"), ("model", "model_smfvi_gf"), ("sparse", "sparse_diffusion")):
        check(sources[key] == canonical[f"src/smfvi_ft/{module}.py"], "different canonical implementation")
    sections = [s for s in records(RESULT / "sections.csv") if int(s["included"])]
    packages = ("torch", "numpy", "scipy", "scikit-learn", "ripser", "gudhi", "threadpoolctl")
    dump(RESULT/"engine.json", dict(python=platform.python_version(), architecture=platform.machine(),
         platform=platform.system(), versions={name: version(name) for name in packages},
         field_sources=sources, canonical_sha256=canonical, field_parameters=PARAMETERS, threads=threads()))
    genes = np.concatenate(panel_names()[:2])
    runs, stats, receipts, contrasts, tests, fractions, held, centers = ([] for _ in range(8))
    atlas, nulls, paths, weights, markers = {}, {}, {}, {}, []
    for method in METHODS:
        meta, data = load_patches(sections, method)
        for s in meta:
            check(s["sparse_sha256"] == sources["sparse"], "sparse operator changed")
            if method == "SMFVI_GF":
                check(all(r["sources"] == sources and r["parameters"] == PARAMETERS for r in s["fits"]),
                      "inconsistent field implementation")
            stats.append(s["stats"])
            runs.extend(s["seeds"])
            receipts.extend(s["fits"])
        model = Discovery(sections, data, genes)
        check(len(model.keys) == 18 and len(model.labels) == 3360, "bad site units")
        audit = model.audit()
        fit = audit["fit"]
        paths[method] = audit["folds"]
        weights[method] = audit["weights"]
        for gene, beta in audit["weights"].items():
            markers.append(dict(method=method, gene=gene, weight=beta,
                                selection_count=audit["stability"][gene], folds=len(audit["folds"])))
        if method == "SMFVI_GF":
            weights["Pseudobulk"] = model.signature(fit, np.ones(len(model.keys), bool), bulk=True)[0]
        tests.append(dict(method=method, **audit["summary"]))
        contrasts.extend(dict(method=method, **r) for r in audit["states"])
        nulls[method + "_max"] = audit["max_null"]
        nulls[method + "_auc"] = audit["auc_null"]
        for k, score, a in zip(model.keys, audit["scores"], fit.area, strict=True):
            held.append(dict(method=method, patient_id=k[0], lesion_site=k[1], lopo_score=score,
                             **{f"state{i+1}": v for i, v in enumerate(a)}, background=1.-a.sum()))
        for j, gene in enumerate(fit.genes):
            centers.append(dict(method=method, gene=gene, contrast=audit["vector"][j],
                                **{f"state{i+1}": v for i, v in enumerate(fit.centers[:, j])}))
        for r in sections:
            g = r["gsm"]
            d = data[g]
            sid = g + "_row"
            if sid in atlas:
                check(np.array_equal(atlas[sid], d["train_id"]), "mismatched spot axis")
            atlas[sid] = d["train_id"].astype(np.int32)
            atlas[g + "_" + method] = fit.assignments[g]
            atlas[g + "_" + method + "_patch"] = d["patch_ids"].astype(np.int32)
            frac = fit.section_area[g]
            fractions.append(dict(method=method, gsm=g, patient_id=r["patient_id"], lesion_site=r["lesion_site"],
                                  n=len(d["train_id"]), **{f"state{i+1}": v for i, v in enumerate(frac)},
                                  background=float(np.mean(fit.assignments[g] == -1))))
        print("Audited", method, len(meta), "sections", len(audit["folds"]), "patient folds", flush=True)

    check(len(receipts) == 375 and len(runs) == 400, "missing fit or control")
    for endpoint in ("maxT_p", "lopo_p"):
        for r, p in zip(tests, holm([s[endpoint] for s in tests]), strict=True):
            r[endpoint.replace("_p", "_holm")] = p
    weights["Proliferation"] = {g: 1/len(CONTROL) for g in CONTROL}
    readout_comparison(stats, sections)
    for file, rows in (("readout_runs", runs), ("spatial_sections", stats),
                       ("site_tests", tests), ("state_contrasts", contrasts),
                       ("section_fractions", fractions), ("patient_site", held),
                       ("state_support", state_support(held)),
                       ("centers", centers), ("marker_stability", markers)):
        table(RESULT / (file + ".csv"), rows)
    dump(RESULT / "fit_receipts.json", receipts)
    dump(RESULT / "discovery_folds.json", paths)
    np.savez_compressed(RESULT / "spatial_atlas.npz", **atlas)
    np.savez_compressed(RESULT / "site_randomizations.npz", **nulls)
    return weights
