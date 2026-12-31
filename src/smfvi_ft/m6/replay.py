"""Independent consistency checks using only the public release and compact tissue.

No downloads, patient-level clinical data, old benchmark runners or model fits
are needed. The deep spatial check refits only the weighted patch clustering.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import norm

from ..m2.protocol import PARAMS, digest
from .common import (CACHE, COMPACT, LOCK, METHODS, OFFICIAL, PROVENANCE, RESULT, ROOT, SEEDS,
                     check, fingerprint, records, sha)
from .discovery import signflip_p, state_support
from .lock import NAMES, RULES, require_commit
from .scoring import coverage, empirical, matched_draws
from .spatial_data import assay, panel_names, prepare
from .states import Discovery, holm, marker_weights, randomizations
from .survival import km_curve, logrank


def csv(name):
    return records(RESULT/(name+".csv"))


def read(path):
    return json.loads(Path(path).read_text())


def close(actual, reference, name, tol=1e-10):
    check(np.allclose(np.asarray(actual, float), np.asarray(reference, float),
                      rtol=tol, atol=tol, equal_nan=False), f"different {name}")


def row(rows, **keys):
    match = [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]
    check(len(match) == 1, f"expected one entry {keys}, found {len(match)}")
    return match[0]


def chronology():
    prov = read(PROVENANCE)
    doc = require_commit(prov["lock_commit"])
    check(prov["lock_file_sha256"] == sha(LOCK) and prov["lock_sha256"] == doc["sha256"],
          "wrong clinical analysis lock")
    frozen = datetime.fromisoformat(doc["frozen_utc"])
    commit_time = subprocess.check_output(["git", "show", "-s", "--format=%cI", prov["lock_commit"]],
                                          cwd=ROOT, text=True).strip()
    committed = datetime.fromisoformat(commit_time)
    check(committed >= frozen.replace(microsecond=0), "lock commit predates the archived lock")
    check(prov["locked_utc"] == doc["frozen_utc"] and prov["downloads"], "missing download chronology")
    for rec in [*prov["downloads"].values(), *prov["unsuccessful_requests"]]:
        check(rec["url"].startswith("https://") and datetime.fromisoformat(rec["started_utc"]) > max(frozen, committed),
              "pre-lock request")
    for rec in prov["downloads"].values():
        check(rec["bytes"] > 0 and rec["http_code"] == 200 and len(rec["sha256"]) == 64 and
              rec["finished_utc"] >= rec["started_utc"], "download receipt")
    audit = read(RESULT/"validation_checks.json")
    check(audit["lock_sha256"] == doc["sha256"] and audit["max_absolute_error"] < 2e-6 and
          audit["comparisons"] == 8*audit["univariate_crosschecks"], "independent R/Python checks")
    return doc


def receipts(*, caches=False, original=True):
    ledger = read(RESULT/"fit_receipts.json")
    manifest = {r["gsm"]: r for r in csv("input_manifest")}
    universe = {(g, m, s) for g in manifest for m in METHODS if m != "PCA" for s in SEEDS}
    check(len(ledger) == len(universe) == 375, "wrong number of fits")
    reference = read(ROOT/"results/m2/smoke_receipts.json")
    engine = read(RESULT/"engine.json")
    for fit in ledger:
        m, g, seed = fit["model"], fit["gsm"], fit["seed"]
        universe.remove((g, m, seed))
        check(fit["input_sha256"] == manifest[g]["input_sha256"] and
              fit["spots"] == int(manifest[g]["n"]) and fit["dimension"] > 0, "wrong fit inputs")
        check(all(v in {None, 1} for v in fit["threads"].values()), "multithreaded fit")
        if m in OFFICIAL:
            check(not fit["smoke"] and fit["parameters"] == PARAMS[m], "incomplete model budget")
            for k in ("source_sha256", "adapter_sha256", "runtime_sha256", "implementation", "versions"):
                check(fit[k] == reference[m][k], "upstream provenance")
            if m == "SpaMosaic":
                check(fit["annoy_probe_sha256"] == reference[m]["annoy_probe_sha256"], "neighbor probe")
        else:
            check(fit["sources"] == engine["field_sources"] and
                  fit["parameters"] == engine["field_parameters"], "changed GF runtime")
            check(m == "SMFVI_GF" and fit["parameters"]["c1_guardrail"] and
                  fit["c2_max_abs"] < 5e-6 and 0 < fit["latent_rms"] < np.inf and
                  np.isfinite(fit["final_loss"]), "field check")
        if caches:
            path = CACHE/m/f"{g}_{seed}.npz"
            if original:
                check(sha(path) == fit["sha256"], "different original checkpoint")
            with np.load(path, allow_pickle=False) as f:
                arr = dict(f)
            meta = json.loads(str(arr.pop("metadata")))
            check(fit["payload_sha256"] == meta["payload_sha256"] == digest(arr), "fit payload")
            keys = set(meta) if original else set(meta)-{"elapsed_s", "threads"}
            check(keys <= set(fit) and all(fit[k] == meta[k] for k in keys), "cache receipt")
    check(not universe, "incomplete fits")
    repeat = read(RESULT/"runtime_recheck.json")
    field_index = {f"{v['gsm']}_{v['seed']}.npz": v["payload_sha256"] for v in ledger
                   if v["model"] == "SMFVI_GF"}
    check(repeat["fits"] == repeat["equal_arrays_all"] == len(field_index) == 75 and
          repeat["largest_latent_change"] == 0 and repeat["first_payload_index_sha256"] ==
          repeat["second_payload_index_sha256"] == fingerprint(field_index), "M6 runtime repeat")
    if caches:
        replay_fields(manifest)
    return len(ledger)


def replay_fields(manifest):
    """Regenerate every neutral latent and pointwise centering audit without training."""
    from ..m2.protocol import Inputs
    from .field import Field, field_input

    with torch.inference_mode():
        for g, sample in manifest.items():
            with np.load(CACHE/"inputs"/(g+".npz"), allow_pickle=False) as packed:
                x = Inputs.unpack(packed)
            check(digest(x.pack()) == sample["input_sha256"], "input digest")
            coords, m, neighbors, tech, weights, _ = field_input(x)
            for seed in SEEDS:
                with np.load(CACHE/"SMFVI_GF"/f"{g}_{seed}.npz", allow_pickle=False) as f:
                    model = Field()
                    state = {k[6:]: torch.from_numpy(f[k]) for k in f.files if k.startswith("state/")}
                    model.load_state_dict(state, strict=True)
                    model.eval()
                    posterior = model.bio(coords, m, neighbors, neutral_tech=True, sample=False)["z_bio"]
                    close(posterior.numpy(), f["latent"], "neutral posterior", 2e-6)
                    close(weights.numpy(), f["c1_weights"], "C1 weights", 1e-6)
                    err = model.anchor_error(posterior, tech)
                    close(err, json.loads(str(f["metadata"]))["c2_max_abs"], "C2-NL error", 1e-7)
                    check(err < 5e-6, "pointwise centering failed")


def refit_domains():
    """Recompute every held assay and canonical patch directly from the saved model arrays.

    This deliberately bypasses the patch cache. A matching fit hash alone cannot
    certify that the same measurements and partitions were computed from it.
    """
    from .spatial_eval import evaluate
    inputs = csv("input_manifest")
    stats, runs = csv("spatial_sections"), csv("readout_runs")
    verified = 0

    def same_record(calculated, saved):
        check(set(calculated) == set(saved), "measurement fields changed")
        for key, value in calculated.items():
            if value is None or isinstance(value, str):
                check(saved[key] == (value or ""), f"changed measurement {key}")
            else:
                close(value, saved[key], f"measurement {key}", tol=2e-7)

    with np.load(RESULT/"spatial_atlas.npz", allow_pickle=False) as atlas:
        for model in METHODS:
            for observed in inputs:
                gsm = observed["gsm"]
                data, section, probes, _ = evaluate(observed, model)
                key = gsm + "_" + model + "_patch"
                check(np.array_equal(data["train_id"], atlas[gsm+"_row"]), "changed spot order")
                check(np.array_equal(data["patch_ids"], atlas[key]), f"changed domains {model} {gsm}")
                same_record(section, row(stats, model=model, gsm=gsm))
                for probe in probes:
                    same_record(probe, row(runs, model=model, gsm=gsm, seed=probe["seed"]))
                verified += len(probes)
            print("Recomputed canonical patches and readouts", model, len(inputs), flush=True)
    check(verified == len(runs) == 400, "readout count")
    return verified


def readout():
    stats = csv("spatial_sections")
    runs = csv("readout_runs")
    patients = csv("readout_patients")
    summary = csv("readout_summary")
    sections = {r["gsm"]: r["patient_id"] for r in csv("sections") if int(r["included"])}
    check((len(stats), len(runs), len(patients), len(summary)) == (150, 400, 108, 6), "readout size")
    for g in sections:
        keep = [r for r in runs if r["gsm"] == g]
        check(len({(r["defined"], r["measured"]) for r in keep}) == 1 and
              all(r["defined"] == r["measured"] for r in keep), "inconsistent gene denominators")
        for name in METHODS:
            part = [r for r in keep if r["model"] == name]
            check(sorted(int(r["seed"]) for r in part) == ([0] if name == "PCA" else list(SEEDS)),
                  "seed mismatch")
            s = row(stats, model=name, gsm=g)
            for k in ("pearson", "relative_rmse", "depth_hsic", "moran_mae"):
                close(s[k], np.mean([float(r[k]) for r in part]), "seed mean")
    adjusted = []
    for name in METHODS:
        r = row(summary, model=name)
        x = []
        for p in sorted(set(sections.values())):
            estimate = np.mean([float(s["pearson"]) for s in stats if s["model"] == name and
                                sections[s["gsm"]] == p])
            close(estimate, row(patients, model=name, patient_id=p)["pearson"], "donor mean")
            x.append(estimate)
        x = np.asarray(x)
        close(x.mean(), r["pearson"], "grand mean")
        if name == METHODS[0]:
            ref = x
        else:
            d = ref - x
            close(d.mean(), r["gf_minus_model"], "paired mean difference")
            check([int(r[k]) for k in ("gf_wins", "ties", "gf_losses")] ==
                  [(d > 1e-12).sum(), (np.abs(d) <= 1e-12).sum(), (d < -1e-12).sum()], "paired signs")
            adjusted.append(signflip_p(d))
            close(adjusted[-1], r["exact_p"], "exact paired p")
    close([r["holm_p"] for r in summary[1:]], holm(adjusted), "paired Holm")
    return len(runs)


def signatures(doc):
    centers, sites, contrasts = csv("centers"), csv("site_tests"), csv("state_contrasts")
    units = csv("patient_site")
    n = [{k: float(v) if k.startswith("state") else v for k, v in r.items()} for r in units]
    for expected, actual in zip(state_support(n), csv("state_support"), strict=True):
        check(expected["method"] == actual["method"], "state method")
        numeric = [k for k in expected if k != "method"]
        close([expected[k] for k in numeric], [actual[k] for k in numeric], "state support")
    controls = read(RESULT/"discovery_folds.json")
    markers = csv("marker_stability")
    fractions = csv("section_fractions")
    fields = [f"state{j+1}" for j in range(6)]
    check(len(sites) == len(METHODS) and len(contrasts) == 36 and len(fractions) == 150, "missing states")
    with np.load(RESULT/"site_randomizations.npz", allow_pickle=False) as null:
        for m in METHODS:
            s = row(sites, method=m)
            basis = [r for r in centers if r["method"] == m]
            genes = [r["gene"] for r in basis]
            centers_m = np.asarray([[r[k] for k in fields] for r in basis], float)
            check(len(genes) == int(s["eligible_genes"]) == len(set(genes)), "eligible genes")
            patients = [r for r in units if r["method"] == m]
            ids = [(r["patient_id"], r["lesion_site"]) for r in patients]
            labels = randomizations(ids)
            check(labels.shape == (3360, 18) and len({p for p, _ in ids}) == 14, "site permutation units")
            area = np.asarray([[r[k] for k in fields] for r in patients], float)
            for i, (p, site) in enumerate(ids):
                raw = [r for r in fractions if (r["method"], r["patient_id"], r["lesion_site"]) == (m,p,site)]
                close(area[i], np.mean(np.asarray([[r[k] for k in fields] for r in raw], float), axis=0),
                      "within-patient repeat collapse")
            lung, primary = labels @ area / 10., (1-labels) @ area / 8.
            change = lung - primary
            mx = np.max(np.abs(change), axis=1)
            close(mx, null[m+"_max"], "site maximum distribution")
            close(mx[0], s["max_shift"], "observed maximum")
            close(np.mean(mx >= mx[0]-1e-12), s["maxT_p"], "max-state test")
            auc = null[m+"_auc"]
            check(len(auc) == 3360 and np.all((0 <= auc) & (auc <= 1)), "invalid AUC")
            close(auc[0], s["lopo_auc"], "observed site AUC")
            close(np.mean(abs(auc-.5) >= abs(auc[0]-.5)-1e-12), s["lopo_p"], "site AUC test")
            for j in range(6):
                state = row(contrasts, method=m, state=j+1)
                close([state[k] for k in ("primary", "lung", "difference")],
                      (primary[0,j], lung[0,j], change[0,j]), "lesion occupancy")
                threshold = abs(change[0,j])-1e-12
                close([state["exact_p"], state["maxT_p"]],
                      [np.mean(abs(change[:, j]) >= threshold), np.mean(mx >= threshold)], "state p")
            vector = centers_m @ change[0]
            close(vector, [r["contrast"] for r in basis], "signed projection")
            reconstructed = marker_weights(genes, vector)
            w = doc["signatures"][m]["weights"]
            check(w.keys() == reconstructed.keys(), "marker identity")
            close([reconstructed[g] for g in w], list(w.values()), "marker weight")
            folds = controls[m]
            check(len(folds) == len({f["held_patient"] for f in folds}) == 14 and
                  all(f["training_patients"] == 13 for f in folds), "patient holdouts")
            for gene in w:
                expected = sum(f["weights"].get(gene, 0)*w[gene] > 0 for f in folds)
                check(expected == int(row(markers, method=m, gene=gene)["selection_count"]), "stability")
    for a, b in (("maxT_p", "maxT_holm"), ("lopo_p", "lopo_holm")):
        close([r[b] for r in sites], holm([r[a] for r in sites]), "site Holm")
    return len(contrasts)


def atlas(doc, *, refit=False):
    """Check every patch for connectivity and spot-level consistency.

    Reconstruct patch markers directly from the raw compact tissue matrices,
    exercising a different aggregation path from the sparse training pipeline.
    """
    from scipy.spatial import cKDTree
    sections = [r for r in csv("sections") if int(r["included"])]
    inputs, stats, fractions = csv("input_manifest"), csv("spatial_sections"), csv("section_fractions")
    genes = np.concatenate(panel_names()[:2])
    data = {m: {} for m in METHODS}
    n_spots = 0
    with np.load(RESULT/"spatial_atlas.npz", allow_pickle=False) as a:
        check(len(a.files) == len(sections)*(2*len(METHODS)+1), "atlas inventory")
        for sec in sections:
            g = sec["gsm"]
            index = row(inputs, gsm=g)
            check(index["compact_sha256"] == sha(COMPACT/(g+".npz")), "compact matrix changed")
            train = a[g+"_row"]
            counts, lib, mm = assay(g)
            check(len(train) == int(index["n"]) and len(np.unique(train)) == len(train), "spot count")
            check(len(counts) == int(index["n"])+int(index["zero_library"]), "spot exclusions")
            n_spots += len(train)
            edges = cKDTree(mm[train]).query_pairs(.10001, output_type="ndarray")
            if refit:
                x = prepare(counts, lib, mm)
                check(np.array_equal(train, x.train), "different spots")
                close(x.mm, mm[train], "physical units", 1e-6)
                observed = np.c_[x.counts, x.raw[0]].astype(float)
                bulk = np.log1p(observed.sum(0)*(1e4/x.library.sum()))
            for m in METHODS:
                ids = a[g+"_"+m+"_patch"]
                states = a[g+"_"+m]
                s = row(stats, model=m, gsm=g)
                f = row(fractions, method=m, gsm=g)
                check(ids.shape == states.shape == train.shape and
                      np.array_equal(ids == -1, states == -1) and
                      np.all(np.isin(states, np.arange(-1, 6))), "invalid state labels")
                sizes = np.bincount(ids[ids >= 0])
                check(len(sizes) == int(s["patches"]) and sizes.min() >= 7, "patch size")
                i, j = edges.T
                use = (ids[i] == ids[j]) & (ids[i] >= 0)
                graph = sparse.csr_matrix((np.ones(use.sum()), (i[use], j[use])), shape=(len(ids),)*2)
                islands = connected_components(graph, directed=False, return_labels=False)
                check(islands == len(sizes)+(ids < 0).sum(), "disconnected patch")
                check((states[i[use]] == states[j[use]]).all(), "multiple states in one patch")
                close([np.mean(states == v) for v in range(-1, 6)],
                      [f["background"]]+[f[f"state{k}"] for k in range(1, 7)], "spot proportions")
                if refit:
                    profiles = []
                    for k in range(len(sizes)):
                        v = ids == k
                        profiles.append(np.log1p(observed[v].sum(0)*(1e4/x.library[v].sum()))-bulk)
                    data[m][g] = dict(detect=(observed > 0).mean(0), counts=sizes,
                                      profile=np.vstack(profiles), bulk=bulk, patch_ids=ids)
        if refit:
            folds = read(RESULT/"discovery_folds.json")
            with np.load(RESULT/"site_randomizations.npz", allow_pickle=False) as ns:
                for m in METHODS:
                    model = Discovery(sections, data[m], genes)
                    report = model.audit()
                    for g, v in report["fit"].assignments.items():
                        check(np.array_equal(v, a[g+"_"+m]), "refit section states")
                    close(report["auc_null"], ns[m+"_auc"], "refit all site randomizations")
                    for actual, held in zip(report["folds"], folds[m], strict=True):
                        check(actual["held_patient"] == held["held_patient"], "different left-out patient")
                        check(actual["weights"].keys() == held["weights"].keys(), "fold gene sets")
                        close([actual["weights"][g] for g in held["weights"]], list(held["weights"].values()),
                              "fold weights", 1e-8)
                    for name in ([m, "Pseudobulk"] if m == METHODS[0] else [m]):
                        if name == "Pseudobulk":
                            actual = model.signature(report["fit"], np.ones(len(model.keys), bool), bulk=True)[0]
                        else:
                            actual = report["weights"]
                        w = doc["signatures"][name]["weights"]
                        check(actual.keys() == w.keys(), "different markers on replay")
                        close([actual[k] for k in w], list(w.values()), "replayed signature", 1e-8)
    check(n_spots == 52846, "unexpected total")
    return n_spots


def km_consistency(directory=RESULT):
    """Recover at-risk totals and both log-rank tests from released step tables alone."""
    curves = records(directory/"km_curves.csv")
    metrics = records(directory/"logrank.csv")
    cohort_events = {}
    for test in metrics:
        key = {k: test[k] for k in ("cohort", "signature")}
        keep = [r for r in curves if all(r[k] == v for k, v in key.items())]
        for rule, groups in (("median", 2), ("tertile", 3)):
            t, e, labels = [], [], []
            for group in range(groups):
                part = [r for r in keep if r["split"] == rule and int(r["group"]) == group]
                times, status = [], []
                for r in part:
                    sequence = [1]*int(r["deaths"]) + [0]*int(r["censored"])
                    times.extend([float(r["time"])]*len(sequence))
                    status.extend(sequence)
                for s, r in zip(km_curve(times, status), part, strict=True):
                    close([s[k] for k in s], [r[k] for k in s], "KM step or risk set")
                if rule == "median":
                    check(len(times) == int(test["high_n" if group else "low_n"]), "median allocation")
                t.extend(times)
                e.extend(status)
                labels.extend([group]*len(times))
            check(len(e) == int(test["n"]) and sum(e) == int(test["deaths"]), "survival cohort")
            distribution = Counter(zip(t, e, strict=True))
            check(distribution == cohort_events.setdefault(key["cohort"], distribution),
                  "different survival rows between signatures")
            lr = logrank(t, e, labels)
            close([lr["p"], lr["chisq"]], [test[rule+"_p"], test[rule+"_chisq"]], "log-rank")
            if groups == 3:
                close([lr["trend_z"], lr["trend_p"]], [test["trend_z"], test["trend_p"]], "tertile trend")
    return len(metrics)


def families(rows, group, p, adjusted, *, exempt=lambda r: False):
    seen = set()
    for r in rows:
        if exempt(r) or not r[p]:
            check(r[adjusted] == "", "unexpected adjusted p")
        else:
            seen.add(tuple(r[k] for k in group))
    for g in seen:
        subset = [r for r in rows if not exempt(r) and r[p] and tuple(r[k] for k in group) == g]
        close([r[adjusted] for r in subset], holm([r[p] for r in subset]), "multiplicity")


def effects(directory=RESULT):
    fits = records(directory/"cox.csv")
    km = records(directory/"logrank.csv")
    auc = records(directory/"metastasis.csv")
    curves = records(directory/"roc.csv")
    paired = records(directory/"paired_discrimination.csv")
    checks = read(directory/"validation_checks.json")
    check(len(km)+len(checks["skipped"]) == 2*len(NAMES), "scores missing without explanation")
    check(len(paired) == len(km)+len(auc), "incomplete paired comparisons")
    for r in km:
        key = {k: r[k] for k in ("cohort", "signature")}
        cohort, name = r["cohort"], r["signature"]
        expected = {"univariate", "age_sex"}
        expected.update({"clinical", "clinical_site"} if cohort == "TARGET-OS" else {"huvos"})
        if name != "Proliferation":
            expected.add("proliferation")
        subset = [f for f in fits if all(f[k] == v for k, v in key.items())]
        check(set(s["model"] for s in subset) == expected and len(subset) == len(expected),
              "missing adjustment")
        univ = row(subset, model="univariate")
        check(univ["n"] == r["n"] and univ["deaths"] == r["deaths"], "Cox/KM units")
        for f in subset:
            if f["status"] != "ok":
                check(f["model"] != "univariate" and not f["p"], "unreported failure")
                continue
            b, se = float(f["beta"]), float(f["se"])
            close([f["hr"], f["lower"], f["upper"], f["wald_z"], f["p"]],
                  [np.exp(b), np.exp(b-norm.ppf(.975)*se), np.exp(b+norm.ppf(.975)*se),
                   b/se, 2*norm.sf(abs(b/se))], "Cox estimates")
            check(0 <= float(f["c_index"]) <= 1 and 0 <= float(f["fixed_c"]) <= 1, "concordance")
            check(int(f["deaths"]) <= int(univ["deaths"]) and int(f["n"]) <= int(univ["n"]), "Cox units")
        fixed = float(univ["fixed_c"])
        close(univ["c_index"], fixed if float(univ["beta"]) >= 0 else 1-fixed, "signed Harrell C")
        close(fixed, row(paired, **key, endpoint="Harrell_C")["fixed"], "paired C")
    for r in auc:
        parts = [s for s in curves if r["signature"] == s["signature"]]
        x = np.asarray([p["fpr"] for p in parts], float)
        y = np.asarray([p["tpr"] for p in parts], float)
        check(np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0), "ROC monotonicity")
        fixed = row(paired, cohort=r["cohort"], signature=r["signature"], endpoint="metastasis_AUC")
        close([np.trapezoid(y, x), float(r["mann_whitney_u"])/(int(r["cases"])*int(r["controls"])),
               fixed["fixed"]], [r["auc"]]*3, "ROC, U and paired AUC")
    for r in paired:
        check(int(r["resamples"]) == 2000 and int(r["informative"]) > 1980, "bootstrap size")
        p = row(paired, cohort=r["cohort"], endpoint=r["endpoint"], signature="Proliferation")
        close(r["minus_proliferation"], float(r["fixed"])-float(p["fixed"]), "proliferation difference")
        if r["gf_minus_score"]:
            gf = row(paired, cohort=r["cohort"], endpoint=r["endpoint"], signature="SMFVI_GF")
            close(r["gf_minus_score"], float(gf["fixed"])-float(r["fixed"]), "matched differences")
    families(fits, ("cohort", "model"), "p", "holm_p",
             exempt=lambda r: (r["cohort"], r["model"], r["signature"]) ==
             ("TARGET-OS", "univariate", "SMFVI_GF"))
    for k in ("median", "tertile", "trend"):
        families(km, ("cohort",), k+"_p", k+"_holm")
    families(auc, ("cohort",), "p", "holm_p")
    return len(fits)


def matched_controls(doc, directory=RESULT):
    cov = records(directory/"coverage.csv")
    summary = records(directory/"matched_null.csv")
    fits = records(directory/"cox.csv")
    auc = records(directory/"metastasis.csv")
    families(summary, ("cohort", "endpoint"), "empirical_p", "empirical_holm")
    count, endpoints = 0, 0
    with np.load(directory/"matched_controls.npz", allow_pickle=False) as f:
        for r in cov:
            cohort, name = r["cohort"], r["signature"]
            weights = doc["signatures"][name]["weights"]
            genes, bins, mean = [f[cohort+"__"+s] for s in ("universe", "bin", "mean")]
            check(list(genes) == sorted(set(genes)) and len(genes) == int(r["universe"]), "universe")
            ranks = np.argsort(np.argsort(mean, kind="stable"), kind="stable")
            check(np.array_equal(bins, ranks * RULES["expression_bins"] // len(genes)), "gene strata")
            available = coverage(weights, {"genes": genes})
            for k in ("matched", "locked", "mass", "minimum_arm"):
                close(available[k], r[k], "gene coverage")
            check(available["omitted"] == r["omitted"] and available["eligible"], "omitted genes")
            code = sha256(f"M6|{cohort}|{name}".encode()).hexdigest()[:16]
            check(r["seed_hex"] == code, "matched-set seed")
            idx = np.flatnonzero(np.isin(genes, list(weights)))
            draws = matched_draws(idx, bins, RULES["permutations"], np.random.default_rng(int(code, 16)))
            key = cohort+"__"+name+"__"
            check(np.array_equal(draws, f[key+"draws"]), "control index replay")
            check(sha256(draws.astype("<i4").tobytes()).hexdigest() == r["draw_sha256"], "control checksum")
            close(np.mean(bins[draws] == bins[idx]), r["fraction_exact_bin"], "expression match quality")
            count += len(draws)
            for field, endpoint in (("wald_z", "OS_Wald_z"), ("auc", "metastasis_AUC")):
                if field == "auc" and cohort != "GSE21257":
                    continue
                keys = dict(cohort=cohort, signature=name)
                observation = row(auc, **keys) if field == "auc" else row(fits, **keys, model="univariate")
                s = row(summary, **keys, endpoint=endpoint)
                close(s["observed"], observation[field], "observed null statistic", 2e-6)
                vals = empirical(float(s["observed"]), f[key+field], .5 if field == "auc" else 0.)
                close([s[k] for k in vals], list(vals.values()), "empirical control test")
                endpoints += 1
    check(len(summary) == endpoints, "matched controls missing")
    return count


def verify(*, refit=False, caches=False, original=True):
    doc = chronology()
    return dict(lock_sha256=doc["sha256"], fits=receipts(caches=caches, original=original),
                readout_runs=readout(),
                state_tests=signatures(doc), spots=atlas(doc, refit=refit), cox_models=effects(),
                survival_scores=km_consistency(), gene_sets=matched_controls(doc))
