"""Fixed analysis specifications, shared by all eligible signatures and cohorts."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from sklearn.metrics import roc_curve

from .common import CACHE, ROOT, RESULT, check, dump, table, records
from .lock import NAMES, read_lock
from .scoring import coverage, panel_matrix, score, empirical
from .states import holm
from .survival import (auc_batch, c_index, cox_batch, km_curve, logrank, metastasis,
                       paired_discrimination, strata)

COX_COLUMNS = ("beta", "se", "hr", "lower", "upper", "wald_z", "p", "c_index", "fixed_c",
               "ph_score_p", "ph_global_p")
COVARIATES = ("age10", "male", "metastatic_dx", "axial", "huvos_good")


@dataclass
class Cohort:
    name: str
    identifiers: list
    symbols: list
    expression: np.ndarray
    months: np.ndarray
    deaths: np.ndarray
    covariates: dict
    case: np.ndarray | None = None

    def validate(self):
        n = len(self.identifiers)
        check(len(set(self.identifiers)) == n and len(set(self.symbols)) == len(self.symbols), "duplicates")
        check(self.expression.shape == (len(self.symbols), n), "wrong sample axis")
        check(self.months.shape == self.deaths.shape == (n,), "survival input")
        check(all(k in COVARIATES and v.shape == (n,) for k, v in self.covariates.items()), "covariates")
        for k, raw in self.covariates.items():
            known = raw[np.isfinite(raw)]
            check(not np.isinf(raw).any(), "infinite covariate")
            check((known >= 0).all() if k == "age10" else np.isin(known, (0., 1.)).all(),
                  "invalid recorded age or binary covariate")
        check(self.name in ("TARGET-OS", "GSE21257"), "unknown clinical cohort")
        use = np.isfinite(self.months) & (self.months >= 0) & np.isin(self.deaths, [0., 1.])
        if self.name == "TARGET-OS":
            check(use.sum() >= 80 and self.case is None, "insufficient matched TARGET-OS patients")
            check(use.all(), "subset TARGET-OS to matched patients with known survival before scoring")
        else:
            check(n == 53 and self.case is not None and self.case.shape == (n,) and
                  set(self.case) == {0, 1}, "incomplete GEO metastasis cohort")
        return use


def adjust(rows, group, p="p", exempt=lambda r: False):
    groups = defaultdict(list)
    for r in rows:
        r[p.replace("_p", "") + "_holm" if p != "p" else "holm_p"] = None
        if not exempt(r) and r[p] is not None:
            groups[group(r)].append(r)
    for subset in groups.values():
        adj = holm([v[p] for v in subset])
        for d, q in zip(subset, adj, strict=True):
            d[p.replace("_p", "") + "_holm" if p != "p" else "holm_p"] = float(q)


def r_fits(rows, directory):
    files = [directory / name for name in ("models.csv", "cox.csv", "km_check.csv")]
    table(files[0], rows)
    r = subprocess.run(["Rscript", "--vanilla", str(ROOT/"scripts/m6_cox.R"), *files],
                       check=True, text=True, stdout=subprocess.PIPE)
    results = records(files[1])
    for row in results:
        for k in COX_COLUMNS:
            row[k] = float(row[k]) if row[k] != "" else None
        row["n"], row["deaths"] = int(row["n"]), int(row["deaths"])
    return results, records(files[2]), r.stdout.strip()


def evaluate_clinical(doc, cohorts, *, directory=None, staging=None):
    """Only the entry script loads real inputs, after verifying the committed lock."""
    check(doc == read_lock(), "evaluation requires the unmodified discovery lock")
    output = Path(directory or RESULT)
    local = Path(staging or CACHE/"clinical")
    local.mkdir(exist_ok=True, parents=True)
    output.mkdir(exist_ok=True, parents=True)
    panel = json.loads((RESULT / "gene_panels.json").read_text())
    allowed = panel["view_A"] + panel["view_B"]
    models, km, curves, metastases, roc, controls, matches, missing = ([] for _ in range(8))
    arrays, crosschecks, comparisons = {}, {}, []
    check([c.name for c in cohorts] == ["TARGET-OS", "GSE21257"], "cohort order")
    for cohort in cohorts:
        name = cohort.name
        use = cohort.validate()
        time, event = cohort.months[use], cohort.deaths[use].astype(int)
        x = panel_matrix(cohort.symbols, cohort.expression, allowed)
        arrays[name + "__universe"] = x["genes"]
        arrays[name + "__mean"] = x["average"]
        arrays[name + "__bin"] = x["bins"]
        scores, nulls = {}, {}
        for signature in NAMES:
            key = name + "__" + signature
            weights = doc["signatures"][signature]["weights"]
            info = coverage(weights, x)
            if not info["eligible"]:
                missing.append(dict(cohort=name, signature=signature, **info))
                continue
            observed, random, info, draws = score(x, weights, name, signature)
            scores[signature], nulls[signature] = observed, random
            matches.append(dict(cohort=name, signature=signature, universe=len(x["genes"]), **info))
            arrays[key + "__draws"] = draws.astype(np.uint16)
        check("Proliferation" in scores, "proliferation control unavailable")
        paired = paired_discrimination({k: v[use] for k, v in scores.items()}, time=time, event=event,
                                       seed=6011 if name == "TARGET-OS" else 6012)
        comparisons.extend(dict(cohort=name, endpoint="Harrell_C", signature=k, **row)
                           for k, row in paired.items())
        if cohort.case is not None:
            paired = paired_discrimination(scores, seed=6013, case=cohort.case)
            comparisons.extend(dict(cohort=name, endpoint="metastasis_AUC", signature=k, **row)
                               for k, row in paired.items())
        for signature, full in scores.items():
            ident = dict(cohort=name, signature=signature)
            key = name + "__" + signature
            observed = full[use]
            perm = nulls[signature]
            mask = np.flatnonzero(use)
            for j, i in enumerate(mask):
                clinical = {}
                for cov in COVARIATES:
                    v = cohort.covariates[cov][i] if cov in cohort.covariates else np.nan
                    clinical[cov] = float(v) if np.isfinite(v) else None
                models.append(dict(**ident, time=time[j], event=event[j], score=observed[j],
                                   proliferation=scores["Proliferation"][i], **clinical))

            beta, se, z = cox_batch(time, event, np.vstack([observed, perm[:, use]]))
            check(np.isfinite(z[0]), "univariate Cox not estimable")
            crosschecks[(name, signature)] = [beta[0], se[0], z[0], c_index(time, event, observed),
                                              c_index(time, event, beta[0]*observed)]
            arrays[key + "__wald_z"] = z[1:]
            controls.append(dict(**ident, endpoint="OS_Wald_z", **empirical(z[0], z[1:])))

            half, third, cuts = strata(observed)
            median_test, tertile = logrank(time, event, half), logrank(time, event, third)
            km.append(dict(**ident, n=len(time), deaths=int(event.sum()), median=cuts[1],
                           low_n=int((half == 0).sum()), high_n=int(half.sum()),
                           median_chisq=median_test["chisq"], median_p=median_test["p"],
                           third1=cuts[0], third2=cuts[2], tertile_chisq=tertile["chisq"],
                           tertile_p=tertile["p"], trend_z=tertile["trend_z"], trend_p=tertile["trend_p"]))
            for rule, group in (("median", half), ("tertile", third)):
                for g in np.unique(group):
                    sel = group == g
                    for step in km_curve(time[sel], event[sel]):
                        curves.append(dict(**ident, split=rule, group=int(g), **step))
            if cohort.case is not None:
                case = cohort.case
                met = metastasis(case, full)
                metastases.append(dict(**ident, **met))
                fpr, tpr, _ = roc_curve(case, full, drop_intermediate=False)
                roc.extend(dict(**ident, fpr=a, tpr=b) for a, b in zip(fpr, tpr, strict=True))
                auc = auc_batch(case, perm)
                arrays[key + "__auc"] = auc
                controls.append(dict(**ident, endpoint="metastasis_AUC", **empirical(met["auc"], auc, .5)))

    fits, checks, version = r_fits(models, local)
    by_key = {(r["cohort"], r["signature"]): r for r in checks}
    check(len(km) == len(checks) == len(crosschecks), "independent check count")
    discrepancies = []
    for r in km:
        other = by_key[(r["cohort"], r["signature"])]
        for k in ("median_p", "tertile_p", "trend_p"):
            discrepancies.append(abs(float(other[k])-r[k]))
    for r in fits:
        if r["model"] != "univariate":
            continue
        check(r["status"] == "ok", "primary R fit failed")
        vals = [r[k] for k in ["beta", "se", "wald_z", "fixed_c", "c_index"]]
        dif = np.abs(np.asarray(vals) - crosschecks[(r["cohort"], r["signature"])])
        discrepancies.extend(dif.tolist())
    check(max(discrepancies) < 2e-6, "R and Python disagree")
    adjust(fits, lambda r: (r["cohort"], r["model"]),
           exempt=lambda r: r["cohort"] == "TARGET-OS" and r["model"] == "univariate"
           and r["signature"] == "SMFVI_GF")
    for p in ("median_p", "tertile_p", "trend_p"):
        adjust(km, lambda r: r["cohort"], p)
    adjust(metastases, lambda r: r["cohort"])
    adjust(controls, lambda r: (r["cohort"], r["endpoint"]), "empirical_p")
    for label, rows in (("cox", fits), ("logrank", km), ("km_curves", curves),
                        ("metastasis", metastases), ("roc", roc), ("matched_null", controls),
                        ("coverage", matches), ("paired_discrimination", comparisons)):
        table(output/(label+".csv"), rows)
    dump(output/"validation_checks.json", dict(lock_sha256=doc["sha256"], software=version,
         univariate_crosschecks=len(crosschecks), comparisons=len(discrepancies),
         max_absolute_error=float(max(discrepancies)), skipped=missing,
         nonestimable=[r for r in fits if r["status"] != "ok" or r["ph_status"] != "ok"]))
    np.savez_compressed(output/"matched_controls.npz", **arrays)
