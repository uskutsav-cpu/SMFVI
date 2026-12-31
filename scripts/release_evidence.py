#!/usr/bin/env python3
"""Build the small submission evidence ledger without rerunning or altering past analyses.

Usage: python scripts/release_evidence.py [--check]
Only Python's standard library is required. The frozen inputs are read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUTPUT = RES / "release_evidence.json"


def summarize(rows):
    raw = [float(r["delta_id_rmse"]) for r in rows]
    projected = [float(r["rescued_delta_id_rmse"]) for r in rows]
    budgets = [float(r["eps_budget"]) for r in rows]
    return {
        "rows": len(rows),
        "raw_mean": mean(raw),
        "projected_mean": mean(projected),
        "projected_max": max(projected),
        "projected_larger": sum(y > x for x, y in zip(raw, projected, strict=True)),
        "within_budget": sum(y <= b for y, b in zip(projected, budgets, strict=True)),
    }


def ledger():
    hashes = {}

    def source(name):
        p = RES / name
        hashes[name] = sha256(p.read_bytes()).hexdigest()
        return p

    def table(name):
        with source(name).open(newline="") as f:
            return list(csv.DictReader(f))

    models = {r["model_id"] for r in table("m3/m3_official_provenance_table.csv")}
    trials = table("m3/m3_blackbox_delta_id_all_runs.csv")
    external = [r for r in trials if r["model"] in models]
    pooled = [r for r in trials if r["model"] not in ("SMFVI_GF", "Original_SMFVI")]
    nuisance = [r for r in pooled if r["model"] not in models]
    if {r["model"] for r in nuisance} != {"Nuisance_SMFVI_DoubleZero"}:
        raise ValueError("The pooled set has changed")
    if any(float(r["eps_budget"]) != 0.015 for r in trials):
        raise ValueError("Unexpected stability budget")
    ground = table("m3/m3_cohort4_groundtruth_gauge_all_runs.csv")
    regimes = {}
    for name in sorted({r["dgp_regime"] for r in ground}):
        eligible = [
            r for r in ground if r["dgp_regime"] == name and r["model"] in models
        ]
        regimes[name] = {
            "n": len(eligible),
            "bio_before": mean(float(r["bio_rmse_raw"]) for r in eligible),
            "bio_after": mean(float(r["bio_rmse_rescued"]) for r in eligible),
        }
    m3 = {
        "budget": 0.015,
        "all_rows": len(trials),
        "original_pool": summarize(pooled),
        "official": summarize(external),
        "local_nuisance": summarize(nuisance),
        "by_model": {
            m: summarize([r for r in external if r["model"] == m])
            for m in sorted(models)
        },
        "synthetic_official": regimes,
    }
    groups = json.loads(source("m5b_registered_superres_stats.json").read_text())[
        "groups"
    ]
    pooled_groups = [g for g in groups if g["width"] == 0 and g["tissue"] != "all"]
    contrasts = [
        p for g in pooled_groups for p in g["paired"] if p["endpoint"] == "spatial_r"
    ]
    rows = []
    for g in pooled_groups:
        scores = {k: v["spatial_r"] for k, v in g["models"].items()}
        rows.append(
            {
                "tissue": g["tissue"],
                "factor": g["factor"],
                "scores": scores,
                "gf_minus_original": scores["SMFVI_GF_SuperRes"]
                - scores["Original_SMFVI"],
                "gf_minus_ridge": scores["SMFVI_GF_SuperRes"] - scores["Panel_Ridge"],
            }
        )
    comparison = table("m5b_registered_vs_unregistered_certificate.csv")
    total = [
        r
        for r in comparison
        if r["study"] == "M5b_registered"
        and r["tissue"] == "all"
        and r["certificate_panel"] == "40/80"
    ]
    transfer = dict(
        pooled_rows=rows,
        contrasts=len(contrasts),
        holm_family_size=3,
        raw_p=sorted({r["p_wilcoxon"] for r in contrasts}),
        adjusted_p=sorted({r["p_holm"] for r in contrasts}),
        **{
            k: sum(int(r[k]) for r in total)
            for k in (
                "designs",
                "operator_pass",
                "gene_designs",
                "source_feasible",
                "certified",
            )
        },
    )

    def select(row, *names):
        return {key: float(row[key]) for key in names}

    def gf_row(name):
        return next(r for r in table("m6/" + name) if r["method"] == "SMFVI_GF")

    clinical = {
        "discovery": select(
            gf_row("site_tests.csv"),
            "n_patients",
            "site_units",
            "lopo_auc",
            "lopo_holm",
            "maxT_p",
        ),
        "sensitivity": select(
            gf_row("graph_sensitivity.csv"),
            "tiny_degree",
            "different_sections",
            "state_ari",
            "shared_same_sign",
            "prior_lopo_auc",
            "prior_lopo_p",
        ),
        "survival": {
            r["cohort"]: select(r, "n", "deaths", "hr", "lower", "upper", "p")
            for r in table("m6/cox.csv")
            if r["signature"] == "SMFVI_GF" and r["model"] == "univariate"
        },
        "metastasis": {
            r["signature"]: select(
                r, "cases", "controls", "auc", "lower", "upper", "p", "holm_p"
            )
            for r in table("m6/metastasis.csv")
            if r["signature"] in ("SMFVI_GF", "Proliferation")
        },
    }
    return {"input_sha256": hashes, "m3": m3, "m5b": transfer, "m6": clinical}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = json.dumps(ledger(), allow_nan=False, indent=2) + "\n"
    if args.check:
        if OUTPUT.read_text() != result:
            raise SystemExit("Evidence ledger changed")
    else:
        OUTPUT.write_text(result)
    print(OUTPUT.relative_to(ROOT))
