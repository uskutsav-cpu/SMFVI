"""Paired, fold-level inference and the exact M5 operator/source contrast."""
from __future__ import annotations

import csv
import gzip
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from ..m2.cache import file_sha
from ..m5.analysis import BOOT_SEED, BOOTSTRAPS, holm, resample_indices
from ..m5.design import REGULARIZE, SCENARIO
from ..m5.fit import GF as OLD_GF
from ..m5.fit import MOSAIC
from ..m5.fit import RIDGE as OLD_RIDGE
from .data import FACTORS, MARKERS, ROOT, SEEDS, TISSUES, TOTAL, WIDTHS
from .fit import EPOCHS, GF, MODELS, RIDGE
from .scoring import ENDPOINTS, LANDMARKS

RUNS = "m5b_registered_superres_runs.csv"
STATS = "m5b_registered_superres_stats.json"
CONTRAST = "m5b_registered_vs_unregistered_certificate.csv"
M5 = ROOT / "results/m5"


def read_json(path):
    return json.loads(gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes())


def signed_rank(delta):
    """Exact two-sided Wilcoxon, average tied ranks and remove exact zeros."""
    d = np.asarray(delta, dtype=float)
    if d.ndim != 1 or not 0 < len(d) <= 5 or not np.isfinite(d).all():
        raise ValueError("Expected one difference per tissue or spatial fold")
    d = d[d != 0]
    if not len(d):
        return 0., 1.
    ranks = rankdata(np.abs(d))
    statistic = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    signs = np.array(list(product((-1, 1), repeat=len(d))))
    p = np.mean(np.abs(signs @ ranks) >= abs(np.sign(d) @ ranks))
    return float(statistic), float(p)


def paired(t, metrics, unit):
    """Equal-weight folds per tissue. Seeds and widths are repeated measurements."""
    by_unit = t.groupby([unit, "model"], sort=True)[metrics].mean()
    n = 5 if unit == "fold" else len(TISSUES)
    draws = resample_indices(n)
    rows = []
    for m in metrics:
        mat = by_unit[m].unstack("model")
        if len(mat) != n or set(mat.columns) != set(MODELS) or not np.isfinite(mat.to_numpy()).all():
            raise ValueError("Missing paired model or unit")
        comparisons = []
        for baseline in MODELS[:-1]:
            diff = (mat[GF] - mat[baseline]).to_numpy()
            lo, hi = np.quantile(diff[draws].mean(1), [.025, .975])
            w, p = signed_rank(diff)
            comparisons.append(dict(endpoint=m, baseline=baseline, n_pairs=n,
                                    difference=float(diff.mean()), ci_low=float(lo), ci_high=float(hi),
                                    wilcoxon_w=w, p_wilcoxon=p))
        adjusted = holm([c["p_wilcoxon"] for c in comparisons])
        for row, p in zip(comparisons, adjusted, strict=True):
            rows.append(dict(row, p_holm=float(p)))
    return rows


def summarize(t, tissue, factor, width):
    unit = "tissue" if tissue == "all" else "fold"
    t = t.copy()
    markers = MARKERS.get(tissue, ())
    for gene in markers:
        t["marker_" + gene] = [json.loads(v)[gene] for v in t.marker_r]
    metrics = [*ENDPOINTS, *("marker_" + g for g in markers)]
    means = t.groupby("model")[metrics].mean()
    models = {}
    for model in MODELS:
        row = means.loc[model]
        models[model] = {m: float(row[m]) for m in ENDPOINTS}
        models[model]["marker_r"] = {g: float(row["marker_" + g]) for g in markers}
    return dict(tissue=tissue, factor=factor, width=width, p_ov=width / TOTAL if width else "both",
                designs=int(t.run.nunique()), unit=unit, models=models, paired=paired(t, metrics, unit))


def _bounds(audit, sources):
    """Keep operator counts and gene-design denominators separate in every row."""
    n, g = len(audit), len(sources)
    hits = int(sources.operator_and_source.sum())
    bound = sources.run.map(audit.set_index("run").error_bound)
    if bound.isna().any() or not (sources.inverse_rmse > 0).all():
        raise ValueError("Invalid or missing M5 inverse diagnostics")
    return dict(designs=n, identifiable=int(audit.identifiable.sum()),
                operator_pass=int(audit.certified.sum()), operator_fraction=float(audit.certified.mean()),
                fine_operator_pass=int(audit.fine_certified.sum()), gene_designs=g,
                source_feasible=int(sources.source_feasible.sum()), certified=hits,
                certified_fraction=hits / g, median_bound=float(audit.error_bound.median()),
                median_fine_bound=float(audit.fine_bound.median()),
                median_inverse_rmse=float(sources.inverse_rmse.median()),
                median_bound_over_rmse=float((bound / sources.inverse_rmse).median()),
                inverse_within_tolerance=int((sources.inverse_rmse <= SCENARIO["tolerance"]).sum()),
                min_source_noise=float(sources.minimum_source_noise.min()),
                median_source_noise=float(sources.minimum_source_noise.median()),
                min_compatible_bound=float(sources.least_compatible_bound.min()),
                median_compatible_bound=float(sources.least_compatible_bound.median()),
                compatible_at_any_noise=int((sources.least_compatible_bound <= SCENARIO["tolerance"]).sum()))


def historical():
    """Read the unchanged unregistered release, retaining its specimen weights."""
    d = pd.read_csv(M5 / "designs.csv")
    d = d[d.study == "cross"]
    s = pd.read_csv(M5 / "source_noise.csv.gz")
    s = s[s.run.isin(d.run)]
    scores = pd.read_csv(M5 / "gene_scores.csv.gz", usecols=("run", "gene", "method", "rmse_z", "variable"))
    inverse = scores[(scores.method == "Certified_design_TSVD") & scores.variable]
    s = s.merge(inverse[["run", "gene", "rmse_z"]], on=["run", "gene"], validate="1:1")
    s = s.rename(columns={"rmse_z": "inverse_rmse"})
    rows = pd.read_csv(M5 / "summary.csv")
    t = rows[(rows.study == "cross") & (rows.width == 256)].set_index("method")
    if (len(d) != 375 or len(s) != 18000 or s.operator_and_source.any()
            or not all((d[k] == v).all() for k, v in SCENARIO.items())):
        raise ValueError("Unexpected M5 release or certificate budgets")
    return d, s, {m: float(t.at[m, "r"]) for m in (OLD_GF, OLD_RIDGE, MOSAIC)}


def contrast(plans, groups, records):
    d, s, old = historical()
    rows = []
    for panel, table in (("16/32/64/128/256", d), ("256", d[d.width == 256])):
        rows.append(dict(study="M5_unregistered", tissue="six specimens", factor="unregistered",
                         certificate_panel=panel, accuracy_panel="256", gf_r=old[OLD_GF],
                         ridge_r=old[OLD_RIDGE], gf_minus_ridge=old[OLD_GF] - old[OLD_RIDGE],
                         **_bounds(table, s[s.run.isin(table.run)])))
    designs, sources = [], []
    for key, plan in plans.items():
        c = plan["preflight"]["certificate"]
        fields = ("certified", "fine_certified", "identifiable", "error_bound", "fine_bound")
        if (not all(c[k] == v for k, v in SCENARIO.items()) or c["rcond"] != REGULARIZE
                or len(c["source_check"]) != TOTAL - plan["width"]):
            raise ValueError("Changed M5 assumptions or missing A labels")
        designs.append(dict(run=key, **{k: c[k] for k in fields}, tissue=plan["tissue"],
                            factor=plan["factor"], width=plan["width"]))
        inv = records[key]["evidence"]["inverse_rmse"]
        for gene, rmse in zip(c["hidden_genes"], inv, strict=True):
            entry = c["source_check"][gene]
            sources.append(dict(run=key, inverse_rmse=rmse, minimum_source_noise=entry["minimum_noise"],
                                least_compatible_bound=entry["least_compatible_bound"],
                                source_feasible=entry["feasible"],
                                operator_and_source=entry["operator_and_source"]))
    d, s = pd.DataFrame(designs), pd.DataFrame(sources)
    for group in groups:
        tissue, factor, width = (group[k] for k in ("tissue", "factor", "width"))
        table = d[d.factor == factor]
        if tissue != "all":
            table = table[table.tissue == tissue]
        if width:
            table = table[table.width == width]
        m = group["models"]
        gf, ridge = m[GF]["spatial_r"], m[RIDGE]["spatial_r"]
        visible = str(width) if width else "40/80"
        rows.append(dict(study="M5b_registered", tissue=tissue, factor=factor,
                         certificate_panel=visible, accuracy_panel=visible, gf_r=gf, ridge_r=ridge,
                         gf_minus_ridge=gf - ridge, **_bounds(table, s[s.run.isin(table.run)])))
    return rows, old


def analyze(out: Path):
    t = pd.read_csv(out / RUNS, float_precision="round_trip")
    plans = read_json(out / "m5b/pretraining.json.gz")
    keys = ["tissue", "factor", "width", "fold", "seed", "model"]
    required = set(product(TISSUES, FACTORS, WIDTHS, range(5), SEEDS, MODELS))
    if (len(t) != len(required) or set(t[keys].itertuples(index=False, name=None)) != required
            or set(plans) != set(t.run) or len(plans) != len(required) // len(MODELS)
            or t.isna().any().any() or not np.isfinite(t.select_dtypes("number")).all().all()
            or not t.max_abs_diff.eq(0).all() or not t.n_landmarks.eq(LANDMARKS).all()):
        raise ValueError("Incomplete, non-finite or non-invariant study")
    groups = []
    for tissue, q, width in product((*TISSUES, "all"), FACTORS, (*WIDTHS, 0)):
        df = t[t.factor == q]
        if tissue != "all":
            df = df[df.tissue == tissue]
        if width:
            df = df[df.width == width]
        groups.append(summarize(df, tissue, q, width))
    # A second, study-wide family is provided for the 36 primary cell contrasts.
    primary = [test for g in groups if g["tissue"] != "all" and g["width"]
               for test in g["paired"] if test["endpoint"] == "spatial_r"]
    for test, p in zip(primary, holm([r["p_wilcoxon"] for r in primary]), strict=True):
        test["p_holm_36"] = float(p)
    certificate, old = contrast(plans, groups, read_json(out / "m5b/evidence.json.gz"))
    paths = [RUNS, "m5b/pretraining.json.gz", "m5b/evidence.json.gz", "m5b/marker_maps.npz"]
    stats = dict(
        designs=len(plans), evaluations=len(t), max_abs_diff=float(t.max_abs_diff.max()),
        seeds=list(SEEDS), epochs=EPOCHS, markers=MARKERS, total_genes=TOTAL, overlap_widths=WIDTHS,
        models=MODELS, landmarks=LANDMARKS, unregistered_r_at_256=old,
        m5_scenario=dict(SCENARIO, rcond=REGULARIZE), bootstrap_draws=BOOTSTRAPS, bootstrap_seed=BOOT_SEED,
        difference="SMFVI_GF_SuperRes minus comparator in the displayed units",
        pairing="Average seeds and, for both widths, panels inside each fold. Pool tissues as three units.",
        multiplicity="Three two-sided exact signed-rank contrasts per endpoint and group. Also 36 cell r tests.",
        libraries={k: version(k) for k in ("numpy", "scipy", "torch", "ripser", "persim", "pandas")},
        sha256={p: file_sha(out / p) for p in paths}, groups=groups)
    return stats, certificate


def publish(out):
    stats, table = analyze(out)
    with (out / CONTRAST).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    (out / STATS).write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
