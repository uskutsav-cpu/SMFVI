"""Strict assembly of M5 evidence. All inputs are completed, scored checkpoints."""
from __future__ import annotations

import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from ..m2 import data
from ..m2.protocol import PARAMS
from ..m2.protocol import digest as worker_digest
from .analysis import METRICS, aggregate, primary_tests
from .benchmark import DISPLAY, key, load
from .certificate import compatible_bound
from .cohorts import COARSEN, HELD_OUT_FINE, MARKERS, PAIRS, WIDTHS
from .fit import EPOCHS, GF, METHODS, MOSAIC, NO_GRAPH
from .mosaic import cache_path
from .panels import Panel, digest
from .phase import SEEDS

ROOT = Path(__file__).resolve().parents[3]
META = ("run", "study", "unit", "slide", "seed", "fold", "width")
DESIGN = ("source", "pitch_a", "pitch_b", "n_a", "n_b", "native_a", "native_b",
          "hidden", "empty_b", "coordinates_sha256", "design_sha256", "allowed_sha256", "truth_sha256")
JOIN = (*META, *DESIGN, "panel", "preflight")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def write_json(path, obj):
    if path.suffix == ".gz":
        plain = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
        path.write_bytes(gzip.compress(plain, compresslevel=7, mtime=0))
    else:
        path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_table(path, frame, digits=12):
    data = frame.to_csv(index=False, float_format=f"%.{digits}g").encode()
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=6, mtime=0)
    path.write_bytes(data)


def expected_runs():
    for slide in PAIRS:
        for seed in SEEDS:
            for width in WIDTHS:
                yield "cross", key("cross", slide, -1, 100, seed, width)
            if slide in HELD_OUT_FINE:
                yield "whole", key("whole", slide, -1, 100, seed, 256)
    for slide in COARSEN:
        for q in (2, 3, 4):
            for fold, seed in enumerate(SEEDS):
                yield "coarsen", key("coarsen", slide, fold, data.PITCH[slide] * q, seed, 128)
    sections = json.loads((data.PATIENT_DIR / "manifest.json").read_text())["sections"]
    for sec in sections:
        for seed in SEEDS:
            yield "donor", key("donor", sec["sample_accession"], -1, 100, seed, 350)


def verify_run(run, study, name):
    require(run["run"] == name and run["study"] == study, name)
    require(name == key(study, run["slide"], run["fold"], run["pitch_a"], run["seed"], run["width"]),
            "Mislabeled run " + name)
    require(run["epochs"] == EPOCHS and set(run["parameters"]) == {GF, NO_GRAPH}, name)
    require(set(run["scores"]) == set(run["predictions"]) == set(METHODS), "Methods " + name)
    panel = Panel(**run["panel"])
    require(len(panel.overlap) == run["width"] and len(panel.hidden) == run["hidden"], name)
    require(run["hidden"] == (151 if study == "donor" else 48), "Unexpected hidden width " + name)
    if study in ("cross", "whole"):
        require(PAIRS[run["slide"]] == run["source"], "Pair " + name)
        require(run["pitch_b"] == (16 if run["slide"].startswith("visiumhd_") else 12), name)
        require(run["n_b"] == 4096 if study == "cross" else run["n_b"] > 4096, name)
    needs = study != "whole" and (study == "coarsen" or (
        run["seed"] == SEEDS[0] and (study == "donor" or run["width"] == 256)))
    require(("canary" in run) == needs, "Wrong poisoned replay set " + name)
    if needs:
        check = run["canary"]
        require(check["max_abs_diff"] == 0. and all(check[k] == run[k] for k in (
            "allowed_sha256", "design_sha256", "parameters", "predictions")), "Canary " + name)


def collect_source(cache, run):
    # The regional and whole-section targets share exactly the same A.
    name = run["run"].replace("whole_", "cross_", 1)
    obj = load(cache / "source_audit" / (name + ".json.gz"))
    if run["study"] == "whole":
        cross = load(cache / "cross" / (name + ".json.gz"))
        require(all(run[k] == cross[k] for k in ("source", "n_a", "panel", "pitch_a", "parameters")),
                "Changed A-side fit " + name)
    else:
        cross = run
    require(obj["run"] == name and obj["hidden"] == run["panel"]["hidden"]
            and obj["design_sha256"] == cross["design_sha256"], "Source pairing " + name)
    check = run["preflight"]
    noise = np.asarray(obj["minimum_source_noise"])
    floor = np.asarray(obj["unconstrained"])
    require(np.isfinite(noise).all() and np.all(floor >= 0.) and np.all(noise >= floor - 1e-10), name)
    possible = noise <= check["noise"] + 1e-10
    least = compatible_bound(check, noise)
    values = dict(best_compatible_bound=float(least.min()),
                  n_compatible_at_any_noise=int(np.sum(least <= check["tolerance"])),
                  source_sha256=obj["source_sha256"], min_source_noise=float(noise.min()),
                  median_source_noise=float(np.median(noise)), n_source_feasible=int(possible.sum()),
                  n_operator_and_source=int(possible.sum()) if check["certified"] else 0)
    frame = pd.DataFrame(dict(run=run["run"], gene=obj["hidden"], unconstrained=floor,
                              minimum_source_noise=noise, source_feasible=possible,
                              least_compatible_bound=least,
                              operator_and_source=possible & check["certified"]))
    return values, frame


def _official_raw(path):
    with np.load(path, allow_pickle=False) as archive:
        x = archive["prediction"]
        receipt = json.loads(str(archive["record"]))
    require(receipt["prediction_sha256"] == worker_digest({"prediction": x}), f"Changed {path.name}")
    return x, receipt


def collect_official(cache, run, audit):
    name = run["run"]
    scored = load(cache / "official" / (name + ".json.gz"))
    require(all(scored[k] == run[k] for k in JOIN), "Unpaired comparator " + name)
    require(list(scored["scores"]) == [MOSAIC], name)
    blob = cache_path(cache / "spamosaic", run["slide"], run["seed"])
    pred, receipt = _official_raw(blob)
    require(scored["official"] == receipt and receipt["parameters"] == PARAMS[MOSAIC], name)
    require(receipt["seed"] == run["seed"] and receipt["torch_threads"] == [1, 1]
            and all(x in (1, None) for x in receipt["threads"].values()), "Worker configuration " + name)
    require(pred.shape == (run["n_b"], run["hidden"]) and np.isfinite(pred).all()
            and np.ptp(pred, axis=0).max() > 0 and digest(pred) == scored["predictions"][MOSAIC], name)
    info = receipt["official"]
    if not audit["runs"]:
        conf = json.loads((ROOT / "results/m2/installations.json").read_text())
        baseline = conf["checkouts"]["spamosaic"]
        require(info["git_sha"] == baseline["revision"] and info["upstream"] == baseline["origin"],
                "Different official checkout")
        wanted = {k: v for k, v in conf["original_runtime_sha256"].items() if k.startswith("spamosaic/")}
        require(info["source_and_runtime"] == wanted, "Different installation")
        require(info["adapter_sha256"] == sha256((ROOT / "src/smfvi_ft/m2/native.py").read_bytes()).hexdigest(),
                "Changed upstream adapter")
        audit.update(official=info, parameters=receipt["parameters"],
                     m2_annoy=conf["spamosaic_neighbors"], method=MOSAIC,
                     task="A has both views. B has only overlap PCs and physical coordinates.",
                     compatibility_files=sorted(k for k, v in wanted.items() if v[0] != v[1]),
                     python_notice_policy="Upstream deprecations recorded without modifying the fit.")
    require(info == audit["official"], "Runtime changed within benchmark " + name)
    item = {k: v for k, v in receipt.items() if k not in ("official", "parameters")}
    item.update(slide=run["slide"], n_a=run["n_a"], n_b=run["n_b"],
                allowed_sha256=run["allowed_sha256"], design_sha256=run["design_sha256"],
                truth_sha256=run["truth_sha256"], score_input_sha256=digest(pred))
    audit["runs"][name] = item
    if run["seed"] == SEEDS[0]:
        other, repeat = _official_raw(blob.parent / "poison" / blob.name)
        diff = float(np.max(np.abs(pred - other)))
        proof = {k: repeat[k] for k in ("input_sha256", "state_sha256", "prediction_sha256")}
        require(diff == 0. and all(v == receipt[k] for k, v in proof.items()), "Official canary " + name)
        audit["poison_replays"][name] = dict(max_abs_diff=diff, **proof)
    return scored


def add_map(maps, run, official):
    if "maps" not in run:
        return
    slide = run["slide"]
    required = MARKERS[slide] if run["study"] == "coarsen" else DISPLAY[slide]
    require(set(run["maps"]) == set(required), "Marker panel " + slide)
    for gene, raw in run["maps"].items():
        x = dict(raw)
        if official:
            ref = official["maps"][gene]
            require(all(x[k] == ref[k] for k in ("xy", "measured")), "Marker pair " + slide)
            x[MOSAIC] = ref[MOSAIC]
        n = len(x["xy"])
        require(n == run["n_b"] and all(len(values) == n for values in x.values()), slide)
        item = maps.setdefault(slide + "/" + gene, dict(
            study=run["study"], slide=slide, gene=gene, pitch_um=run["pitch_b"], width=run["width"],
            runs=[], fold=[], series={k: [] for k in x if k != "xy"}, xy=[]))
        item["fold"].extend([run["fold"]] * n)
        item["runs"].append(run["run"])
        item["xy"].extend(x["xy"])
        for method in item["series"]:
            item["series"][method].extend(x[method])


def score_frames(run, official):
    meta = {k: run[k] for k in META}
    meta["factor"] = int(run["pitch_a"] / run["pitch_b"]) if run["study"] == "coarsen" else 0
    genes = run["panel"]["hidden"]
    label = run["scores"][GF]
    common = {k: label["macro"][k] for k in ("n_scored", "n_eval")}
    design = dict(meta, **common, **{k: run[k] for k in DESIGN}, **run["preflight"])
    valid = np.asarray(label["genes"]["variable"], dtype=bool)
    require(len(valid) == len(genes) and valid.sum() == common["n_scored"] > 0, run["run"])
    evaluations, per_gene = [], []
    for record in (run, official) if official else (run,):
        for method, score in record["scores"].items():
            macro, values = score["macro"], score["genes"]
            require(all(macro[k] == v for k, v in common.items()), "Different denominator")
            require(np.array_equal(valid, values["variable"]), "Different valid genes")
            numbers = np.array([values[k] for k in METRICS])
            require(np.isfinite(numbers).all() and np.allclose(numbers[:, valid].mean(1),
                    [macro[k] for k in METRICS], rtol=1e-12, atol=1e-12), "Macro mismatch " + run["run"])
            weights = (record["official"]["state_sha256"] if method == MOSAIC
                       else record["parameters"].get(method, ""))
            evaluations.append(dict(meta, method=method, **macro,
                                    prediction_sha256=record["predictions"][method], weights_sha256=weights))
            per_gene.append(pd.DataFrame(dict(run=run["run"], method=method, gene=genes,
                                              variable=valid, **{k: values[k] for k in METRICS})))
    return design, evaluations, pd.concat(per_gene, ignore_index=True)


def check_panels(designs, panels):
    cross = designs[designs.study == "cross"]
    for _, group in cross.groupby(["slide", "seed"]):
        ordered = group.sort_values("width")
        full = panels[ordered.run.iloc[-1]]
        require(group.truth_sha256.nunique() == group.coordinates_sha256.nunique() == 1,
                "Unpaired overlap sweep")
        for row in ordered.itertuples():
            p = panels[row.run]
            require(p["overlap"] == full["overlap"][:row.width] and p["hidden"] == full["hidden"],
                    "Panel not nested " + row.run)
    donor = designs[designs.study == "donor"]
    held = dict(zip(donor.slide, donor.unit, strict=True))
    require(len(held) == 25 and len(set(held.values())) == 18, "Donor groups")
    for row in donor.itertuples():
        train = {slide for slide, label in held.items() if label != row.unit}
        require(set(row.source.split("+")) == train, "Donor overlap " + row.run)
        require(panels[row.run] == panels[donor.run.iloc[0]], "Donor control panel")


def physical_checks(cache, frame):
    out = {}
    for row in frame[(frame.method == GF) & frame.replay].itertuples():
        name = f"{row.seed}_{row.pitch}_{row.depth}_{row.condition}_{row.overlap}"
        record = load(cache / "physical" / (name + ".json.gz"))
        proof = record["canary"]
        require(row.max_abs_diff == proof["max_abs_diff"] == 0.
                and proof["design_sha256"] == row.design_sha256
                and proof["predictions"] == record["predictions"]
                and proof["parameters"] == record["parameters"], "Physical canary " + name)
        out[name] = proof
    require(len(out) == 16, "Missing physical replay")
    return out


def assemble(cache, output):
    designs, evaluations, by_gene, noise = [], [], [], []
    maps, panels, checks = {}, {}, {}
    audit = dict(runs={}, poison_replays={})
    for study, name in expected_runs():
        run = load(cache / study / (name + ".json.gz"))
        verify_run(run, study, name)
        official = None
        if study == "cross" and run["width"] == 256:
            official = collect_official(cache, run, audit)
        info, subtable = collect_source(cache, run)
        noise.append(subtable)
        design, rows, frame = score_frames(run, official)
        designs.append(dict(design, **info))
        evaluations.extend(rows)
        by_gene.append(frame)
        panels[name] = run["panel"]
        add_map(maps, run, official)
        if "canary" in run:
            checks[name] = run["canary"]
    require(len(checks) == 85 and len(maps) == 8, "Incomplete canaries or maps")
    require(len(audit["runs"]) == 75 and len(audit["poison_replays"]) == 15, "Official schedule")
    audit.update(fits=len(audit["runs"]), additional_poison_replays=len(audit["poison_replays"]))
    for item in maps.values():
        pts = item["xy"]
        require(len(pts) == len({tuple(xy) for xy in pts}), "Repeated spatial query")
    df, scores = pd.DataFrame(designs), pd.DataFrame(evaluations)
    require(len(df) == len(panels) == 560 and len(scores) == 3995, "Incomplete schedule")
    check_panels(df, panels)
    assays, units, summary = aggregate(scores)
    tests = primary_tests(units)
    physical = pd.read_csv(output / "physical_sweep.csv.gz")
    phys_checks = physical_checks(cache, physical)
    write_json(output / "canaries.json", dict(real=checks, physical=phys_checks))
    write_json(output / "baseline_provenance_audit.json", audit)
    write_json(output / "panels.json.gz", panels)
    write_json(output / "marker_maps.json.gz", maps)
    write_table(output / "designs.csv", df)
    write_table(output / "scores.csv.gz", scores)
    write_table(output / "gene_scores.csv.gz", pd.concat(by_gene, ignore_index=True), 9)
    write_table(output / "source_noise.csv.gz", pd.concat(noise, ignore_index=True))
    write_table(output / "assays.csv", assays)
    write_table(output / "units.csv", units)
    write_table(output / "summary.csv", summary)
    write_table(output / "paired_tests.csv", tests)
    return df, scores, summary, tests
