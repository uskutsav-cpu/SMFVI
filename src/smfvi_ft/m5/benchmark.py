"""One frozen experiment, from masked release through evaluation.

The scorer is the only code path that reads hidden B values, and does so
only after inference. Local and official predictions are joined later by
their masked-input, design, panel and score receipts.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import asdict

import numpy as np

from .cohorts import HELD_OUT_FINE, MARKERS, WIDTHS
from .fit import EPOCHS, GF, MOSAIC, RIDGE, TSVD, canary, fit, inspect_design, response
from .mosaic import cache_path, checked_prediction, missing_view
from .panels import Panel, digest, publish
from .phase import SEEDS
from .scoring import score

DISPLAY = {"visiumhd_lung": ("VCAN",), "xenium_colorectal": ("MS4A1",),
           "xeniumMT_ovarian": ("MZB1",)}


def key(study, slide, fold, pitch_a, seed, width):
    return f"{study}_{slide}_f{fold}_a{int(pitch_a)}_s{seed}_m{width}"


def _store(obj, path):
    payload = json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
    tmp.replace(path)


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def _release(case, panel, raw_b):
    return publish(case.a, raw_b, panel, case.pitch_a, case.pitch_b, sections=case.sections)


def experiment(case, panel, seed, *, mosaic=None, replay=False, epochs=EPOCHS):
    x = _release(case, panel, case.b)
    design = inspect_design(x)
    record = dict(case.metadata(), seed=seed, width=len(panel.overlap), hidden=len(panel.hidden),
                  panel=asdict(panel), preflight=design.audit, design_sha256=design.fingerprint(),
                  allowed_sha256=x.fingerprint(), empty_b=int(np.sum(x.b_x.sum(1) == 0)))
    if mosaic is None:
        result = fit(design, response(x), seed, epochs=epochs)
        if replay:
            poison = _release(case, panel, case.b.poisoned(panel.hidden))
            record["canary"] = canary(x, poison, design, result, seed, epochs=epochs)
        predictions = result.values
        record.update(parameters=result.weights, epochs=epochs)
    else:
        payload = missing_view(x, design)
        values, official = checked_prediction(cache_path(mosaic, case.slide, seed), payload, seed)
        predictions = {MOSAIC: values}
        record["official"] = official
    record["predictions"] = {k: digest(v) for k, v in predictions.items()}
    # No propagation, size factor, parameter, selection or cutoff depends on
    # values below this line. Never attach the score matrix to Visible.
    rows = case.eval_rows if case.eval_rows is not None else slice(None)
    xy = x.b_xy[rows]
    depth = x.b_x[rows].sum(1)
    del x, design
    truth = case.b.read(panel.hidden)[rows]
    record["truth_sha256"] = digest(truth)
    block = 55. if case.study in ("cross", "whole") else (200. if case.study == "donor" else case.pitch_a)
    pred = {k: v[rows] for k, v in predictions.items()}
    by_method, z = score(truth, pred, xy, depth, case.pitch_b, block)
    record["scores"] = {method: dict(macro=summary, genes={k: v.tolist() for k, v in genes.items()})
                        for method, (summary, genes) in by_method.items()}
    want = ()
    if case.study == "coarsen" and case.pitch_a == 2 * case.pitch_b:
        want = MARKERS[case.slide]
    if (case.study == "cross" and case.slide in HELD_OUT_FINE and seed == SEEDS[0]
            and len(panel.overlap) == max(WIDTHS)):
        want = DISPLAY[case.slide]
    if want:
        record["maps"] = {}
        for gene in want:
            j = panel.hidden.index(gene)
            record["maps"][gene] = dict(xy=xy.tolist(), measured=z[:, j].tolist(),
                                        **{k: v[:, j].tolist() for k, v in pred.items()
                                           if k in (GF, RIDGE, TSVD, MOSAIC)})
    return record


def verify_design(case, panel, record, *, mosaic=None):
    """Replay the entire permitted input path without opening the B labels."""
    x = _release(case, panel, case.b)
    if x.fingerprint() != record["allowed_sha256"]:
        raise ValueError("Allowed measurements or panel changed")
    design = inspect_design(x)
    if design.fingerprint() != record["design_sha256"] or design.audit != record["preflight"]:
        raise ValueError("Preprocessing, graph or certificate changed")
    if mosaic is not None:
        pred, official = checked_prediction(cache_path(mosaic, case.slide, record["seed"]),
                                            missing_view(x, design), record["seed"])
        if digest(pred) != record["predictions"][MOSAIC] or official != record["official"]:
            raise ValueError("External masked-input fit changed")


def run_case(case, cache, *, mosaic=None, force=False, verify=False, refresh=False):
    """A checkpoint is atomic. Interrupted runs can resume at the next full fit."""
    out = cache / ("official" if mosaic else case.study)
    out.mkdir(parents=True, exist_ok=True)
    seeds = (SEEDS[case.fold],) if case.study == "coarsen" else SEEDS
    for seed in seeds:
        full = case.plan(seed)
        widths = WIDTHS if case.study == "cross" and mosaic is None else (len(full.overlap),)
        for width in widths:
            panel = Panel(full.overlap[:width], full.hidden)
            name = key(case.study, case.slide, case.fold, case.pitch_a, seed, width)
            dest = out / (name + ".json.gz")
            if dest.exists() and not force:
                cached = load(dest)
                try:
                    if verify or refresh:
                        verify_design(case, panel, cached, mosaic=mosaic)
                    elif cached["allowed_sha256"] != _release(case, panel, case.b).fingerprint():
                        raise ValueError("Changed input")
                    if mosaic is None and cached["epochs"] != EPOCHS:
                        raise ValueError("Changed epochs")
                except ValueError as e:
                    if not refresh:
                        raise ValueError(f"Stale checkpoint for {name}. Re-run with --refresh.") from e
                else:
                    continue
            replay = (mosaic is None and case.study != "whole" and width == len(full.overlap)
                      and (seed == SEEDS[0] or case.study == "coarsen"))
            record = experiment(case, panel, seed, mosaic=mosaic, replay=replay)
            _store(dict(record, run=name), dest)
            yield name
