#!/usr/bin/env python3
"""Publication Figure 9 from released estimates, matched tissue coordinates and KM steps."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from datetime import datetime
import json
import math

import numpy as np

from m6_vector import Art, COLORS, GRID, HIGH, INK, LOW, MUTED, PALE, TEAL, TEXT, WHITE
from smfvi_ft.m6.common import COMPACT, METHODS, PROVENANCE, RESULT, ROOT, check, records, sha, LOCK
from smfvi_ft.m6.lock import NAMES, read_lock
from smfvi_ft.m6.spatial_data import coords_mm

STEM = ROOT / "results/figures/fig9_m6_osteosarcoma"
GF = "SMFVI_GF"
COHORTS = ("TARGET-OS", "GSE21257")
LABEL = {GF: "SMFVI-GF", "Pseudobulk": "Pseudobulk", "Proliferation": "Proliferation"}
ORDER = (*METHODS, "Pseudobulk", "Proliferation")


def probability(p):
    p = float(p)
    return f"{p:.3f}" if p >= .001 else f"{p:.1e}"


def select(rows, **where):
    selected = [r for r in rows if all(r[k] == v for k, v in where.items())]
    check(len(selected) == 1, f"ambiguous figure selection {where}")
    return selected[0]


def span(left, right, start, end):
    return lambda x: left + (right-left) * (float(x)-start)/(end-start)


def tissue(a, base, stem):
    a.panel(13, 42, "a", "All four matched tissue pairs", 211)
    p_area = probability(select(base["site_tests"], method=GF)["maxT_p"])
    a.panel(236, 42, "b", f"State occupancy by site   /   MaxT P = {p_area}", 270)
    a.text(13, 54, "SMFVI-GF   /   common physical scale", 6.8, MUTED)
    a.dot(240, 52, 2.35, LOW)
    a.text(246, 54, "Primary (8 patients)", 6.8)
    a.dot(329, 52, 2.35, HIGH)
    a.text(335, 54, "Lung (10 patients)", 6.8)
    a.text(505, 54, "Δ (pp)", 6.7, MUTED, True, "end")
    states = [r for r in base["state_contrasts"] if r["method"] == GF]
    focus = max(range(6), key=lambda j: abs(float(states[j]["difference"])))
    groups = {}
    for r in records(RESULT/"sections.csv"):
        if int(r["primary_contrast"]):
            groups.setdefault(r["patient_id"], {})[r["lesion_site"]] = r["gsm"]
    donors = sorted(k for k, v in groups.items() if len(v) == 2)
    check(len(donors) == 4, "expected four paired patients")
    tissue_data = {}
    with np.load(stem, allow_pickle=False) as atlas:
        for p in donors:
            for site in ("Primary", "Lung_Metastasis"):
                g = groups[p][site]
                with np.load(COMPACT/f"{g}.npz", allow_pickle=False) as dat:
                    mm = coords_mm(dat["coords"])[atlas[g+"_row"]]
                tissue_data[p, site] = (mm, atlas[g+"_"+GF])
    scale = min(min(41/(np.ptp(mm[:, 0])+.1), 38/(np.ptp(mm[:, 1])+.1))
                for mm, _ in tissue_data.values())
    a.line(187-scale, 52, 187, 52, INK, 1.1)
    a.text(192, 54, "1 mm", 6.8, MUTED)
    a.text(13, 65, "Patient", 6.65, MUTED, True)
    a.text(13, 90, "Primary", 6.9, INK, True)
    a.text(13, 132, "Lung", 6.9, INK, True)
    a.text(13, 161, f"S{focus+1} lung", 6.7, INK, True)
    a.line(13, 109, 221, 109, GRID, .4)
    for j, p in enumerate(donors):
        x = 63+46*j
        a.text(x, 65, p.split("_")[-1], 7.1, INK, True, "middle")
        for site, y in (("Primary", 88), ("Lung_Metastasis", 130)):
            mm, codes = tissue_data[p, site]
            mid = (mm.min(0)+mm.max(0))/2
            for (s, t), state in zip((mm-mid)*scale, codes, strict=True):
                a.dot(x+s, y+t, scale*.049, COLORS[state])
            if site == "Lung_Metastasis":
                a.text(x, 161, f"{np.mean(codes == focus):.1%}", 6.7, INK, False, "middle")
    a.line(227, 33, 227, 162)
    pos = span(334, 462, 0, .8)
    for value in (0, .2, .4, .6, .8):
        a.line(pos(value), 60, pos(value), 145, GRID, .4)
        a.text(pos(value), 156, f"{value:.0%}", 6.4, MUTED, align="middle")
    for j in range(7):
        y = 65+j*12.6
        if j == 6:
            p, m = [1-sum(float(r[key]) for r in states) for key in ("primary", "lung")]
            name = "Unclassified"
        else:
            r = states[j]
            p, m = float(r["primary"]), float(r["lung"])
            name = f"S{j+1}   " + r["leading_genes"].split()[0]
        a.rect(237, y-3., 6., 6., COLORS[j])
        a.text(248, y+2.2, name, 6.9, TEXT)
        a.line(pos(p), y, pos(m), y, "#8CA1A8", .95)
        for z, c, dy in ((p, LOW, -1.1), (m, HIGH, 1.1)):
            a.dot(pos(z), y+dy, 2.55, c, WHITE, .45)
        a.text(505, y+2.2, f"{100*(m-p):+.1f}", 6.9, TEXT, False, "end")


def benchmarks(a, base):
    a.line(13, 168, 505, 168)
    a.panel(13, 182, "c", "Recovery of withheld RNA", 255)
    a.panel(286, 182, "d", "Primary versus lung discrimination", 219)
    a.text(13, 193, "Mean Pearson r and 95% patient bootstrap CI (18 patients)", 6.7, MUTED)
    a.text(286, 193, "Leave-one-patient-out AUC (14 patients)    /    Exact P", 6.7, MUTED)
    stats = base["readout_summary"]
    lo = min(0., math.floor(min(float(s["pearson_lo"]) for s in stats)*10)/10)
    hi = max(.1, math.ceil(max(float(s["pearson_hi"]) for s in stats)*10)/10)
    x = span(81, 213, lo, hi)
    z = span(296, 413, 0., 1.)
    a.rect(11, 197, 496, 11.6, PALE)
    for ticks, xx in ((np.linspace(lo, hi, 5), x), (np.array([0, .25, .5, .75, 1]), z)):
        for v in ticks:
            a.line(xx(v), 197, xx(v), 269, MUTED if xx == z and v == .5 else GRID, .4, xx == z and v == .5)
            a.text(xx(v), 278, f"{v:g}" if xx == z else f"{v:.3f}".rstrip("0").ljust(4, "0"), 6.25, MUTED, False, "middle")
    for j, name in enumerate(METHODS):
        y = 203+12*j
        bold = name == GF
        c = TEAL if bold else TEXT
        r, s = (select(stats, model=name), select(base["site_tests"], method=name))
        a.text(14, y+2.3, LABEL.get(name, name), 7.3, c, bold)
        a.line(x(r["pearson_lo"]), y, x(r["pearson_hi"]), y, c, 1.3)
        a.dot(x(r["pearson"]), y, 2.6, c)
        a.text(263, y+2.3, f"{float(r['pearson']):.4f}", 7.1, c, bold, "end")
        a.dot(z(s["lopo_auc"]), y, 2.7, c)
        a.text(457, y+2.3, f"{float(s['lopo_auc']):.4f}", 7.1, c, bold, "end")
        a.text(505, y+2.3, probability(s["lopo_p"]), 7.1, c, bold, "end")
    a.line(274, 173, 274, 279)


def hazard(a, base):
    a.line(13, 286, 505, 286)
    a.panel(13, 300, "e", "Unadjusted mortality hazard per SD of the frozen score", 490)
    models = [r for r in base["cox"] if r["model"] == "univariate"]
    bound = max([max(abs(math.log2(float(r[k]))) for k in ("lower", "upper")) for r in models]+[1.])
    bound = max(1.1, math.ceil(4*bound)/4)
    a.text(13, 314, "Score", 7., MUTED, True)
    for j in range(len(ORDER)):
        if j == 0 or j % 2 == 1:
            a.rect(11, 319+12*j, 496, 12, PALE if not j else "#F6F8F9")
    for x0, cohort in zip((81, 299), COHORTS, strict=True):
        row = select(models, cohort=cohort, signature=GF)
        a.text(x0, 314, f"{cohort}   ·   {row['deaths']}/{row['n']} deaths", 6.95, INK, True, limit=105)
        a.text(x0+110, 314, "HR (95% CI)", 6.8, MUTED, True)
        a.text(x0+206, 314, "P", 6.8, MUTED, True, "end")
        xx = span(x0+1, x0+100, -bound, bound)
        for v in range(-math.floor(bound), math.floor(bound)+1):
            a.line(xx(v), 319, xx(v), 415, MUTED if v == 0 else GRID, .45, v == 0)
            a.text(xx(v), 423, f"{2.**v:g}", 6.25, MUTED, False, "middle")
        for j, name in enumerate(ORDER):
            row = select(models, cohort=cohort, signature=name)
            hr, lo, hi = (float(row[k]) for k in ("hr", "lower", "upper"))
            y = 325 + 12*j
            bold = name == GF
            c = TEAL if bold else TEXT
            if x0 == 81:
                a.text(14, y+2.2, LABEL.get(name, name), 6.9, c, bold)
            a.line(xx(math.log2(lo)), y, xx(math.log2(hi)), y, c, 1.1)
            a.dot(xx(math.log2(hr)), y, 2.45 if bold else 2., c)
            a.text(x0+110, y+2.2, f"{hr:.2f} ({lo:.2f}-{hi:.2f})", 6.6, c, bold, limit=72)
            a.text(x0+206, y+2.2, probability(row["p"]), 6.65, c, bold, "end")
    a.line(293, 306, 293, 425)


def survival(a, base):
    a.line(13, 431, 505, 431)
    a.panel(13, 446, "f", "TARGET-OS survival", 158)
    a.panel(182, 446, "g", "GSE21257 survival", 158)
    a.panel(351, 446, "h", "Five-year metastasis", 154)
    for x0, cohort in zip((13, 182), COHORTS, strict=True):
        r = select(base["logrank"], cohort=cohort, signature=GF)
        a.text(x0, 458, f"SMFVI-GF median   /   Log-rank P = {probability(r['median_p'])}", 6.7, MUTED, limit=153)
        steps = [v for v in base["km_curves"] if v["cohort"] == cohort and v["signature"] == GF
                 and v["split"] == "median"]
        last = max(float(v["time"]) for v in steps)/12
        step = max(1, int(np.ceil(last/4)))
        ticks = np.arange(5)*step
        xx, yy = span(x0+25, x0+151, 0, 4*step), span(545, 468, 0, 1)
        for n in (0, .25, .5, .75, 1.):
            a.line(xx(0), yy(n), xx(ticks[-1]), yy(n), GRID, .5)
            a.text(x0+21, yy(n)+2, f"{n:.0%}", 6.5, MUTED, False, "end")
        for t in ticks:
            a.text(xx(t), 555, t, 6.6, MUTED, False, "middle")
        a.text(x0+88, 566, "Follow-up (years)", 6.7, TEXT, False, "middle")
        a.text(x0, 577, "At risk", 6.6, MUTED, True)
        for g, name, c in ((0, "Low", LOW), (1, "High", HIGH)):
            sub = [v for v in steps if int(v["group"]) == g]
            path = [(xx(0), yy(1))]
            previous = 1.
            for v in sub:
                x = xx(float(v["time"])/12)
                value = float(v["survival"])
                path.extend([(x, yy(previous)), (x, yy(value))])
                if int(v["censored"]):
                    a.line(x, yy(value)-1.7, x, yy(value)+1.7, c, .65)
                previous = value
            a.path(path, c, 1.1)
            a.text(x0, 587+10*g, name, 6.7, c, True)
            for t in ticks:
                n = sum(int(s["deaths"])+int(s["censored"]) for s in sub if float(s["time"]) >= t*12-1e-9)
                a.text(xx(t), 587+10*g, n, 6.7, c, False, "middle")
    met = select(base["metastasis"], cohort="GSE21257", signature=GF)
    a.text(351, 458, f"GSE21257   /   {met['cases']} cases, {met['controls']} controls", 6.65, MUTED)
    xx, yy = span(380, 497, 0, 1), span(545, 468, 0, 1)
    for v in (0, .25, .5, .75, 1.):
        a.line(xx(0), yy(v), xx(1), yy(v), GRID)
        a.text(376, yy(v)+2, f"{v:.0%}", 6.5, MUTED, False, "end")
        a.text(xx(v), 555, f"{v:.0%}", 6.4, MUTED, False, "middle")
    a.line(xx(0), yy(0), xx(1), yy(1), MUTED, .7, True)
    a.path([(xx(v["fpr"]), yy(v["tpr"])) for v in base["roc"] if v["signature"] == GF], TEAL, 1.25)
    a.text(431, 566, "False positive rate", 6.7, TEXT, False, "middle")
    a.text(351, 579, "SMFVI-GF sensitivity (vertical axis)", 6.45, MUTED)
    a.text(351, 589, "AUC %.2f (%.2f-%.2f)" % tuple(float(met[k]) for k in ("auc", "lower", "upper")),
           7, INK, True)
    a.text(351, 599, f"Mann-Whitney P = {probability(met['p'])}", 6.8)
    for x in (174, 343):
        a.line(x, 439, x, 599)


def controls(a, base, signature_hash):
    a.line(13, 605, 505, 605)
    a.panel(13, 619, "i", "SMFVI-GF versus 1,000 expression-matched random gene sets", 490)
    for j, (cohort, endpoint, name) in enumerate((("TARGET-OS", "OS_Wald_z", "TARGET-OS  /  Wald z"),
                                                   ("GSE21257", "OS_Wald_z", "GSE21257  /  Wald z"),
                                                   ("GSE21257", "metastasis_AUC", "GSE21257  /  AUC"))):
        r = select(base["matched_null"], cohort=cohort, signature=GF, endpoint=endpoint)
        x = 13+169*j
        a.text(x, 632, name, 6.8, INK, True)
        q = [float(r[k]) for k in ("null_lower", "null_median", "null_upper", "observed")]
        if j < 2:
            b = max(3., math.ceil(max(abs(v) for v in q)))
            scale = span(x+1, x+147, -b, b)
            null = 0.
        else:
            scale = span(x+1, x+147, 0, 1)
            null = .5
        a.line(x+1, 641, x+147, 641)
        a.line(scale(q[0]), 641, scale(q[2]), 641, "#A9C1CE", 4.)
        a.line(scale(null), 637, scale(null), 645, TEXT, .7)
        a.dot(scale(q[3]), 641, 3.1, TEAL, WHITE, .6)
        a.text(x, 654, f"Observed {q[3]:.2f}   /   Empirical P = {probability(r['empirical_p'])}",
               6.65, TEXT, limit=153)
        a.text(x, 665, f"Null median {q[1]:.2f}   [{q[0]:.2f}, {q[2]:.2f}]", 6.65, MUTED, limit=153)
    a.text(13, 679, "Bands span the central 95% of controls. Dots mark observations. Ticks mark zero or AUC 0.5.", 6.35, MUTED)
    a.text(505, 679, "SHA-256  " + signature_hash[:14], 6.35, MUTED, False, "end")


def render(base, atlas, digest, path):
    a = Art(path, h=690)
    a.text(13, 18, "FIGURE 9", 8.6, TEAL, True)
    a.text(76, 18, "Osteosarcoma micro-niches and independent prognosis tests", 11.25, INK, True, limit=429)
    a.line(13, 26, 505, 26, INK, .9)
    tissue(a, base, atlas)
    benchmarks(a, base)
    hazard(a, base)
    survival(a, base)
    controls(a, base, digest)
    a.save()


def main():
    doc = read_lock()
    check(set(doc["signatures"]) == set(NAMES) == set(ORDER), "incomplete figure family")
    receipt = json.loads(PROVENANCE.read_text())
    check(receipt["lock_file_sha256"] == sha(LOCK), "source lock receipt mismatch")
    for name, expected in receipt["analysis_sha256"].items():
        check(sha(RESULT/name) == expected, f"clinical table changed {name}")
    epoch = datetime.fromisoformat(receipt["analysis_finished_utc"]).timestamp()
    os.environ["SOURCE_DATE_EPOCH"] = str(int(epoch))
    files = ("readout_summary", "site_tests", "state_contrasts", "cox", "logrank", "km_curves",
             "metastasis", "roc", "matched_null")
    base = {file: records(RESULT / f"{file}.csv") for file in files}
    render(base, RESULT/"spatial_atlas.npz", doc["sha256"], STEM)


if __name__ == "__main__":
    main()
