#!/usr/bin/env python3
"""Render companion Figure 8b from the measured M5 and M5b records."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

os.environ["SOURCE_DATE_EPOCH"] = "1798745698"

import torch

torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import to_hex
from PIL import Image
from reportlab.graphics import renderPDF, renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from smfvi_ft.m5b.analysis import CONTRAST, STATS
from smfvi_ft.m5b.data import MARKERS, TISSUES
from smfvi_ft.m5b.fit import GF, MODELS

STEM = "fig8b_m5b_registered_superres"
W, H = 576, 756  # 8 by 10.5 inches at print size
LEFT, RIGHT = 22, W - 22
INK, MUTED, RULE = "#112f3d", "#415d68", "#c9d9de"
TEAL, BLUE, OCHRE, GRAY = "#006b60", "#365aaf", "#a44516", "#596c78"
COLORS = (GRAY, OCHRE, BLUE, TEAL)
CMAP = [to_hex(c) for c in matplotlib.colormaps["viridis"](np.linspace(0., 1., 256))]
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf"
NORMAL, BOLD = "DejaVuSans", "DejaVuSans-Bold"


class Page:
    """Both vector formats share geometry. Assert collision-free print labels."""
    def __init__(self):
        for name in (NORMAL, BOLD):
            pdfmetrics.registerFont(TTFont(name, str(FONT / (name + ".ttf"))))
        self.drawing = Drawing(W, H, initialFontName=NORMAL)
        self.boxes = []
        self.rect(0, 0, W, H, "#ffffff")

    def text(self, x, y, value, size=8, color=INK, *, bold=False, align="start"):
        font = BOLD if bold else NORMAL
        width = pdfmetrics.stringWidth(value, font, size)
        left = x - {"start": 0, "middle": width / 2, "end": width}[align]
        top, bottom = y - size * .83, y + size * .23
        if min(left, top, W - left - width, H - bottom) < 2:
            raise ValueError(f"Label outside margins: {value}")
        for l, t, r, b, other in self.boxes:
            if max(l, left) < min(r, left + width) and max(t, top) < min(b, bottom):
                raise ValueError(f"Labels overlap: {value} and {other}")
        self.boxes.append((left, top, left + width, bottom, value))
        self.drawing.add(String(x, H-y, value, fontName=font, fontSize=size,
                                textAnchor=align, fillColor=HexColor(color)))

    def line(self, x1, y1, x2, y2, color=RULE, width=.6):
        self.drawing.add(Line(x1, H-y1, x2, H-y2, strokeColor=HexColor(color), strokeWidth=width))

    def rect(self, x, y, w, h, color):
        self.drawing.add(Rect(x, H-y-h, w, h, fillColor=HexColor(color), strokeColor=None))

    def marker(self, x, y, i, r=2.0):
        # Distinct shapes and separate vertical lanes keep close estimates visible.
        c = HexColor(COLORS[i])
        y = H - y
        if i == 0:
            shape = Rect(x-r, y-r, 2*r, 2*r, fillColor=HexColor("#ffffff"), strokeColor=c, strokeWidth=.9)
        elif i == 1:
            shape = Polygon([x, y+r+.4, x-r-.3, y-r, x+r+.3, y-r], fillColor=c, strokeColor=None)
        elif i == 2:
            shape = Polygon([x, y+r+.2, x-r-.2, y, x, y-r-.2, x+r+.2, y], fillColor=c, strokeColor=None)
        else:
            shape = Circle(x, y, r+.15, fillColor=c, strokeColor=None)
        self.drawing.add(shape)

    def header(self, y, index, title):
        self.line(LEFT, y-17, RIGHT, y-17, width=.85)
        self.text(LEFT, y, index, 11.5, TEAL, bold=True)
        self.text(LEFT+18, y, title, 11, bold=True)

    def save(self, stem):
        stem.parent.mkdir(parents=True, exist_ok=True)
        pdf = stem.with_suffix(".pdf")
        canvas = Canvas(str(pdf), pagesize=(W, H), initialFontName=NORMAL, invariant=1, pageCompression=1)
        canvas.setTitle("Figure 8b | Registered coarsening and hidden-gene prediction")
        canvas.setCreator("SMFVI | M5b")
        canvas.setAuthor("Utsav Sunil Kumar")
        canvas.setSubject("Registered coarsening on GSE263333, human tonsil and human spleen")
        renderPDF.draw(self.drawing, canvas, 0, 0)
        canvas.showPage()
        canvas.save()
        svg = renderSVG.drawToString(self.drawing)
        if isinstance(svg, bytes):
            svg = svg.decode()
        # SVG stays searchable with safe fallbacks on machines without DejaVu.
        svg = svg.replace("font-family: DejaVuSans-Bold", "font-weight: bold; font-family: DejaVu Sans, Arial, sans-serif")
        svg = svg.replace("font-family: DejaVuSans", "font-family: DejaVu Sans, Arial, sans-serif")
        svg = svg[svg.index("<svg "):].replace("<title>...</title>",
            "<title>Figure 8b. Registered coarsening and hidden-gene prediction</title>")
        svg = svg.replace("<desc>...</desc>", "<desc>Three tissues, two scales and four predictors. "
                          "No registered gene passes both M5 certificate checks.</desc>")
        # Adjacent vector cells should meet without a browser antialiasing seam.
        svg = svg.replace("</desc>", "</desc>\n\t<style>rect { shape-rendering: crispEdges }</style>")
        svg = svg.replace('width="576" height="756"', 'width="8in" height="10.5in"', 1)
        svg = svg.replace('<g transform="">', '<g>').replace('<text ', '<text xml:space="preserve" ')
        stem.with_suffix(".svg").write_text(svg)
        subprocess.run(["pdftocairo", "-singlefile", "-r", "300", "-png", str(pdf), str(stem)], check=True)
        with Image.open(stem.with_suffix(".png")) as image:
            if image.size != (2400, 3150) or any(abs(d-300) > .1 for d in image.info["dpi"]):
                raise ValueError("Unexpected print size or resolution")


def comparison(page, rows, stats):
    page.text(LEFT, 21, "FIGURE 8b    /    M5b", 8.5, TEAL, bold=True)
    page.text(RIGHT, 21, f"{stats['designs']} registered designs    ·    {stats['evaluations']} model evaluations",
              8, MUTED, align="end")
    page.text(LEFT, 43, "Hidden genes on a registered tissue grid", 18.5, bold=True)
    page.text(LEFT, 59, "Original SMFVI leads on spatial r in all six comparisons. No gene passes both certificate checks.",
              9.1, MUTED)
    page.header(86, "A", "Registered and unregistered transfer")
    cols = [166, 222, 274, 338, 411, 505]
    page.text(LEFT+3, 102, "Design", 8, MUTED, bold=True)
    for x, title in zip(cols, ("Ridge r", "GF r", "Δr", "Bound", "Operator", "Both checks"), strict=True):
        page.text(x, 102, title, 8, MUTED, align="middle", bold=True)
    labels = ("M5 unregistered", "M5b registered 2×2", "M5b registered 3×3")
    selected = [rows[0]] + [r for r in rows if r["tissue"] == "all" and r["certificate_panel"] == "40/80"]
    for i, (label, r) in enumerate(zip(labels, selected, strict=True)):
        y = 117 + 16*i
        gain = float(r["gf_minus_ridge"])
        page.rect(LEFT, y-11, RIGHT-LEFT, 15, "#f1f6f7" if i != 1 else "#ffffff")
        page.rect(251, y-11, 46, 15, "#f9ede6" if gain < 0 else "#ddf1eb")
        page.text(LEFT+3, y, label, 8.3, bold=True)
        values = (f"{float(r['ridge_r']):.3f}", f"{float(r['gf_r']):.3f}", f"{gain:+.3f}",
                  f"{float(r['median_bound']):.3f}", f"{r['operator_pass']} / {r['designs']}",
                  f"{r['certified']} / {int(r['gene_designs']):,}")
        for j, (x, v) in enumerate(zip(cols, values, strict=True)):
            color = (OCHRE if gain < 0 else TEAL) if j == 2 else INK
            page.text(x, y, v.replace("-", "−"), 8.5, color, bold=j == 2, align="middle")
    spa = stats["unregistered_r_at_256"]["SpaMosaic"]
    page.text(LEFT, 166, f"Δr is GF minus ridge. M5 uses 256 shared genes for r (SpaMosaic {spa:.3f}) and five widths for certification.", 8, MUTED)
    page.text(LEFT, 178, "Bounds are medians. Both checks require a bound ≤ 0.25 and minimum source residual ≤ 0.05. Cohorts differ.", 8, MUTED)


def metrics(page, stats):
    page.header(206, "B", "How much detail survives beyond the coarse Nyquist cutoff?")
    for i, (x, label) in enumerate(zip((26, 126, 223, 339),
                                     ("Coarse only", "Panel ridge", "Original SMFVI", "SMFVI-GF SuperRes"), strict=True)):
        page.marker(x, 220, i, 2.4)
        page.text(x+7, 223, label, 8.2, COLORS[i], bold=i == 3)
    page.text(RIGHT, 223, "Numbers show GF", 7.5, MUTED, align="end")
    table = {(g["tissue"], g["factor"]): g["models"] for g in stats["groups"] if not g["width"]}
    columns = [
        ("rmse", "z RMSE ↓", .6, 1.5),
        ("spatial_r", "Spatial r ↑", 0., .8),
        ("rho_fine", "Fine energy ρ", 0., 1.),
        ("h1_w1", "H₁ distance W₁ ↓", 3., 6.),
    ]
    page.text(LEFT+3, 241, "Tissue / bin", 8.3, bold=True)
    for j in range(6):
        if j // 2 != 1:
            page.rect(LEFT, 257 + j * 23, RIGHT-LEFT, 23, "#f1f6f7")
    for i, label in enumerate(("E13 embryo", "Tonsil", "Spleen")):
        page.text(LEFT+3, (278 if i == 0 else 283)+i*46, label, 8.3, bold=True)
        if i == 0:
            page.text(LEFT+3, 289, "GSE263333", 7.4, MUTED)
        for q in (2, 3):
            page.text(101, 271+i*46+(q-2)*23, f"{q}×{q}", 8.2, MUTED, align="end")
    for j, (metric, label, lo, hi) in enumerate(columns):
        x0 = 112 + 112*j
        x1 = x0 + 74
        page.text(x0, 241, label, 8.4, bold=True)
        for x, tick in ((x0, lo), (x1, hi)):
            page.text(x, 253, f"{tick:g}", 7.6, MUTED, align="middle")
            page.line(x, 257, x, 395)
        page.line((x0+x1)/2, 257, (x0+x1)/2, 395, "#dae4e7", .45)
        for i, t in enumerate(TISSUES):
            for q in (2, 3):
                y = 268.5 + (i*2+q-2)*23
                m = table[t, q]
                for k, model in enumerate(MODELS):
                    val = m[model][metric]
                    if not lo <= val <= hi:
                        raise ValueError("Extend the plotted range")
                    page.marker(x0+(x1-x0)*(val-lo)/(hi-lo), y+(k-1.5)*5, k, 1.9)
                page.text(x0+104, y+2.8, f"{m[GF][metric]:.3f}", 7.8, TEAL, bold=True, align="end")
    page.text(LEFT, 408, "Each row averages five spatial folds, three seeds and 20% and 40% overlap. Energy ratio 1 means equal band energy.", 7.8, MUTED)
    page.text(LEFT, 420, "H₁ compares loops on 160 matched landmarks. A smaller distance can coincide with less accurate gene localization.", 7.8, MUTED)


def spatial(page, data):
    page.header(448, "C", "Hidden markers at native pitch")
    page.text(RIGHT, 448, "2×2 bins    ·    40% overlap    ·    seed 101    ·    all folds", 8, MUTED, align="end")
    side = 104
    xs = (96, 213, 330, 447)
    labels = ("Fine ground truth", "Coarse only", "Panel ridge", "SMFVI-GF SuperRes")
    for x, title in zip(xs, labels, strict=True):
        page.text(x + side/2, 465, title, 8.3, TEAL if title == labels[-1] else INK, bold=True, align="middle")
    with np.load(data / "m5b/marker_maps.npz", allow_pickle=False) as z:
        for row, (tissue, label, gene, pitch) in enumerate(((TISSUES[1], "Tonsil", "IGKC", 25),
                                                          (TISSUES[0], "E13 embryo", "Myh3", 50))):
            key = f"{tissue}_q2_m80"
            xy = z[key + "_xy"]
            folds = z[key + "_fold"]
            values = z[key + "_values"][:, MARKERS[tissue].index(gene)]
            y = 471 + 126*row
            page.text(LEFT, y+23, label, 8.3, MUTED)
            page.text(LEFT, y+38, gene, 11.5, bold=True)
            page.text(LEFT, y+53, f"{len(xy):,} spots", 7.8, MUTED)
            page.text(LEFT, y+65, f"{pitch} µm pitch", 7.8, MUTED)
            step = side/50
            page.line(LEFT, y+80, LEFT+step*250/pitch, y+80, INK, 1.55)
            page.text(LEFT, y+92, "250 µm", 7.5, MUTED)
            ij = np.floor(xy / pitch).astype(int)
            for x, j in zip(xs, (0, 1, 2, 4), strict=True):
                page.rect(x, y, side, side, "#e6ecee")
                color_ids = np.clip(np.floor((values[:, j] + 1.5)*256/3), 0, 255).astype(int)
                for (a, b), c in zip(ij.tolist(), color_ids, strict=True):
                    page.rect(x+a*step, y+b*step, step+.015, step+.015, CMAP[c])
                if j == 0:
                    caption = "Measured RNA"
                else:
                    r = [np.corrcoef(values[folds == f, 0], values[folds == f, j])[0, 1] for f in range(5)]
                    caption = f"Mean fold r = {np.mean(r):.3f}"
                page.text(x+side/2, y+115, caption, 7.6, TEAL if j == 4 else MUTED, align="middle")
    page.line(LEFT, 721, RIGHT, 721)
    page.text(LEFT, 739, "Expression z", 8, INK, bold=True)
    page.text(107, 739, "−1.5", 7.8, MUTED, align="end")
    for i, color in enumerate(CMAP):
        page.rect(112 + .45*i, 732, .48, 8, color)
    page.text(232, 739, "+1.5", 7.8, MUTED)
    page.text(RIGHT, 739, "Shared color limits. Gray denotes unoccupied positions.", 7.9, MUTED, align="end")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "results/figures")
    args = parser.parse_args()
    stats = json.loads((args.data / STATS).read_text())
    with (args.data / CONTRAST).open() as f:
        rows = list(csv.DictReader(f))
    page = Page()
    comparison(page, rows, stats)
    metrics(page, stats)
    spatial(page, args.data)
    page.save(args.out / STEM)


if __name__ == "__main__":
    main()
