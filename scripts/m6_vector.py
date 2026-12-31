"""Small vector primitives sharing coordinates and typographic metrics across PDF and SVG."""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
           "NUMBA_NUM_THREADS", "GOTO_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[_v] = "1"
import torch
torch.set_num_threads(1)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)

from html import escape
from pathlib import Path
import subprocess

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

INK, TEXT, MUTED = "#142D3D", "#253F4C", "#486170"
TEAL, LOW, HIGH = "#00756C", "#226B9C", "#C24F25"
GRID, PALE, WHITE = "#D2DEE2", "#EAF5F2", "#FFFFFF"
COLORS = ("#007970", "#D47727", "#6F5AA6", "#3787BC", "#B44573", "#7F8D29", "#D2D9DD")
FONT, BOLD = "M6Sans", "M6Bold"


class Art:
    def __init__(self, stem, w=518, h=680):
        self.stem = Path(stem)
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self.w, self.h = w, h
        base = Path(matplotlib.get_data_path())/"fonts/ttf"
        for key, fname in ((FONT, "DejaVuSans.ttf"), (BOLD, "DejaVuSans-Bold.ttf")):
            pdfmetrics.registerFont(TTFont(key, str(base/fname)))
        self.pdf = Canvas(str(self.stem)+".pdf", pagesize=(w, h), invariant=1, pageCompression=1,
                          initialFontName=FONT, initialFontSize=7)
        self.pdf.setTitle("Figure 9 | Osteosarcoma micro-niches and independent prognosis tests")
        self.pdf.setAuthor("SMFVI")
        self.pdf.setCreator("SMFVI Figure 9")
        self.pdf.setSubject("GSE293065 tissue states and fixed-score tests in TARGET-OS and GSE21257")
        self.pdf.setKeywords("osteosarcoma, spatial transcriptomics, metastasis, survival, GSE293065")
        self.pdf.setLineJoin(1)
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}pt" height="{h}pt" '
                    f'viewBox="0 0 {w} {h}" role="img" aria-labelledby="title">',
                    '<title id="title">Osteosarcoma micro-niches and independent prognosis tests</title>',
                    '<style>text{font-family:"DejaVu Sans",Arial,sans-serif}polyline{stroke-linejoin:round}</style>']
        self.rect(0, 0, w, h, WHITE)

    def rect(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, self.h-y-h, w, h, stroke=0, fill=1)
        self.svg.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" fill="{color}"/>')

    def line(self, x, y, x2, y2, c=GRID, w=.5, dash=False):
        self.path([(x, y), (x2, y2)], c, w, dash)

    def path(self, points, c=INK, w=.7, dash=False):
        p = self.pdf.beginPath()
        p.moveTo(points[0][0], self.h-points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, self.h-y)
        self.pdf.setLineWidth(w)
        self.pdf.setStrokeColor(HexColor(c))
        if dash:
            self.pdf.setDash(2, 1.6)
        self.pdf.drawPath(p)
        if dash:
            self.pdf.setDash()
        coord = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
        attr = ' stroke-dasharray="2 1.6"' if dash else ""
        self.svg.append(f'<polyline points="{coord}" stroke="{c}" stroke-width="{w}" fill="none"{attr}/>')

    def dot(self, x, y, r, color, border=None, w=.6):
        self.pdf.setFillColor(HexColor(color))
        if border:
            self.pdf.setStrokeColor(HexColor(border))
            self.pdf.setLineWidth(w)
        self.pdf.circle(x, self.h-y, r, fill=1, stroke=int(border is not None))
        self.svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}" fill="{color}" '
                        f'stroke="{border or "none"}" stroke-width="{w}"/>')

    def text(self, x, y, label, size=7., c=TEXT, bold=False, align="start", limit=None):
        label = str(label)
        font = BOLD if bold else FONT
        width = pdfmetrics.stringWidth(label, font, size)
        if limit and width > limit:
            size *= limit/width
            width = limit
        if size < 5.7:
            raise ValueError(f"Undersized type ({size:.2f} pt) for {label}")
        left = x - {"start": 0, "middle": .5, "end": 1}[align]*width
        if left < -.01 or left + width > self.w+.01 or y < size or y > self.h-1:
            raise ValueError(f"Clipped label {label} at {left}, {y}")
        self.pdf.setFillColor(HexColor(c))
        self.pdf.setFont(font, size)
        self.pdf.drawString(left, self.h-y, label)
        self.svg.append(f'<text x="{x:.3f}" y="{y:.3f}" font-size="{size:.3f}" fill="{c}" '
                        f'text-anchor="{align}" font-weight="{700 if bold else 400}">{escape(label)}</text>')

    def panel(self, x, y, letter, title, limit):
        self.text(x, y, letter, 10.5, TEAL, True)
        self.text(x+14, y, title, 8.9, INK, True, limit=limit-14)

    def save(self):
        self.pdf.showPage()
        self.pdf.save()
        self.svg.append("</svg>")
        self.stem.with_suffix(".svg").write_text("\n".join(self.svg)+"\n")
        subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile",
                        str(self.stem)+".pdf", str(self.stem)], check=True)
