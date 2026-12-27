"""Create the four publication figures from frozen V2 result files.

This script intentionally reads only the finalized V2 result tables/configuration
and writes new assets under figures/final and figures/final_preview.  It does
not rerun the experiment and does not touch any input or result table.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "research_results_v2"
FINAL = ROOT / "figures" / "final"
PREVIEW = ROOT / "figures" / "final_preview"


def rgb(value: str):
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))


BLACK = rgb("#111827")
MID = rgb("#4B5563")
GRID = rgb("#D1D5DB")
LIGHT = rgb("#F3F4F6")
PALE = rgb("#F9FAFB")
WHITE = (255, 255, 255)


class Scene:
    def __init__(self, width: float, height: float):
        self.width = width
        self.height = height
        self.ops = []

    def rect(self, x, y, w, h, fill=WHITE, stroke=BLACK, width=1):
        self.ops.append(("rect", x, y, w, h, fill, stroke, width))

    def line(self, x1, y1, x2, y2, stroke=BLACK, width=1):
        self.ops.append(("line", x1, y1, x2, y2, stroke, width))

    def circle(self, x, y, radius, fill=WHITE, stroke=BLACK, width=1):
        self.ops.append(("circle", x, y, radius, fill, stroke, width))

    def polygon(self, points, fill=WHITE, stroke=BLACK, width=1):
        self.ops.append(("polygon", points, fill, stroke, width))

    def text(self, x, y, value, size=9, fill=BLACK, anchor="left", bold=False):
        self.ops.append(("text", x, y, str(value), size, fill, anchor, bold))


def text_lines(scene, x, y, lines, size=9, leading=None, anchor="center", fill=BLACK, bold=False):
    leading = leading or size * 1.25
    for i, line in enumerate(lines):
        scene.text(x, y + i * leading, line, size=size, fill=fill, anchor=anchor, bold=bold)


def arrow(scene, x1, y1, x2, y2):
    scene.line(x1, y1, x2, y2, stroke=MID, width=1.2)
    scene.polygon([(x2 - 4, y2 - 6), (x2 + 4, y2 - 6), (x2, y2)], fill=MID, stroke=MID, width=0.5)


def pdf_escape(value: str) -> str:
    value = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return value.encode("latin-1", "replace").decode("latin-1")


class PDFWriter:
    def __init__(self, scene: Scene):
        self.scene = scene
        self.commands = []

    def color(self, c, fill=True):
        op = "rg" if fill else "RG"
        self.commands.append(f"{c[0]/255:.4f} {c[1]/255:.4f} {c[2]/255:.4f} {op}")

    def render(self, path: Path):
        s = self.scene
        for op in s.ops:
            kind = op[0]
            if kind == "rect":
                _, x, y, w, h, fill, stroke, width = op
                self.color(fill, True)
                self.color(stroke, False)
                self.commands += [f"{width:.2f} w", f"{x:.2f} {s.height-y-h:.2f} {w:.2f} {h:.2f} re", "B"]
            elif kind == "line":
                _, x1, y1, x2, y2, stroke, width = op
                self.color(stroke, False)
                self.commands += [f"{width:.2f} w", f"{x1:.2f} {s.height-y1:.2f} m {x2:.2f} {s.height-y2:.2f} l S"]
            elif kind == "circle":
                _, x, y, r, fill, stroke, width = op
                k = 0.5522848 * r
                self.color(fill, True)
                self.color(stroke, False)
                self.commands += [
                    f"{width:.2f} w",
                    f"{x+r:.2f} {s.height-y:.2f} m",
                    f"{x+r:.2f} {s.height-y+k:.2f} {x+k:.2f} {s.height-y+r:.2f} {x:.2f} {s.height-y+r:.2f} c",
                    f"{x-k:.2f} {s.height-y+r:.2f} {x-r:.2f} {s.height-y+k:.2f} {x-r:.2f} {s.height-y:.2f} c",
                    f"{x-r:.2f} {s.height-y-k:.2f} {x-k:.2f} {s.height-y-r:.2f} {x:.2f} {s.height-y-r:.2f} c",
                    f"{x+k:.2f} {s.height-y-r:.2f} {x+r:.2f} {s.height-y-k:.2f} {x+r:.2f} {s.height-y:.2f} c B",
                ]
            elif kind == "polygon":
                _, points, fill, stroke, width = op
                self.color(fill, True)
                self.color(stroke, False)
                self.commands.append(f"{width:.2f} w")
                x, y = points[0]
                self.commands.append(f"{x:.2f} {s.height-y:.2f} m")
                for x, y in points[1:]:
                    self.commands.append(f"{x:.2f} {s.height-y:.2f} l")
                self.commands.append("h B")
            elif kind == "text":
                _, x, y, value, size, fill, anchor, bold = op
                # Standard PDF Helvetica is portable in IEEE workflows.
                font = "/F2" if bold else "/F1"
                approx = len(value) * size * 0.50
                if anchor == "center":
                    x -= approx / 2
                elif anchor == "right":
                    x -= approx
                self.color(fill, True)
                self.commands += [f"BT {font} {size:.2f} Tf {x:.2f} {s.height-y-size:.2f} Td ({pdf_escape(value)}) Tj ET"]
        content = "\n".join(self.commands).encode("latin-1", "replace")
        objects = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {s.width:.2f} {s.height:.2f}] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> /Contents 4 0 R >>".encode())
        objects.append(b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for i, obj in enumerate(objects, 1):
            offsets.append(len(out))
            out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
        xref = len(out)
        out += f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode()
        out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets[1:])
        out += f"trailer\n<< /Size {len(objects)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
        path.write_bytes(out)


# A compact 5x7 font is sufficient for readable raster previews without adding
# an external imaging dependency. PDFs use standard vector text above.
FONT = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01111", "10000", "10000", "10111", "10001", "10001", "01111"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "J": ["00111", "00010", "00010", "00010", "00010", "10010", "01100"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
    "Z": ["11111", "00001", "00010", "00100", "01000", "10000", "11111"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00010", "00100", "01000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "10000", "11110", "00001", "00001", "11110"],
    "6": ["01110", "10000", "10000", "11110", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00001", "01110"],
    ".": ["00000", "00000", "00000", "00000", "00000", "00110", "00110"],
    "+": ["00000", "00100", "00100", "11111", "00100", "00100", "00000"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "/": ["00001", "00010", "00100", "01000", "10000", "00000", "00000"],
    "%": ["11001", "11010", "00010", "00100", "01000", "01011", "10011"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    ":": ["00000", "00110", "00110", "00000", "00110", "00110", "00000"],
    "=": ["00000", "11111", "00000", "11111", "00000", "00000", "00000"],
    "^": ["00100", "01010", "10001", "00000", "00000", "00000", "00000"],
}


class PNGWriter:
    def __init__(self, scene: Scene, scale=3):
        self.scene = scene
        self.scale = scale
        self.width = int(scene.width * scale)
        self.height = int(scene.height * scale)
        self.pixels = bytearray(bytes(WHITE) * (self.width * self.height))

    def px(self, x, y, c):
        if 0 <= x < self.width and 0 <= y < self.height:
            i = (y * self.width + x) * 3
            self.pixels[i : i + 3] = bytes(c)

    def rect(self, x, y, w, h, c):
        x0, y0, x1, y1 = [int(v * self.scale) for v in (x, y, x + w, y + h)]
        for yy in range(max(0, y0), min(self.height, y1)):
            start = (yy * self.width + max(0, x0)) * 3
            end = (yy * self.width + min(self.width, x1)) * 3
            self.pixels[start:end] = bytes(c) * max(0, min(self.width, x1) - max(0, x0))

    def line(self, x1, y1, x2, y2, c, width=1):
        x1, y1, x2, y2 = [int(v * self.scale) for v in (x1, y1, x2, y2)]
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        sx, sy = (1 if x1 < x2 else -1), (1 if y1 < y2 else -1)
        err = dx - dy
        while True:
            for ox in range(-max(0, int(width * self.scale / 2)), max(1, int(width * self.scale / 2) + 1)):
                for oy in range(-max(0, int(width * self.scale / 2)), max(1, int(width * self.scale / 2) + 1)):
                    self.px(x1 + ox, y1 + oy, c)
            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

    def circle(self, x, y, radius, fill, stroke=None, width=1):
        cx, cy, r = [int(v * self.scale) for v in (x, y, radius)]
        for yy in range(cy - r, cy + r + 1):
            for xx in range(cx - r, cx + r + 1):
                d = (xx - cx) ** 2 + (yy - cy) ** 2
                if d <= r * r:
                    self.px(xx, yy, fill)
                elif stroke and d <= (r + int(width * self.scale)) ** 2:
                    self.px(xx, yy, stroke)

    def polygon(self, points, fill):
        # Scanline fill for preview polygons.
        pts = [(int(x * self.scale), int(y * self.scale)) for x, y in points]
        ymin, ymax = min(y for _, y in pts), max(y for _, y in pts)
        for y in range(ymin, ymax + 1):
            xs = []
            for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]):
                if (y1 <= y < y2) or (y2 <= y < y1):
                    xs.append(int(x1 + (y - y1) * (x2 - x1) / (y2 - y1)))
            for x1, x2 in zip(sorted(xs)[::2], sorted(xs)[1::2]):
                for x in range(x1, x2 + 1):
                    self.px(x, y, fill)

    def text(self, x, y, value, size, c, anchor="left"):
        value = value.upper()
        glyph_scale = max(1, int(round(size * self.scale / 10)))
        spacing = glyph_scale
        width = sum((5 * glyph_scale + spacing) if ch != " " else 3 * glyph_scale for ch in value)
        x0 = int(x * self.scale)
        if anchor == "center":
            x0 -= width // 2
        elif anchor == "right":
            x0 -= width
        y0 = int(y * self.scale)
        cursor = x0
        for ch in value:
            if ch == " ":
                cursor += 3 * glyph_scale
                continue
            pattern = FONT.get(ch, ["00000"] * 7)
            for row, bits in enumerate(pattern):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        self.rect((cursor + col * glyph_scale) / self.scale, (y0 + row * glyph_scale) / self.scale, glyph_scale / self.scale, glyph_scale / self.scale, c)
            cursor += 5 * glyph_scale + spacing

    def write(self, path: Path):
        raw = bytearray()
        stride = self.width * 3
        for y in range(self.height):
            raw.append(0)
            raw.extend(self.pixels[y * stride : (y + 1) * stride])
        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        data = b"\x89PNG\r\n\x1a\n"
        data += chunk(b"IHDR", struct.pack(">IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0))
        data += chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        data += chunk(b"IEND", b"")
        path.write_bytes(data)


def render(scene: Scene, filename: str):
    PDFWriter(scene).render(FINAL / filename)
    png = PNGWriter(scene)
    for op in scene.ops:
        kind = op[0]
        if kind == "rect":
            _, x, y, w, h, fill, stroke, width = op
            png.rect(x, y, w, h, fill)
            if stroke:
                png.line(x, y, x + w, y, stroke, width)
                png.line(x + w, y, x + w, y + h, stroke, width)
                png.line(x + w, y + h, x, y + h, stroke, width)
                png.line(x, y + h, x, y, stroke, width)
        elif kind == "line":
            _, x1, y1, x2, y2, stroke, width = op
            png.line(x1, y1, x2, y2, stroke, width)
        elif kind == "circle":
            _, x, y, r, fill, stroke, width = op
            png.circle(x, y, r, fill, stroke, width)
        elif kind == "polygon":
            _, points, fill, stroke, width = op
            png.polygon(points, fill)
        elif kind == "text":
            _, x, y, value, size, fill, anchor, bold = op
            png.text(x, y, value, size, fill, anchor)
    png.write(PREVIEW / filename.replace(".pdf", ".png"))


def axes(scene, x, y, w, h, xmax, ymax, xlabel, ylabel, xticks, yticks):
    scene.line(x, y + h, x + w, y + h, BLACK, 1)
    scene.line(x, y, x, y + h, BLACK, 1)
    for tick in yticks:
        yy = y + h - tick / ymax * h
        scene.line(x, yy, x + w, yy, GRID, 0.5)
        scene.text(x - 5, yy + 3, f"{tick:.2f}" if ymax < 1 else f"{tick:g}", 7, MID, "right")
    for tick in xticks:
        xx = x + tick / xmax * w
        scene.line(xx, y + h, xx, y + h + 3, BLACK, 0.8)
        scene.text(xx, y + h + 13, str(tick), 7, MID, "center")
    scene.text(x + w / 2, y + h + 28, xlabel, 8, BLACK, "center")
    scene.text(x - 33, y + h / 2, ylabel, 8, BLACK, "center")


def strategy_legend(scene, x, y, styles, vertical=False):
    for i, (name, style) in enumerate(styles):
        yy = y + i * 15 if vertical else y
        xx = x if vertical else x + i * 125
        fill, marker = style
        scene.rect(xx, yy - 7, 10, 10, fill=fill, stroke=BLACK, width=0.6)
        scene.text(xx + 15, yy + 1, name, 7, BLACK)


def figure_framework():
    s = Scene(515, 300)
    s.text(257.5, 14, "MediConnect V2 Research Framework", 13, BLACK, "center", True)
    boxes = [
        ("REAL HOSPITAL REFERENCE LAYER", ["11 Bengaluru hospital branches; static reference metadata"], WHITE),
        ("SYNTHETIC PATIENT + OPERATIONAL SIMULATION", ["patients, arrivals, LOS, availability, capacity and locations"], LIGHT),
        ("DEMAND FORECASTING", ["walk-forward patient-demand and bed-demand models"], LIGHT),
        ("ALLOCATION STRATEGIES", ["Nearest Eligible | Current Score | Predictive Demand-Aware"], LIGHT),
        ("SCENARIO SIMULATION", ["Normal | +25% Surge | 25% ICU Reduction | Uneven Redistribution"], LIGHT),
        ("EVALUATION", ["Distance | Estimated Waiting | Load Imbalance | Unmet Allocation", "Resource Utilization | Paired Statistical Analysis"], LIGHT),
    ]
    x, w, h, start, gap = 52, 411, 31, 35, 8
    ys = []
    for i, (title, lines, fill) in enumerate(boxes):
        y = start + i * (h + gap)
        ys.append(y)
        box_h = 36 if i == len(boxes) - 1 else h
        s.rect(x, y, w, box_h, fill=fill, stroke=BLACK, width=0.8)
        s.text(x + w / 2, y + 12, title, 8, BLACK, "center", True)
        if i == len(boxes) - 1:
            text_lines(s, x + w / 2, y + 20, lines, 6, 7, "center", MID)
        else:
            text_lines(s, x + w / 2, y + 23, lines, 6.5, 8, "center", MID)
        if i:
            arrow(s, 257.5, ys[i - 1] + h + 1, 257.5, y - 2)
    s.text(257.5, 286, "Real reference data are separated from synthetic simulation state and outcomes.", 7, MID, "center")
    return s


def figure_forecasting(metrics):
    s = Scene(515, 300)
    s.text(257.5, 14, "Final-period demand forecasting performance", 13, BLACK, "center", True)
    panels = [("(a) Patient demand", metrics["patient_demand"]), ("(b) Bed demand", metrics["bed_demand"])]
    for idx, (title, values) in enumerate(panels):
        x = 46 + idx * 242
        y, w, h = 45, 200, 190
        s.rect(x - 10, y - 22, w + 20, h + 58, fill=PALE, stroke=GRID, width=0.6)
        s.text(x + w / 2, y - 8, title, 10, BLACK, "center", True)
        s.text(x + w / 2, y + 8, "MAE/RMSE: demand units; R^2: unitless", 6.5, MID, "center")
        axes(s, x + 25, y + 30, w - 45, h - 50, 3, 5, "Metric", "Value", [0, 1, 2, 3], [0, 1, 2, 3, 4, 5])
        names = ["MAE", "RMSE", "R^2"]
        vals = [values["mae"], values["rmse"], values["r2"]]
        fills = [WHITE, LIGHT, MID]
        for j, (name, val, fill) in enumerate(zip(names, vals, fills)):
            xx = x + 50 + j * 47
            bh = val / 5 * (h - 50)
            s.rect(xx, y + 30 + (h - 50) - bh, 25, bh, fill=fill, stroke=BLACK, width=0.8)
            s.text(xx + 12.5, y + 30 + (h - 50) + 13, name, 7, BLACK, "center")
            s.text(xx + 12.5, y + 30 + (h - 50) - bh - 5, f"{val:.4f}", 6.5, BLACK, "center")
    s.text(257.5, 286, "Saved V2 outputs contain final-period metrics, not per-date actual/predicted series.", 7, MID, "center")
    return s


def figure_load_imbalance(summary):
    s = Scene(515, 300)
    s.text(257.5, 14, "Load imbalance across scenarios", 13, BLACK, "center", True)
    x, y, w, h = 62, 55, 430, 180
    axes(s, x, y, w, h, 4, 0.22, "Scenario", "Load imbalance", [], [0, 0.05, 0.10, 0.15, 0.20])
    styles = [("Nearest Eligible", (WHITE, "square")), ("Current Score", (LIGHT, "circle")), ("Predictive Demand-Aware", (MID, "triangle"))]
    strategy_order = ["Nearest Eligible", "Current Score", "Predictive Demand-Aware"]
    scenarios = [
        ("Normal", "normal"),
        ("+25% Demand Surge", "surge"),
        ("25% ICU Capacity Reduction", "icu_reduction"),
        ("Uneven Demand Redistribution", "uneven"),
    ]
    group_w = w / 4
    bar_w = 15
    for gi, (label, key) in enumerate(scenarios):
        center = x + (gi + 0.5) * group_w
        if label.startswith("25% ICU"):
            text_lines(s, center, y + h + 43, ["25% ICU", "Reduction"], 6.5, 8, "center", MID)
        elif label.startswith("Uneven"):
            text_lines(s, center, y + h + 43, ["Uneven", "Redistribution"], 6.5, 8, "center", MID)
        elif label.startswith("+25"):
            text_lines(s, center, y + h + 43, ["+25% Demand", "Surge"], 6.5, 8, "center", MID)
        else:
            s.text(center, y + h + 47, label, 7, MID, "center")
        for si, strategy in enumerate(strategy_order):
            val = float(summary[(summary["scenario"] == key) & (summary["strategy"] == strategy) & (summary["metric"] == "load_imbalance")]["mean"].iloc[0])
            xx = center + (si - 1) * 18 - bar_w / 2
            bh = val / 0.22 * h
            fill = styles[si][1][0]
            s.rect(xx, y + h - bh, bar_w, bh, fill=fill, stroke=BLACK, width=0.6)
            s.text(xx + bar_w / 2, y + h - bh - 4, f"{val:.4f}", 5.5, BLACK, "center")
    strategy_legend(s, 67, 31, styles)
    return s


def figure_tradeoff(overall):
    s = Scene(252, 240)
    s.text(126, 13, "Distance vs. Load Imbalance", 11, BLACK, "center", True)
    x, y, w, h = 42, 34, 180, 130
    axes(s, x, y, w, h, 15, 0.22, "Average travel distance (km)", "", [0, 5, 10, 15], [0, 0.05, 0.10, 0.15, 0.20])
    s.text(x, y - 11, "Load imbalance", 7, BLACK, "left")
    points = [
        ("Nearest Eligible", 5.64871, 0.17296, "circle"),
        ("Current Score", 8.91904, 0.19391, "square"),
        ("Predictive Demand-Aware", 13.25474, 0.09942, "triangle"),
    ]
    for name, distance, imbalance, marker in points:
        xx = x + distance / 15 * w
        yy = y + h - imbalance / 0.22 * h
        if marker == "circle":
            s.circle(xx, yy, 4, WHITE, BLACK, 1)
            s.text(xx + 6, yy - 6, "Nearest", 6.5, BLACK)
            s.text(xx + 6, yy + 2, "5.6487 km; 0.1730", 5.2, MID)
        elif marker == "square":
            s.rect(xx - 4, yy - 4, 8, 8, LIGHT, BLACK, 1)
            s.text(xx + 6, yy + 10, "Current", 6.5, BLACK)
            s.text(xx + 6, yy + 18, "8.9190 km; 0.1939", 5.2, MID)
        else:
            s.polygon([(xx, yy - 5), (xx - 5, yy + 4), (xx + 5, yy + 4)], MID, BLACK, 1)
            s.text(xx - 6, yy + 14, "Predictive", 6.5, BLACK, "right")
            s.text(xx - 6, yy + 22, "13.2547 km; 0.0994", 5.2, MID, "right")
    s.text(126, 205, "Lower is better on both axes.", 7, BLACK, "center")
    s.text(126, 218, "Predictive reduces imbalance at greater travel distance.", 6.5, MID, "center")
    return s


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RESULTS / "raw_results.csv")
    summary = pd.read_csv(RESULTS / "summary_results.csv")
    config = json.loads((RESULTS / "experiment_config.json").read_text(encoding="utf-8"))

    overall = raw.groupby("strategy", as_index=False).mean(numeric_only=True).set_index("strategy")
    required = {
        "Predictive Demand-Aware": (13.254742, 0.099420),
        "Current Score": (8.919043, 0.193911),
        "Nearest Eligible": (5.648709, 0.172965),
    }
    for strategy, (distance, imbalance) in required.items():
        assert math.isclose(float(overall.loc[strategy, "avg_distance_km"]), distance, rel_tol=0, abs_tol=1e-6)
        assert math.isclose(float(overall.loc[strategy, "load_imbalance"]), imbalance, rel_tol=0, abs_tol=1e-6)

    final_metrics = {r["target"]: r for r in config["forecast_metrics"] if r["period"] == "final"}
    assert math.isclose(final_metrics["patient_demand"]["r2"], 0.6747448730470522, abs_tol=1e-9)
    assert math.isclose(final_metrics["bed_demand"]["r2"], 0.9794897645537606, abs_tol=1e-9)
    metrics = {
        "patient_demand": final_metrics["patient_demand"],
        "bed_demand": final_metrics["bed_demand"],
    }

    render(figure_framework(), "fig1_framework.pdf")
    render(figure_forecasting(metrics), "fig2_forecasting.pdf")
    render(figure_load_imbalance(summary), "fig3_load_imbalance_scenarios.pdf")
    render(figure_tradeoff(overall), "fig4_distance_imbalance_tradeoff.pdf")
    print("Created four final PDFs and PNG previews from frozen V2 outputs.")


if __name__ == "__main__":
    main()
