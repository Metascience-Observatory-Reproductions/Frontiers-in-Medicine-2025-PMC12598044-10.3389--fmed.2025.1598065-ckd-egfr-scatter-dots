"""Read the plotted dots of Figure 7c the box plots of Figures 7b and 9b and the "AUC Values" line of
Figure 10f of the article PDF and convert them to axis units.

Needs PyMuPDF (`pip install pymupdf`) and the article PDF saved as
sources/10.3389--fmed.2025.1598065.pdf (open access, not redistributed with this repository).
Writes:

  axes.csv     the tick marks of the panels (axis, PDF coordinate in pt, tick value)
  boxplot_stats.csv  every drawn statistic of the box plots of Figure 7b (page 10) and Figure 9b
               (page 11): whisker ends, box edges, median, outlier marks, with their PDF position (pt)
               and the value read off the panel's y axis
  <name>.csv   one row per plotted dot, in the order in which the PDF draws them: PDF x and y
               (centre of the dot's bounding box, pt), the two values read off the axes
               (eGFR, Prediction Result), the dot's fill colour (RGB 0-1) and the stretch of the
               colour bar (colour_lo to colour_hi, in colour-bar units) that has exactly that colour

How it works: every dot of the scatter is a filled circle (four Bezier curves, 4.47 pt wide) drawn
over a slightly larger black ring. The axes are calibrated from the vector tick marks drawn at the
bottom and the left of the panel (value = a + b * coordinate, least squares, largest residual
printed). The colour bar is an embedded 54 x 645 pixel image; its ten tick marks (-2.5 to 2)
calibrate the value of each pixel row, and the rows whose colour equals a dot's fill give that
dot's colour_lo and colour_hi. The red fitted line is the polyline drawn in red; its 100 vertices
are saved to fit_line.csv.

Figure 10f (page 14): the blue polyline of 100 vertices; its y axis is calibrated with the seven
ticks (0.82 to 0.94) at the left edge of the panel; written to stability_line.csv.

Box plots: each box is a rectangle (edges = 25th and 75th percentile), the median a line across it,
the whisker ends two short caps, and the outliers red '+' marks; their y position is converted
with the panel's own tick marks.

Run:  python extract_figure_points.py
"""

import csv
import sys
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3389--fmed.2025.1598065.pdf"
OUT = HERE / "Frontiers-in-Medicine-2025-PMC12598044-10.3389--fmed.2025.1598065-ckd-egfr-scatter-dots.csv"
AXES = HERE / "axes.csv"
LINE = HERE / "fit_line.csv"
BOXES = HERE / "boxplot_stats.csv"
STAB = HERE / "stability_line.csv"
PAGE = 10                       # 1-based page of Figure 7
X_TICK_VALUES = [-3, -2, -1, 0, 1, 2, 3]
Y_TICK_VALUES = [-3, -2, -1, 0, 1, 2]


def ticks_of(page):
    """x ticks: a path of short vertical lines at the panel's bottom edge; y ticks: short
    horizontal lines at its left edge (both 1.6 pt long, grey)."""
    xt = yt = None
    for d in page.get_drawings(extended=True):
        if d.get("type") != "s" or "rect" not in d or not d["items"]:
            continue
        pts = [(it[1], it[2]) for it in d["items"] if it[0] == "l"]
        vert = sorted({round(a.x, 2) for a, b in pts if abs(a.x - b.x) < 1e-6 and abs(a.y - b.y) < 2.0})
        horiz = sorted({round(a.y, 2) for a, b in pts if abs(a.y - b.y) < 1e-6 and abs(a.x - b.x) < 2.0})
        if len(vert) == len(X_TICK_VALUES) and max(vert) - min(vert) > 100 and 90 < min(vert) < 95:
            xt = vert
        if len(horiz) == len(Y_TICK_VALUES) and max(horiz) - min(horiz) > 100 and 270 < min(horiz) < 280 and d["rect"].x0 < 100:
            yt = sorted(horiz, reverse=True)       # first = lowest on the page = smallest value
    return xt, yt


def _items(d):
    """Path items as ('l', (x1, y1, x2, y2)) or ('re', (x0, y0, x1, y1))."""
    out = []
    for it in d["items"]:
        if it[0] == "l":
            out.append(("l", (it[1].x, it[1].y, it[2].x, it[2].y)))
        elif it[0] == "re":
            out.append(("re", (it[1].x0, it[1].y0, it[1].x1, it[1].y1)))
    return out


def boxplot_panel(page, axis_x, tick_values, box_colour, groups, figure):
    """Statistics of one box-plot panel. The y axis is a path whose first line is vertical at
    x = axis_x, followed by one short horizontal tick per value in tick_values (bottom to top; the
    panel may repeat them at its right edge).
    Boxes: the rectangles of the path in box_colour (one per group). Median: a horizontal line
    across each box (red, or in the box path). Caps: the two short horizontal lines of each group
    at the whisker ends. Outliers: red '+' marks (a vertical and a horizontal short line).
    Returns (rows, (a, b, tick_y)) with value = a + b * y_pt."""
    n = len(groups)
    paths = []
    for d in page.get_drawings(extended=True):
        if d.get("type") == "s" and "rect" in d and d.get("color"):
            paths.append((_items(d), d["color"]))
    tick_y = None
    for its, col in paths:
        if its and its[0][0] == "l" and abs(its[0][1][0] - axis_x) < 0.01 and abs(its[0][1][2] - axis_x) < 0.01:
            ticks = [it[1][1] for it in its[1:] if abs(it[1][1] - it[1][3]) < 1e-6 and abs(it[1][0] - axis_x) < 0.01]
            if len(ticks) == len(tick_values):
                tick_y = sorted(ticks, reverse=True)
    if tick_y is None:
        sys.exit(f"{figure}: y axis ticks not found")
    b, a = np.polyfit(tick_y, tick_values, 1)
    mid = lambda t: ((t[0] + t[2]) / 2, t[1])                  # centre x and y of a horizontal line
    boxes, medians, caps, plus = [], [], [], []
    red = lambda c: c[0] > 0.9 and c[1] < 0.1 and c[2] < 0.1
    for its, col in paths:
        kinds = [k for k, _ in its]
        if kinds.count("re") == n and np.allclose(col, box_colour, atol=0.01):
            boxes = sorted(t for k, t in its if k == "re")
            hl = [t for k, t in its if k == "l"]
            if len(hl) == 3 * n:                                # Fig 9b: caps then medians in the box path
                caps, medians = [mid(t) for t in hl[:2 * n]], [mid(t) for t in hl[2 * n:]]
        elif kinds == ["re"] * n and np.allclose(col, box_colour, atol=0.01):
            boxes = sorted(t for k, t in its)
        elif kinds == ["l"] * n and red(col):
            medians = [mid(t) for k, t in its]
        elif kinds == ["l"] * (2 * n) and col[0] < 0.1 and col[1] < 0.1 and col[2] < 0.1 and not caps \
                and all(abs(t[1] - t[3]) < 1e-6 for k, t in its):
            caps = [mid(t) for k, t in its]
        elif red(col) and len(its) % 2 == 0 and its:
            for (k1, t1), (k2, t2) in zip(its[::2], its[1::2]):
                v, h = (t1, t2) if abs(t1[0] - t1[2]) < 1e-6 else (t2, t1)
                plus.append((v[0], (h[1] + h[3]) / 2))
    if not (len(boxes) == n and len(medians) == n and len(caps) == 2 * n):
        sys.exit(f"{figure}: expected {n} boxes, medians and {2 * n} caps; found {len(boxes)}, {len(medians)}, {len(caps)}")
    out = []
    for g, name in enumerate(groups):
        x0, y0, x1, y1 = boxes[g]
        xc = (x0 + x1) / 2
        med = min(medians, key=lambda m: abs(m[0] - xc))[1]
        cg = sorted(caps, key=lambda c: abs(c[0] - xc))[:2]
        stats = [("whisker_low", max(c[1] for c in cg)), ("q1", y1), ("median", med), ("q3", y0),
                 ("whisker_high", min(c[1] for c in cg))]
        og = sorted((o[1] for o in plus if abs(o[0] - xc) < 5), reverse=True)           # ascending value
        stats = [("outlier_low", y) for y in og if y > med] + stats + [("outlier_high", y) for y in og if y < med]
        out += [{"figure": figure, "group": name, "statistic": s, "x_pt": f"{xc:.4f}", "y_pt": f"{y:.4f}",
                 "value": repr(float(a + b * y))} for s, y in stats]
    return out, (a, b, tick_y)


def stability_line(page):
    """Figure 10f: the 100 vertices of the blue 'AUC Values' line and the y axis calibration."""
    axis_x, vals = 396.84, [0.82, 0.84, 0.86, 0.88, 0.90, 0.92, 0.94]
    line = ticks = None
    for d in page.get_drawings(extended=True):
        if d.get("type") != "s" or "rect" not in d or not d.get("color"):
            continue
        its = _items(d)
        if its and its[0][0] == "l" and abs(its[0][1][0] - axis_x) < 0.01 and abs(its[0][1][2] - axis_x) < 0.01:
            t = [it[1][1] for it in its[1:] if abs(it[1][1] - it[1][3]) < 1e-6 and abs(it[1][0] - axis_x) < 0.01]
            if len(t) == len(vals):
                ticks = sorted(t, reverse=True)
        elif len(its) == 99 and np.allclose(d["color"], (0.0, 0.361, 0.757), atol=0.01) and d["rect"].x0 > 390:
            line = [(its[0][1][0], its[0][1][1])] + [(it[1][2], it[1][3]) for it in its]
    if ticks is None or line is None:
        sys.exit("Figure 10f line or ticks not found")
    b, a = np.polyfit(ticks, vals, 1)
    return [{"iteration": i + 1, "x_pt": f"{x:.4f}", "y_pt": f"{y:.4f}", "AUC": repr(float(a + b * y))}
            for i, (x, y) in enumerate(line)], (a, b, ticks, vals)


def colour_bar(doc, page):
    """Colour-bar pixel rows: (value of each row, RGB of each row). Ticks: ten short horizontal
    lines at the right edge of the bar, labelled -2.5, -2, ..., 2."""
    info = [im for im in page.get_image_info(xrefs=True) if (im["width"], im["height"]) == (54, 645)]
    if len(info) != 1:
        sys.exit("colour bar image not found")
    im = info[0]
    pix = fitz.Pixmap(doc, im["xref"])
    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3] / 255.0
    rgb = rgb.mean(axis=1)                                   # the bar has the same colour along each row
    ticks = []
    for d in page.get_drawings(extended=True):
        if d.get("type") == "s" and "rect" in d and len(d["items"]) == 11 and abs(d["rect"].x0 - 269.1) < 0.1:
            ticks = sorted(it[1].y for it in d["items"][1:])  # first item is the bar's edge
    if len(ticks) != 10:
        sys.exit("colour bar ticks not found")
    top, bottom = im["bbox"][1], im["bbox"][3]
    rows_y = top + (np.arange(pix.height) + 0.5) * (bottom - top) / pix.height
    b, a = np.polyfit(ticks, [2, 1.5, 1, 0.5, 0, -0.5, -1, -1.5, -2, -2.5], 1)
    return a + b * rows_y, rgb, (b, a, ticks)


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}: save the open-access article PDF there first")
    page = fitz.open(str(PDF))[PAGE - 1]
    xt, yt = ticks_of(page)
    if xt is None or yt is None:
        sys.exit("axis ticks of Figure 7c not found")
    bx, ax = np.polyfit(xt, X_TICK_VALUES, 1)
    by, ay = np.polyfit(yt, Y_TICK_VALUES, 1)
    print(f"eGFR = {ax:.6f} + {bx:.6f} * x_pt   (largest tick residual "
          f"{np.abs(ax + bx * np.array(xt) - X_TICK_VALUES).max():.2e})")
    print(f"Prediction Result = {ay:.6f} + {by:.6f} * y_pt   (largest tick residual "
          f"{np.abs(ay + by * np.array(yt) - Y_TICK_VALUES).max():.2e})")
    with open(AXES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["axis", "tick_pt", "tick_value"])
        for p, v in zip(xt, X_TICK_VALUES):
            w.writerow(["x (eGFR)", f"{p:.2f}", v])
        for p, v in zip(yt, Y_TICK_VALUES):
            w.writerow(["y (Prediction Result)", f"{p:.2f}", v])

    doc = fitz.open(str(PDF))
    cvals, crgb, (cb, ca, cticks) = colour_bar(doc, page)
    print(f"colour bar: value = {ca:.5f} + {cb:.6f} * y_pt; {len(cvals)} pixel rows, "
          f"{cvals.min():.4f} to {cvals.max():.4f}")
    rows, line = [], None
    order = 0
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "rect" not in d:
            continue
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "f" and ops == ["c"] * 4 and abs(r.width - 4.4746) < 0.02 and abs(r.height - r.width) < 0.01:
            order += 1
            x, y = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
            rows.append({"dot": order, "x_pt": f"{x:.5f}", "y_pt": f"{y:.5f}",
                         "eGFR": repr(float(ax + bx * x)), "Prediction Result": repr(float(ay + by * y)),
                         "fill_r": f"{d['fill'][0]:.3f}", "fill_g": f"{d['fill'][1]:.3f}",
                         "fill_b": f"{d['fill'][2]:.3f}"})
            dist = np.abs(crgb - np.array(d["fill"])).max(axis=1)       # the bar image is slightly compressed
            dist[:3] = dist[-3:] = 9.0                                  # edge rows blend with the frame
            best = int(dist.argmin())
            if dist[best] > 0.03:
                sys.exit(f"dot {order}: fill colour {d['fill']} not found in the colour bar")
            lo = hi = best                                              # run of rows with the same colour
            while lo > 0 and dist[lo - 1] <= dist[best] + 0.008:
                lo -= 1
            while hi < len(dist) - 1 and dist[hi + 1] <= dist[best] + 0.008:
                hi += 1
            same = np.arange(lo, hi + 1)
            rows[-1]["colour_lo"] = repr(float(cvals[same].min()))
            rows[-1]["colour_hi"] = repr(float(cvals[same].max()))
        elif d["type"] == "s" and ops.count("l") == len(ops) > 50 and d.get("color") and d["color"][0] > 0.9 and d["color"][1] < 0.1:
            line = d
    if len(rows) != 100 or line is None:
        sys.exit(f"expected 100 dots and the red line, found {len(rows)} dots, line {line is not None}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    pts = [line["items"][0][1]] + [it[2] for it in line["items"]]
    with open(LINE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["vertex", "x_pt", "y_pt", "eGFR", "Prediction Result"])
        for i, p in enumerate(pts, 1):
            w.writerow([i, f"{p.x:.4f}", f"{p.y:.4f}", repr(float(ax + bx * p.x)), repr(float(ay + by * p.y))])
    box_rows = []
    with open(AXES, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for pno, fig, ax_x, vals, colour, groups in (
                (10, "Figure 7b", 320.05, [0, 0.2, 0.4, 0.6, 0.8, 1.0], (0.0, 0.043, 0.765), ["Low Risk", "Medium Risk", "High Risk"]),
                (11, "Figure 9b", 323.25, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], (0.059, 0.361, 0.584),
                 ["Young", "Middle-aged", "Elderly", "Comorbid"])):
            rws, (ba0, ba1, tk) = boxplot_panel(fitz.open(str(PDF))[pno - 1], ax_x, vals, colour, groups, fig)
            box_rows += rws
            for p, v in zip(sorted(tk, reverse=True), vals):
                w.writerow([f"{fig} y", f"{p:.3f}", v])
            print(f"{fig}: value = {ba0:.6f} + {ba1:.6f} * y_pt; {len(rws)} statistics")
    stab, (sa, sb, st, sv) = stability_line(fitz.open(str(PDF))[13])
    with open(STAB, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(stab[0]))
        w.writeheader()
        w.writerows(stab)
    with open(AXES, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for p, v in zip(st, sv):
            w.writerow(["Figure 10f y", f"{p:.3f}", v])
    print(f"Figure 10f: AUC = {sa:.6f} + {sb:.6f} * y_pt; {len(stab)} vertices")
    with open(BOXES, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(box_rows[0]))
        w.writeheader()
        w.writerows(box_rows)
    print(f"wrote {OUT.name}: {len(rows)} dots; {LINE.name}: {len(pts)} vertices; {BOXES.name}: {len(box_rows)} "
          f"box statistics; {AXES.name}")


if __name__ == "__main__":
    main()
