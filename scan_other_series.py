"""Look for the same stream (MATLAB rng(1): randn and rand) in every other plotted series of the
article PDF, not only in Figure 7c.

A series is a list of coordinates in drawing order: the x or y centres of a family of identical
filled markers (at least 8, same size), the vertices of a polyline (at least 8), the left edges
and heights of a family of filled rectangles (at least 8). Each series is correlated with every
window of the first 12,000 draws of randn and of rand after rng(1); a hit is |r| > 0.98 for a series of at least 20 values (shorter series reach
|r| > 0.98 by chance somewhere in 12,000 draws and are listed without a verdict). A
series that is an affine image of a window of the stream (as the dots of Figure 7c are) gives
|r| of 1. Output: screen/other_series_scan.txt (also printed).

Needs PyMuPDF and sources/10.3389--fmed.2025.1598065.pdf.   Run:  python scan_other_series.py
"""

import sys
from collections import defaultdict
from pathlib import Path

import fitz
import numpy as np

from replay import matlab_randn

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3389--fmed.2025.1598065.pdf"
NDRAW = 12000
MIN_LEN = 8
HIT = 0.98
HIT_LEN = 20


def series_of_page(page):
    markers, rects, out = defaultdict(list), defaultdict(list), []
    for d in page.get_drawings(extended=True):
        if d.get("type") in ("clip", "group") or "rect" not in d:
            continue
        r, ops = d["rect"], [it[0] for it in d["items"]]
        if d["type"] == "s" and ops.count("l") == len(ops) and len(ops) >= MIN_LEN:
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            out.append(("polyline x", [p.x for p in pts]))
            out.append(("polyline y", [p.y for p in pts]))
        elif d["type"] in ("f", "fs") and ops.count("c") >= 4 and r.width < 12 and abs(r.width - r.height) < 0.3:
            markers[(round(r.width, 1), tuple(round(v, 2) for v in (d.get("fill") or ())))].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
            markers[(round(r.width, 1), "any")].append(((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2))
        elif d["type"] == "f" and ops == ["re"] and r.width > 1 and r.height > 0.3:
            rects[(round(r.width, 1), tuple(round(v, 2) for v in (d.get("fill") or ())))].append((r.x0, r.y0, r.y1))
    for (size, fill), pts in markers.items():
        if len(pts) >= MIN_LEN:
            out.append((f"markers {size} pt {fill} x", [p[0] for p in pts]))
            out.append((f"markers {size} pt {fill} y", [p[1] for p in pts]))
    for (size, fill), pts in rects.items():
        if len(pts) >= MIN_LEN:
            out.append((f"bars {size} pt {fill} x", [p[0] for p in pts]))
            out.append((f"bars {size} pt {fill} top", [p[1] for p in pts]))
            out.append((f"bars {size} pt {fill} bottom", [p[2] for p in pts]))
    return out


def best_window(t, s):
    n = len(t)
    if np.ptp(t) == 0:
        return 0.0, -1
    t = (t - t.mean()) / t.std()
    win = np.lib.stride_tricks.sliding_window_view(s, n)
    best = (0.0, -1)
    for a in range(0, len(win), 2000):
        w = win[a:a + 2000]
        r = (w - w.mean(axis=1, keepdims=True)) @ t / (n * w.std(axis=1))
        i = int(np.abs(r).argmax())
        if abs(r[i]) > abs(best[0]):
            best = (float(r[i]), a + i)
    return best


def main():
    if not PDF.exists():
        sys.exit(f"missing {PDF}")
    streams = {"randn": matlab_randn(NDRAW, 1),
               "rand": np.random.RandomState(1).random_sample(NDRAW)}
    doc = fitz.open(str(PDF))
    lines, n_series, n_hit = [], 0, 0
    for pno, page in enumerate(doc, 1):
        for name, vals in series_of_page(page):
            t = np.asarray(vals, dtype=float)
            n_series += 1
            best = {k: best_window(t, s) for k, s in streams.items()}
            hit = {k: v for k, v in best.items() if abs(v[0]) > HIT and len(t) >= HIT_LEN}
            n_hit += bool(hit)
            lines.append(f"page {pno:2d}  {name:55s} n={len(t):4d}  " +
                         "  ".join(f"{k}: r={v[0]:+.3f} @ {v[1]}" for k, v in best.items()) + ("   <-- HIT" if hit else ""))
    text = "\n".join(lines) + f"\n\n{n_series} series from {len(doc)} pages; {n_hit} with |r| > {HIT} (series of at least {HIT_LEN}) against a window of rng(1) randn or rand\n"
    (HERE / "screen").mkdir(exist_ok=True)
    (HERE / "screen" / "other_series_scan.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
