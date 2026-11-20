"""Overlay the generated values on Figures 7, 9 and 10 of the article PDF.

For each figure: left, the figure as published; right, the same crop with
  - a red ring around every plotted mark that replay.py reproduces (a scatter dot of Figure 7c, a
    box statistic of Figures 7b and 9b: whisker end, box edge, median, outlier; a vertex of the
    line of Figure 10f),
  - a black + at the generated value, at the mark's own position on the other axis,
  - a grey ring around every extracted mark that is not reproduced (none here),
  - a label on each reproduced group with its stream positions and constants.
Figure 7c's dot colours are not drawn (see compare.csv).

Writes overlays/figure_7_overlay.png, figure_9_overlay.png, figure_10_overlay.png and a close-up
overlays/figure_7_zoom_scatter.png. Needs PyMuPDF, NumPy and matplotlib; run replay.py first (it
writes compare.csv). Markers come from compare.csv and the CSV files of extract_figure_points.py.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3389--fmed.2025.1598065.pdf"
POINTS = HERE / "Frontiers-in-Medicine-2025-PMC12598044-10.3389--fmed.2025.1598065-ckd-egfr-scatter-dots.csv"
OUT = HERE / "overlays"
ZOOM = 6                      # render scale (pixels per pt)
RED = "#d62728"

FIGURES = {   # name: (page, crop in pt, group labels: group -> text)
    "7": (10, (50, 75, 548, 420), "rng(1), randn"),
    "9": (11, (50, 78, 548, 406), "rng(1), rand"),
    "10": (14, (385, 222, 522, 299), "rng(42), randn"),
}
LABELS = {
    ("Figure 7b", "Low Risk"): "draws 4220-4319\n0.2 + 0.1 z",
    ("Figure 7b", "Medium Risk"): "draws 4320-4419\n0.5 + 0.15 z",
    ("Figure 7b", "High Risk"): "draws 4420-4519\n0.8 + 0.1 z",
    ("Figure 9b", "Young"): "draws 0-99\n0.7+0.3u",
    ("Figure 9b", "Middle-aged"): "draws 100-199\n0.7+0.3u",
    ("Figure 9b", "Elderly"): "draws 200-299\n0.7+0.3u",
    ("Figure 9b", "Comorbid"): "draws 300-399\n0.7+0.3u",
    ("Figure 10f", "line"): "draws 0-99, seed 42\n0.89 + 0.02 z",
}
TITLES = {"7": "Figure 7: {n} of {m} marks reproduced by MATLAB rng(1); randn",
          "9": "Figure 9: {n} of {m} marks reproduced by MATLAB rng(1); rand",
          "10": "Figure 10f: {n} of {m} marks reproduced by MATLAB rng(42); randn"}


def render(page, clip):
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def inverse_fit(pts, vals):
    """y_pt as a function of value (the axis is linear)."""
    a, b = np.polyfit(vals, pts, 1)
    return lambda v: a * v + b


def load_marks():
    """One dict per plotted mark: figure, group, position (pt), generated position (pt), reproduced."""
    cmp_rows = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
    ok = lambda r: abs(float(r["published"]) - float(r["generated"])) <= float(r["tolerance"])
    marks = []
    # Figure 7c dots: eGFR (x) and Prediction Result (y) of each dot, both reproduced
    pts = list(csv.DictReader(open(POINTS, encoding="utf-8")))
    xs = np.array([float(r["x_pt"]) for r in pts]); ys = np.array([float(r["y_pt"]) for r in pts])
    x_of = inverse_fit(xs, [float(r["eGFR"]) for r in pts]); y_of = inverse_fit(ys, [float(r["Prediction Result"]) for r in pts])
    cx = {r["item"]: r for r in cmp_rows if r["figure"] == "Figure 7c" and r["quantity"] == "eGFR"}
    cy = {r["item"]: r for r in cmp_rows if r["figure"] == "Figure 7c" and r["quantity"] == "Prediction Result"}
    for i, p in enumerate(pts, 1):
        a, b = cx[f"dot {i}"], cy[f"dot {i}"]
        marks.append({"fig": "7", "panel": "Figure 7c", "group": "dots", "x": xs[i - 1], "y": ys[i - 1],
                      "gx": x_of(float(a["generated"])), "gy": y_of(float(b["generated"])), "ok": ok(a) and ok(b),
                      "diff": max(abs(float(a["diff"])) / abs(np.polyfit(xs, [float(r["eGFR"]) for r in pts], 1)[0]),
                                  abs(float(b["diff"])) / abs(np.polyfit(ys, [float(r["Prediction Result"]) for r in pts], 1)[0]))})
    # box statistics
    bx = list(csv.DictReader(open(HERE / "boxplot_stats.csv", encoding="utf-8")))
    for fig, panel, fignum in (("Figure 7b", "Figure 7b", "7"), ("Figure 9b", "Figure 9b", "9")):
        rows = [r for r in bx if r["figure"] == fig]
        comp = [r for r in cmp_rows if r["figure"] == fig]
        y_of = inverse_fit([float(r["y_pt"]) for r in rows], [float(r["value"]) for r in rows])
        sc = abs(np.polyfit([float(r["y_pt"]) for r in rows], [float(r["value"]) for r in rows], 1)[0])
        for r, c in zip(rows, comp):
            assert r["group"] == c["item"] and r["statistic"] == c["quantity"]
            marks.append({"fig": fignum, "panel": panel, "group": r["group"], "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                          "gx": float(r["x_pt"]), "gy": y_of(float(c["generated"])), "ok": ok(c),
                          "diff": abs(float(c["diff"])) / sc})
    # Figure 10f line vertices
    st = list(csv.DictReader(open(HERE / "stability_line.csv", encoding="utf-8")))
    comp = [r for r in cmp_rows if r["figure"] == "Figure 10f"]
    y_of = inverse_fit([float(r["y_pt"]) for r in st], [float(r["AUC"]) for r in st])
    sc = abs(np.polyfit([float(r["y_pt"]) for r in st], [float(r["AUC"]) for r in st], 1)[0])
    for r, c in zip(st, comp):
        marks.append({"fig": "10", "panel": "Figure 10f", "group": "line", "x": float(r["x_pt"]), "y": float(r["y_pt"]),
                      "gx": float(r["x_pt"]), "gy": y_of(float(c["generated"])), "ok": ok(c), "diff": abs(float(c["diff"])) / sc})
    return marks


def draw(ax, marks, small=False):
    good = [m for m in marks if m["ok"]]
    bad = [m for m in marks if not m["ok"]]
    s_ring, s_plus = (30, 14) if not small else (90, 60)
    if bad:
        ax.scatter([m["x"] for m in bad], [m["y"] for m in bad], s=s_ring, facecolors="none", edgecolors="0.55", linewidths=0.7)
    ax.scatter([m["x"] for m in good], [m["y"] for m in good], s=s_ring, facecolors="none", edgecolors=RED, linewidths=0.9)
    ax.scatter([m["gx"] for m in good], [m["gy"] for m in good], s=s_plus, marker="+", color="black", linewidths=0.8)


def main():
    OUT.mkdir(exist_ok=True)
    marks = load_marks()
    doc = fitz.open(str(PDF))
    for fig, (pno, box, _) in FIGURES.items():
        page = doc[pno - 1]
        clip = fitz.Rect(*box)
        img = render(page, clip)
        fm = [m for m in marks if m["fig"] == fig]
        n_ok = sum(m["ok"] for m in fm)
        w_in = 6.0 * clip.width / clip.height * (1 if fig == "7" else 0.75)
        w_in = max(w_in, 4.5)
        h_in = w_in * clip.height / clip.width
        f_, axes = plt.subplots(1, 2, figsize=(2 * w_in * 0.75, h_in * 0.75 + 1.1), dpi=220)
        for ax in axes:
            ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
            ax.set_xlim(clip.x0, clip.x1); ax.set_ylim(clip.y1, clip.y0); ax.axis("off")
        axes[0].set_title(f"Figure {fig} as published", fontsize=10)
        axes[1].set_title(TITLES[fig].format(n=n_ok, m=len(fm)), fontsize=10)
        draw(axes[1], fm)
        groups = {}
        for m in fm:
            groups.setdefault((m["panel"], m["group"]), []).append(m)
        for (panel, group), ms in groups.items():
            label = LABELS.get((panel, group))
            if panel == "Figure 7c":
                axes[1].annotate("dots: draws 4520-4619 (eGFR z)\ny = 0.5 z + 0.3 c + 0.5 n\n(c: 4620-4719, n: 4720-4819)",
                                 (250, 394), fontsize=5.5, color=RED, ha="right", va="bottom",
                                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.9))
            elif label:
                ytop = min(m["y"] for m in ms)
                ax_y = {"Figure 10f": min(m["y"] for m in ms) - 4}.get(panel, max(m["y"] for m in ms) + 6)
                if panel in ("Figure 7b",):
                    ax_y = 236
                if panel == "Figure 9b":
                    ax_y = 192
                axes[1].annotate(label, (np.mean([m["x"] for m in ms]) if panel != "Figure 10f" else 415, ax_y if panel != "Figure 10f" else 298.5), ha="center",
                                 va="top" if panel != "Figure 10f" else "bottom", fontsize=5.5 if panel != "Figure 9b" else 4.2, color=RED,
                                 bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=RED, lw=0.4, alpha=0.9))
        handles = [Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published mark, reproduced"),
                   Line2D([], [], ls="", marker="+", color="black", label="generated value"),
                   Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published mark, not reproduced")]
        f_.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
        f_.text(0.5, 0.075, f"largest |published - generated| in this figure: {max(m['diff'] for m in fm if m['ok']):.4f} pt "
                f"(tolerance 0.01 pt)", ha="center", fontsize=7.5, color="0.3")
        f_.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.13, wspace=0.03)
        f_.savefig(OUT / f"figure_{fig}_overlay.png", pil_kwargs={"optimize": True})
        plt.close(f_)

    # close-up of the densest part of the scatter
    dots = [m for m in marks if m["panel"] == "Figure 7c"]
    zc = fitz.Rect(150, 296, 215, 340)
    inside = [m for m in dots if zc.x0 <= m["x"] <= zc.x1 and zc.y0 <= m["y"] <= zc.y1]
    fz, axz = plt.subplots(figsize=(6, 6 * zc.height / zc.width + 0.6), dpi=150)
    axz.imshow(render(doc[9], zc), extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    draw(axz, inside, small=True)
    axz.set_xlim(zc.x0, zc.x1); axz.set_ylim(zc.y1, zc.y0); axz.axis("off")
    axz.set_title(f"Figure 7c close-up ({len(inside)} dots): red ring = published dot, black + = generated (eGFR, Prediction Result)", fontsize=6.5)
    fz.tight_layout()
    fz.savefig(OUT / "figure_7_zoom_scatter.png", pil_kwargs={"optimize": True})
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
