"""Regenerate the plotted values of three panels of Chen, Huang & Chen, "Ensemble machine learning for
predicting renal function decline in chronic kidney disease: development and external validation",
Frontiers in Medicine 12 (2025), https://doi.org/10.3389/fmed.2025.1598065, from MATLAB's random
stream after rng(1) (and rng(42) for Figure 10f), and compare them with the values read out of the article PDF.

The programs MATLAB would run (draw numbers are 1-based in MATLAB, 0-based below):

    % Figure 9b (box plots of "Accuracy")                      uniform draws 0-399
    rng(1);
    accuracy = 0.7 + 0.3*rand(100, 4);       % columns: Young, Middle-aged, Elderly, Comorbid

    % Figure 7b and 7c                                         normal draws 4220-4819
    rng(1);
    randn(4220, 1);                          % 4,220 earlier draws, not identified
    low    = 0.2  + 0.10*randn(100, 1);      % 7b "Low Risk"     draws 4220-4319
    medium = 0.5  + 0.15*randn(100, 1);      % 7b "Medium Risk"  draws 4320-4419
    high   = 0.8  + 0.10*randn(100, 1);      % 7b "High Risk"    draws 4420-4519
    egfr   = randn(100, 1);                  % 7c x axis "eGFR"  draws 4520-4619
    colour = randn(100, 1);                  % 7c dot colour     draws 4620-4719
    noise  = randn(100, 1);                  %                   draws 4720-4819
    pred   = 0.5*egfr + 0.3*colour + 0.5*noise;               % 7c y axis "Prediction Result"

    % Figure 10f ("AUC Values" line of the stability analysis)  normal draws 0-99
    rng(42);
    auc = 0.89 + 0.02*randn(100, 1);

The published values are what the box plots and the scatter plot draw: the five numbers of each
box (whisker ends, quartiles, median) and its outlier marks, and the position and colour of each
dot, read from the article PDF by extract_figure_points.py (boxplot_stats.csv and
<name>.csv). Box statistics are MATLAB's boxplot: quartiles by interpolation at (i - 0.5)/n,
whiskers at the most extreme data within 1.5 interquartile ranges of the box, the rest outliers.

Tolerance: 0.01 pt of PDF coordinate (vector marks are stored to about 0.001 pt), converted to
axis units with each panel's own tick marks. The colour of a dot is compared with the colour bar:
the published value is the stretch of the bar with the dot's colour, and a draw matches when it
lies inside that stretch widened by 0.06 (the bar is a compressed image of a 256-colour map).

NumPy has no MATLAB randn, so `matlab_randn` rebuilds it (Marsaglia-Tsang ziggurat on the
Mersenne Twister words, as in MATLAB); `rand` is NumPy's RandomState(1).random_sample, which is
bit-identical to MATLAB's rand after rng(1).

Run:  python replay.py      (writes compare.csv; exits non-zero on any mismatch)
"""

import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
POINTS = HERE / "Frontiers-in-Medicine-2025-PMC12598044-10.3389--fmed.2025.1598065-ckd-egfr-scatter-dots.csv"
BOXES = HERE / "boxplot_stats.csv"
STAB = HERE / "stability_line.csv"
SEED = 1
SEED_10F = 42                                       # Figure 10f: AUC = 0.89 + 0.02 * randn(100, 1)
N = 100
PT = 0.01                                           # tolerance in PDF points
COLOUR_TOL = 0.06
# Figure 7b groups: (name, a, b, first draw of the randn stream); value = a + b * z
FIG7B = [("Low Risk", 0.2, 0.10, 4220), ("Medium Risk", 0.5, 0.15, 4320), ("High Risk", 0.8, 0.10, 4420)]
OFFSET_X, OFFSET_C, OFFSET_N = 4520, 4620, 4720     # Figure 7c: eGFR, colour, noise blocks
W_X, W_C, W_N = 0.5, 0.3, 0.5                       # pred = W_X*eGFR + W_C*colour + W_N*noise
FIG9B = ["Young", "Middle-aged", "Elderly", "Comorbid"]     # value = 0.7 + 0.3 * u, uniform draws 100*k ... 100*k + 99

# ---------------------------------------------------------------- MATLAB randn (ziggurat on MT19937)
R_TAIL = 3.6541528853610088        # start of the tail (Marsaglia & Tsang, 256 layers)


def _ziggurat_tables():
    M = 2.0 ** 52
    v = R_TAIL * math.exp(-R_TAIL ** 2 / 2) + math.sqrt(math.pi / 2) * math.erfc(R_TAIL / math.sqrt(2))
    w, k, f = [0.0] * 256, [0.0] * 256, [0.0] * 256
    x1 = R_TAIL
    w[255], f[255] = x1 / M, math.exp(-0.5 * x1 * x1)
    k[0], w[0], f[0] = int(x1 * f[255] / v * M), v / f[255] / M, 1.0
    for i in range(254, 0, -1):
        x = math.sqrt(-2 * math.log(v / x1 + f[i + 1]))
        k[i + 1], w[i], f[i] = int(x / x1 * M), x / M, math.exp(-0.5 * x * x)
        x1 = x
    k[1] = 0.0
    return w, k, f


def matlab_randn(n, seed):
    """n draws of MATLAB's randn after rng(seed).  Per draw: two 32-bit words a, b;
    layer = (b >> 24) + 1 mod 256; mantissa = ((a >> 3) << 24 | b & 0xFFFFFF) - 2**52 (53 bits,
    signed); accepted when below the layer's bound, else a wedge test with one 53-bit uniform
    (two words) or, in the base layer, the tail algorithm (two uniforms per try)."""
    w, k, f = _ziggurat_tables()
    words = np.random.RandomState(seed).randint(0, 2 ** 32, size=int(n * 2.4) + 400, dtype=np.uint32)
    words = [int(x) for x in words]
    pos = 0

    def nxt():
        nonlocal pos
        pos += 1
        return words[pos - 1]

    def u53():
        a, b = nxt() >> 5, nxt() >> 6
        return (a * 67108864.0 + b) / 9007199254740992.0

    out = np.empty(n)
    for j in range(n):
        while True:
            a, b = nxt(), nxt()
            layer = ((b >> 24) + 1) & 255
            q = (((a >> 3) << 24) | (b & 0xFFFFFF)) - 2 ** 52
            x = q * w[layer]
            if abs(q) < k[layer]:
                break
            if layer == 0:                                   # tail
                while True:
                    xx, yy = -math.log(u53()) / R_TAIL, -math.log(u53())
                    if yy + yy >= xx * xx:
                        break
                x = (R_TAIL + xx) if q > 0 else -(R_TAIL + xx)
                break
            if f[layer] + u53() * (f[layer - 1] - f[layer]) < math.exp(-0.5 * x * x):
                break
        out[j] = x
    return out


def box_stats(w):
    """MATLAB boxplot statistics of the sample w, as (name, value) pairs in ascending order."""
    s = np.sort(w)
    n = len(s)
    q1, med, q3 = (float(np.interp(p / 100 * n + 0.5, np.arange(1, n + 1), s)) for p in (25, 50, 75))
    lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    inside = s[(s >= lo) & (s <= hi)]
    return ([("outlier_low", float(v)) for v in s[s < lo]] + [("whisker_low", float(inside[0])), ("q1", q1),
            ("median", med), ("q3", q3), ("whisker_high", float(inside[-1]))] +
            [("outlier_high", float(v)) for v in s[s > hi]])


def generate():
    """Everything the recipe produces, keyed like the published values."""
    z = matlab_randn(OFFSET_N + N, SEED)
    u = np.random.RandomState(SEED).random_sample(4 * N)
    egfr, colour = z[OFFSET_X:OFFSET_X + N], z[OFFSET_C:OFFSET_C + N]
    noise = z[OFFSET_N:OFFSET_N + N]
    gen = {"7c": (egfr, colour, W_X * egfr + W_C * colour + W_N * noise)}
    gen["7b"] = {name: box_stats(a + b * z[s:s + N]) for name, a, b, s in FIG7B}
    gen["9b"] = {name: box_stats(0.7 + 0.3 * u[k * N:(k + 1) * N]) for k, name in enumerate(FIG9B)}
    gen["10f"] = 0.89 + 0.02 * matlab_randn(N, SEED_10F)
    return gen


def fmt(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    gen = generate()
    out, bad = [], 0
    counts = {}

    def add(fig, item, quantity, draws, pub, g, tol):
        nonlocal bad
        d = pub - g
        out.append({"figure": fig, "item": item, "quantity": quantity, "draws": draws, "published": repr(pub),
                    "generated": repr(g), "diff": fmt(d), "tolerance": f"{tol:.2e}"})
        ok = abs(d) <= tol
        counts.setdefault((fig, quantity.split(" ")[0]), []).append(ok)
        bad += not ok

    # ---- Figure 7c: eGFR, Prediction Result, colour of the 100 dots
    rows = list(csv.DictReader(open(POINTS, encoding="utf-8")))
    px = np.array([float(r["x_pt"]) for r in rows]); ex = np.array([float(r["eGFR"]) for r in rows])
    py = np.array([float(r["y_pt"]) for r in rows]); ey = np.array([float(r["Prediction Result"]) for r in rows])
    sx, sy = np.polyfit(px, ex, 1)[0], np.polyfit(py, ey, 1)[0]           # axis units per pt (exactly linear)
    egfr, colour, pred = gen["7c"]
    for i, r in enumerate(rows):
        add("Figure 7c", f"dot {i + 1}", "eGFR", f"normal draw {OFFSET_X + i}", float(r["eGFR"]), float(egfr[i]), PT * abs(sx))
    for i, r in enumerate(rows):
        add("Figure 7c", f"dot {i + 1}", "Prediction Result", f"normal draws {OFFSET_X + i}, {OFFSET_C + i}, {OFFSET_N + i}",
            float(r["Prediction Result"]), float(pred[i]), PT * abs(sy))
    for i, r in enumerate(rows):
        lo, hi = float(r["colour_lo"]), float(r["colour_hi"])
        add("Figure 7c", f"dot {i + 1}", "colour", f"normal draw {OFFSET_C + i}", (lo + hi) / 2, float(colour[i]),
            (hi - lo) / 2 + COLOUR_TOL)

    # ---- Figures 7b and 9b: box statistics
    pub = list(csv.DictReader(open(BOXES, encoding="utf-8")))
    for key, fig, groups in (("7b", "Figure 7b", [g[0] for g in FIG7B]), ("9b", "Figure 9b", FIG9B)):
        rr = [r for r in pub if r["figure"] == fig]
        scale = abs(np.polyfit([float(r["y_pt"]) for r in rr], [float(r["value"]) for r in rr], 1)[0])
        for k, name in enumerate(groups):
            pr = [r for r in rr if r["group"] == name]
            gs = gen[key][name]
            if [r["statistic"] for r in pr] != [g[0] for g in gs]:
                print(f"{fig} {name}: drawn statistics {[r['statistic'] for r in pr]} differ from generated {[g[0] for g in gs]}")
                bad += 1
                continue
            draws = (f"normal draws {dict((g[0], g[3]) for g in FIG7B)[name]}-{dict((g[0], g[3]) for g in FIG7B)[name] + N - 1}"
                     if key == "7b" else f"uniform draws {k * N}-{k * N + N - 1}")
            for j, (r, (stat, gv)) in enumerate(zip(pr, gs)):
                add(fig, name, stat, draws, float(r["value"]), gv, PT * scale)

    # ---- Figure 10f: the 100 vertices of the "AUC Values" line
    st = list(csv.DictReader(open(STAB, encoding="utf-8")))
    s10 = abs(np.polyfit([float(r["y_pt"]) for r in st], [float(r["AUC"]) for r in st], 1)[0])
    for i, r in enumerate(st):
        add("Figure 10f", f"iteration {r['iteration']}", "AUC", f"normal draw {i} (rng({SEED_10F}))", float(r["AUC"]),
            float(gen["10f"][i]), PT * s10)

    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    def line(fig, q, text):
        ok = counts[(fig, q)]
        return f"{fig} {text}: {sum(ok)} of {len(ok)}"
    d7x = max(abs(float(r["published"]) - float(r["generated"])) for r in out if r["quantity"] == "eGFR")
    print(line("Figure 7c", "eGFR", f"eGFR, x axis (draws {OFFSET_X}-{OFFSET_X + N - 1}; largest difference {d7x:.1e} units = {d7x / abs(sx):.4f} pt)"))
    print(line("Figure 7c", "Prediction", "Prediction Result, y axis (0.5*eGFR + 0.3*colour + 0.5*noise)"))
    print(line("Figure 7c", "colour", f"dot colours (inside the colour-bar stretch +/-{COLOUR_TOL})"))
    for fig in ("Figure 7b", "Figure 9b"):
        ok = [c for (f, q), v in counts.items() if f == fig for c in v]
        print(f"{fig} box statistics (whiskers, quartiles, median, outliers): {sum(ok)} of {len(ok)}")
    ok = counts[("Figure 10f", "AUC")]
    print(f"Figure 10f AUC line, 100 vertices (rng({SEED_10F}), 0.89 + 0.02*randn): {sum(ok)} of {len(ok)}")
    allok = [c for v in counts.values() for c in v]
    print(f"{sum(allok)} of {len(allok)} plotted values reproduced")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
