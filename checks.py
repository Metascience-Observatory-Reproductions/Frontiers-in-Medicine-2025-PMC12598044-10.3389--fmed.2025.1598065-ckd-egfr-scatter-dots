"""Consistency checks that need no random-number generator beyond the recipe itself.

Reads the CSV files written by extract_figure_points.py (values read from the article PDF) and
compare.csv, and prints numbered observations. NumPy only.  Run:  python checks.py
"""
import csv
from pathlib import Path

import numpy as np

import replay

HERE = Path(__file__).resolve().parent
pts = list(csv.DictReader(open(replay.POINTS, encoding="utf-8")))
box = list(csv.DictReader(open(replay.BOXES, encoding="utf-8")))
stab = list(csv.DictReader(open(replay.STAB, encoding="utf-8")))
axes = list(csv.DictReader(open(HERE / "axes.csv", encoding="utf-8")))
line = list(csv.DictReader(open(HERE / "fit_line.csv", encoding="utf-8")))
cmp_ = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
f = lambda rows, k: np.array([float(r[k]) for r in rows])
gen = replay.generate()
z = replay.matlab_randn(replay.OFFSET_N + replay.N, replay.SEED)
N = replay.N

print("1. Axis calibration (tick marks read from the PDF, value = a + b * pt, least squares):")
for name in dict.fromkeys(r["axis"] for r in axes):
    t = [r for r in axes if r["axis"] == name]
    b, a = np.polyfit(f(t, "tick_pt"), f(t, "tick_value"), 1)
    print(f"   {name}: {len(t)} ticks, {abs(b) ** -1:.2f} pt per unit, largest residual "
          f"{np.abs(a + b * f(t, 'tick_pt') - f(t, 'tick_value')).max():.1e} units")

print("2. One program, in order: the six randn blocks of Figures 7b and 7c are consecutive.")
blocks = [("7b Low Risk", 4220), ("7b Medium Risk", 4320), ("7b High Risk", 4420), ("7c eGFR", 4520), ("7c colour", 4620), ("7c noise", 4720)]
print("   " + ", ".join(f"{n}: {s}-{s + N - 1}" for n, s in blocks) + f" -> {blocks[-1][1] + N - blocks[0][1]} draws, no gap; "
      "the 4,220 draws before the first block match no plotted mark found in the PDF (see README, Not explained).")

x = f(pts, "eGFR"); y = f(pts, "Prediction Result")
egfr, colour, noise = z[4520:4620], z[4620:4720], z[4720:4820]
A = np.column_stack([np.ones(N), x, colour, noise])
coef = np.linalg.lstsq(A, y, rcond=None)[0]
print(f"3. Figure 7c, free fit of the published y on eGFR and the next two draw blocks: intercept {coef[0]:+.5f}, "
      f"coefficients {coef[1]:.4f}, {coef[2]:.4f}, {coef[3]:.4f}; residual sd {np.std(y - A @ coef):.1e} "
      "(round constants 0, 0.5, 0.3, 0.5 are used in the recipe).")

print("4. Round constants of the box-plot groups (free least-squares fit of the five published box numbers on the "
      "generated standard draws; recipe constants in brackets):")
for fig, key, groups in (("Figure 7b", "7b", [g[0] for g in replay.FIG7B]), ("Figure 9b", "9b", replay.FIG9B)):
    for name in groups:
        pub = np.array([float(r["value"]) for r in box if r["figure"] == fig and r["group"] == name])
        std = np.array([v for _, v in gen[key][name]])           # a + b*draw already; refit against the draws
        if key == "7b":
            a0, b0 = [(g[1], g[2]) for g in replay.FIG7B if g[0] == name][0]
            draws = (std - a0) / b0
        else:
            a0, b0 = 0.7, 0.3
            draws = (std - a0) / b0
        b, a = np.polyfit(draws, pub, 1)
        print(f"   {fig} {name}: a = {a:.4f}, b = {b:.4f}  [{a0}, {b0}], {len(pub)} numbers")
pub = f(stab, "AUC")
d10 = (gen["10f"] - 0.89) / 0.02
b, a = np.polyfit(d10, pub, 1)
print(f"   Figure 10f: a = {a:.4f}, b = {b:.4f}  [0.89, 0.02], 100 vertices")

print("5. Figure 7c: the red line is the least-squares fit of the plotted dots, evaluated at 100 points from the smallest to the largest eGFR.")
lx, ly = f(line, "eGFR"), f(line, "Prediction Result")
p = np.polyfit(x, y, 1)
print(f"   dots: Prediction Result = {p[1]:+.4f} + {p[0]:.4f} * eGFR (r = {np.corrcoef(x, y)[0, 1]:.3f}); largest distance of the 100 line "
      f"vertices from this fit {np.abs(np.polyval(p, lx) - ly).max():.1e} units; line runs {lx[0]:.4f} to {lx[-1]:.4f}, dots {x.min():.4f} to {x.max():.4f}.")

lo, hi = f(pts, "colour_lo"), f(pts, "colour_hi")
print(f"6. Figure 7c colour draws range {colour.min():.4f} to {colour.max():.4f}; the colour bar's pixel rows span "
      f"-2.7628 to 2.4264 (extract_figure_points.py), i.e. the colour axis limits equal the smallest and largest draw to within "
      f"one pixel row (0.008); the dots' colour stretches cover {lo.min():.3f} to {hi.max():.3f}.")

print("7. How specific is each match? Start positions (of 12,000, window n = 100) whose box numbers, with the recipe's constants, "
      "all lie within the tolerance of the published ones (whisker ends, quartiles, median and outliers):")
zz = replay.matlab_randn(12000, 1)
uu = np.random.RandomState(1).random_sample(12000)
for fig, groups, streams, consts in (
        ("Figure 7b", [g[0] for g in replay.FIG7B], {"randn": zz}, {g[0]: (g[1], g[2]) for g in replay.FIG7B}),
        ("Figure 9b", replay.FIG9B, {"rand": uu}, {g: (0.7, 0.3) for g in replay.FIG9B})):
    rows = [r for r in box if r["figure"] == fig]
    tol = replay.PT * abs(np.polyfit(f(rows, "y_pt"), f(rows, "value"), 1)[0])
    for name in groups:
        pub = np.array([float(r["value"]) for r in rows if r["group"] == name])
        a0, b0 = consts[name]
        for sname, st in streams.items():
            hits = []
            for s0 in range(0, 12000 - N):
                g = [v for _, v in replay.box_stats(a0 + b0 * st[s0:s0 + N])]
                if len(g) == len(pub) and np.abs(np.array(g) - pub).max() <= tol:
                    hits.append(s0)
            print(f"   {fig} {name}: {sname} window starts matching: {hits}")

pub10 = f(stab, "AUC")
m, sd = pub10.mean(), pub10.std(ddof=1)
print(f"8. Figure 10f vertices: mean {m:.4f}, SD {sd:.4f}, range {pub10.min():.4f} to {pub10.max():.4f}; "
      f"mean +/- 2 SD = {m - 2 * sd:.4f} and {m + 2 * sd:.4f}. The text (Model stability analysis results) says "
      f"\"The AUC stability of the model is 0.87 ± 0.02\"; the stability line is drawn from rng(42) draws "
      f"{0.89} + {0.02}*z, and the main text gives the ensemble AUC as 0.89.")

tol_ratio = max(abs(float(r["published"]) - float(r["generated"])) / float(r["tolerance"]) for r in cmp_ if r["quantity"] != "colour")
print(f"9. Largest |published - generated| / tolerance over all {len([r for r in cmp_ if r['quantity'] != 'colour'])} non-colour values: {tol_ratio:.2f} "
      f"(tolerance 0.01 pt of PDF coordinate).")


kit = HERE / "rngdetect_replay_kit" / "matlab_matlab_normal_seed1_4520-4619.txt"
if kit.exists():
    ex = np.loadtxt(kit)
    print(f"10. replay.py's randn vs MATLAB's own randn draws 4520-4619 after rng(1) (exported into the replay kit): "
          f"largest difference {np.abs(ex - egfr).max():.1e}.")
else:
    print("10. (replay kit not present: comparison with MATLAB's exported draws skipped)")
