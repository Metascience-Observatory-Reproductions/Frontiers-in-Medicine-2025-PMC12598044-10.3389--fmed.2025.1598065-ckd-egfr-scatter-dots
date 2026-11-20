"""Print the HTML tables of the README's 'Published vs generated values' section from compare.csv
(run replay.py first).  Run:  python readme_tables.py"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "compare.csv", encoding="utf-8")))
pts = list(csv.DictReader(open(HERE / "Frontiers-in-Medicine-2025-PMC12598044-10.3389--fmed.2025.1598065-ckd-egfr-scatter-dots.csv", encoding="utf-8")))
g = lambda r: f"{float(r['generated']):.4f}"
p = lambda r: f"{float(r['published']):.4f}"




def emit(head_html, ncols, body):
    out = ["<table>", head_html]
    for r in body:
        out.append(f'<tr><td colspan="{ncols}">&hellip;</td></tr>' if r == "..." else "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
    out.append("</table>")
    print("\n".join(out) + "\n")


# Figure 7c
by = {}
for r in rows:
    if r["figure"] == "Figure 7c":
        by.setdefault(r["item"], {})[r["quantity"]] = r
items = list(by)
sel = items[:3] + ["..."] + items[-2:]
body = []
for it in sel:
    if it == "...":
        body.append("...")
        continue
    d = by[it]; i = int(it.split()[1]) - 1
    body.append([it.split()[1], p(d["eGFR"]), g(d["eGFR"]), p(d["Prediction Result"]), g(d["Prediction Result"]),
                 f"{float(pts[i]['colour_lo']):.2f} to {float(pts[i]['colour_hi']):.2f}", g(d["colour"])])
print("**Figure 7c** (dots in drawing order; `colour` = stretch of the colour bar with the dot's colour)\n")
emit('<tr><th rowspan="2">dot</th><th colspan="2">eGFR</th><th colspan="2">Prediction Result</th><th colspan="2">colour</th></tr>'
     '<tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>', 7, body)

# box plots
for fig, groups in (("Figure 7b", ["Low Risk"]), ("Figure 9b", ["Young", "Comorbid"])):
    rs = [r for r in rows if r["figure"] == fig and r["item"] in groups]
    body = [[r["item"], r["quantity"], p(r), g(r), r["diff"]] for r in rs]
    print(f"**{fig}** (box statistics read from the plot; only {', '.join(groups)} shown, all in `compare.csv`)\n")
    emit("<tr><th>group</th><th>statistic</th><th>published</th><th>generated</th><th>difference</th></tr>", 5, body)

rs = [r for r in rows if r["figure"] == "Figure 10f"]
body = [[r["item"].split()[1], p(r), g(r), r["diff"]] for r in rs[:3]] + ["..."] + [[r["item"].split()[1], p(r), g(r), r["diff"]] for r in rs[-2:]]
print("**Figure 10f** (vertices of the \"AUC Values\" line)\n")
emit("<tr><th>iteration</th><th>published AUC</th><th>generated</th><th>difference</th></tr>", 4, body)
