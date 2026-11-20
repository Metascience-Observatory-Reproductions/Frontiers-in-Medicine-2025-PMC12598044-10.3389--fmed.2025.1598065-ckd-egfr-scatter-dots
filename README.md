# Reproducing data in "Ensemble machine learning for predicting renal function decline in chronic kidney disease: development and external validation" with a random number generator

**Summary**

- 441 values plotted in four panels of the paper's figures equal the output of MATLAB's random stream: the 100 dots of the scatter in Figure 7c (x, y and colour: 300 values), the box plots of Figure 7b (21 numbers) and Figure 9b (20 numbers), and the 100 vertices of the "AUC Values" line of Figure 10f.
- The recipe uses round constants: `0.2 + 0.1z`, `0.5 + 0.15z`, `0.8 + 0.1z` (Figure 7b); `0.7 + 0.3u` (Figure 9b); `0.89 + 0.02z` with `rng(42)` (Figure 10f); and for Figure 7c, eGFR = z, colour = z', Prediction Result = `0.5z + 0.3z' + 0.5z''`.
- The paper presents the figures as results on its cohort ("data from 1,200 CKD patients") and says nothing about simulated, random or illustrative values; Figure 7c shows 100 dots.
- The six `randn` blocks of Figures 7b and 7c are consecutive draws 4220 to 4819 after `rng(1)`; Figure 9b is the first 400 `rand` draws after `rng(1)`.

## Paper

Hong Chen, Yuping Huang, Lizhen Chen. "Ensemble machine learning for predicting renal function decline in chronic kidney disease: development and external validation". *Frontiers in Medicine* 12 (2025), article 1598065. DOI: [10.3389/fmed.2025.1598065](https://doi.org/10.3389/fmed.2025.1598065). Europe PMC: [PMC12598044](https://europepmc.org/article/PMC/PMC12598044).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

The values are marks drawn in Figures 7, 9 and 10, read from the vector graphics of the article PDF (`extract_figure_points.py`; the PDF is not redistributed).

- Figure 7 caption: "Clinical risk interpretation and stratification. (a) Risk factors contribution; (b) prediction probability distribution; (c) features vs. prediction results; (d) risk stratification by subgroups."
- Results: "Figure 7c shows the scatter plot of risk features against predicted risk wherein the correlation was highly positive with the multicolored risk indicators representing the constructs of interest." and "The prediction probability distribution in Figure 7b was able to distinctly classify patients into three groups: low, medium, and high risk, which was very useful for personalized risk evaluation."
- Results: "The accuracy evaluation by strata reveals performance consistency across different patient subgroups" (Figure 9).
- Model stability analysis results: "The AUC stability of the model is 0.87 ± 0.02, with a coefficient of variation (CV) of only 2.3%, indicating that its predictive performance is highly consistent across multiple runs."
- Abstract (Methods): "The model was trained and validated on data from 1,200 CKD patients across multiple clinics, selected through stringent inclusion and exclusion criteria."
- Data availability: "The original contributions presented in the study are included in the article/Supplementary material, further inquiries can be directed to the corresponding author."

The paper names no software or random-number generator and has no sentence calling any plotted values simulated, random or illustrative.

## Finding

```matlab
% Figure 9b: accuracy of four age groups (box plots), 100 values each
rng(1);
accuracy = 0.7 + 0.3*rand(100, 4);   % Young, Middle-aged, Elderly, Comorbid

% Figures 7b and 7c
rng(1);
randn(4220, 1);                      % 4,220 earlier draws, purpose not identified
low    = 0.2 + 0.10*randn(100, 1);   % 7b Low Risk
medium = 0.5 + 0.15*randn(100, 1);   % 7b Medium Risk
high   = 0.8 + 0.10*randn(100, 1);   % 7b High Risk
egfr   = randn(100, 1);              % 7c x axis, eGFR
colour = randn(100, 1);              % 7c colour of each dot
noise  = randn(100, 1);
pred   = 0.5*egfr + 0.3*colour + 0.5*noise;   % 7c y axis, Prediction Result

% Figure 10f: the AUC line of the stability analysis
rng(42);
auc = 0.89 + 0.02*randn(100, 1);
```

- **Figure 7b.** Each box is MATLAB's `boxplot` of 100 values: whisker ends, quartiles, median and outlier marks (21 numbers over three groups) equal the box statistics of `a + b·z`, draws 4220-4319 (`0.2 + 0.1z`), 4320-4419 (`0.5 + 0.15z`) and 4420-4519 (`0.8 + 0.1z`).
- **Figure 7c.** The 100 dots, in drawing order: eGFR = draws 4520-4619; Prediction Result = `0.5·eGFR + 0.3·colour + 0.5·noise` with colour = draws 4620-4719 and noise = draws 4720-4819, no free constant (observation 3). Dot colour is compared with the colour bar and matches only to its resolution (0.06).
- **Figure 9b.** The first 400 uniform draws after `rng(1)`, as four columns of 100, are `0.7 + 0.3u`; the box statistics of the four age groups (20 numbers) equal those of the four columns.
- **Figure 10f.** Draws 0-99 of `randn` after `rng(42)`, as `0.89 + 0.02z`, equal the 100 vertices of the blue "AUC Values" line.
- The red line of Figure 7c is derived from the plotted dots (observation 5).
- The paper does not say these values were simulated or generated. Stream bookkeeping is under Technical notes.

Run `python replay.py` (NumPy only) or `octave --no-gui --quiet replay.m`. Both end with:

```
441 of 441 plotted values reproduced
```

## Published vs generated values

"Published" is the value read from the PDF at the position of the mark; "generated" is the recipe's output (`compare.csv` has the unrounded values and each tolerance, 0.01 pt of PDF coordinate). Differences in the tables are in axis units.

**Figure 7c** (dots in drawing order; `colour` = stretch of the colour bar with the dot's colour)

<table>
<tr><th rowspan="2">dot</th><th colspan="2">eGFR</th><th colspan="2">Prediction Result</th><th colspan="2">colour</th></tr><tr><th>published</th><th>generated</th><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>-0.0485</td><td>-0.0485</td><td>-0.7953</td><td>-0.7953</td><td>-2.10 to -2.03</td><td>-2.0393</td></tr>
<tr><td>2</td><td>1.1946</td><td>1.1946</td><td>0.9263</td><td>0.9263</td><td>-0.30 to -0.22</td><td>-0.2453</td></tr>
<tr><td>3</td><td>-0.7072</td><td>-0.7072</td><td>-0.0043</td><td>-0.0042</td><td>-1.25 to -1.18</td><td>-1.2291</td></tr>
<tr><td colspan="7">&hellip;</td></tr>
<tr><td>99</td><td>-0.2245</td><td>-0.2245</td><td>0.6836</td><td>0.6837</td><td>-0.64 to -0.54</td><td>-0.6164</td></tr>
<tr><td>100</td><td>-0.2821</td><td>-0.2821</td><td>-0.3714</td><td>-0.3713</td><td>0.73 to 0.76</td><td>0.7547</td></tr>
</table>

**Figure 7b** (box statistics read from the plot; only Low Risk shown, all in `compare.csv`)

<table>
<tr><th>group</th><th>statistic</th><th>published</th><th>generated</th><th>difference</th></tr>
<tr><td>Low Risk</td><td>whisker_low</td><td>-0.0525</td><td>-0.0525</td><td>2.66e-06</td></tr>
<tr><td>Low Risk</td><td>q1</td><td>0.1170</td><td>0.1170</td><td>-6.87e-06</td></tr>
<tr><td>Low Risk</td><td>median</td><td>0.1817</td><td>0.1817</td><td>-6.26e-06</td></tr>
<tr><td>Low Risk</td><td>q3</td><td>0.2322</td><td>0.2322</td><td>-5.84e-06</td></tr>
<tr><td>Low Risk</td><td>whisker_high</td><td>0.4051</td><td>0.4051</td><td>-5.77e-07</td></tr>
<tr><td>Low Risk</td><td>outlier_high</td><td>0.4810</td><td>0.4810</td><td>-8.89e-06</td></tr>
</table>

**Figure 9b** (box statistics read from the plot; only Young, Comorbid shown, all in `compare.csv`)

<table>
<tr><th>group</th><th>statistic</th><th>published</th><th>generated</th><th>difference</th></tr>
<tr><td>Young</td><td>whisker_low</td><td>0.7000</td><td>0.7000</td><td>-1.10e-06</td></tr>
<tr><td>Young</td><td>q1</td><td>0.7624</td><td>0.7624</td><td>-7.83e-07</td></tr>
<tr><td>Young</td><td>median</td><td>0.8412</td><td>0.8412</td><td>-2.68e-07</td></tr>
<tr><td>Young</td><td>q3</td><td>0.9169</td><td>0.9169</td><td>-1.12e-06</td></tr>
<tr><td>Young</td><td>whisker_high</td><td>0.9967</td><td>0.9967</td><td>1.06e-07</td></tr>
<tr><td>Comorbid</td><td>whisker_low</td><td>0.7067</td><td>0.7067</td><td>3.02e-06</td></tr>
<tr><td>Comorbid</td><td>q1</td><td>0.7758</td><td>0.7758</td><td>-3.03e-06</td></tr>
<tr><td>Comorbid</td><td>median</td><td>0.8597</td><td>0.8597</td><td>2.21e-06</td></tr>
<tr><td>Comorbid</td><td>q3</td><td>0.9253</td><td>0.9253</td><td>-1.25e-06</td></tr>
<tr><td>Comorbid</td><td>whisker_high</td><td>0.9982</td><td>0.9982</td><td>-7.99e-07</td></tr>
</table>

**Figure 10f** (vertices of the "AUC Values" line)

<table>
<tr><th>iteration</th><th>published AUC</th><th>generated</th><th>difference</th></tr>
<tr><td>1</td><td>0.8792</td><td>0.8792</td><td>2.82e-07</td></tr>
<tr><td>2</td><td>0.9073</td><td>0.9073</td><td>-7.39e-07</td></tr>
<tr><td>3</td><td>0.9095</td><td>0.9095</td><td>-8.77e-07</td></tr>
<tr><td colspan="4">&hellip;</td></tr>
<tr><td>99</td><td>0.8982</td><td>0.8982</td><td>4.25e-07</td></tr>
<tr><td>100</td><td>0.8777</td><td>0.8777</td><td>2.19e-07</td></tr>
</table>

## Figure overlays

Red ring: published mark that `replay.py` reproduces; black `+`: the generated value; grey ring: published mark not reproduced (none here). Dot colours are not drawn.

![Figure 7: 121 of 121 marks reproduced](overlays/figure_7_overlay.png)

Figure 7 of Chen et al. 2025 (CC BY 4.0), with markers added.

![Figure 7c close-up: 69 dots](overlays/figure_7_zoom_scatter.png)

Figure 7c of Chen et al. 2025 (CC BY 4.0), close-up with markers added.

![Figure 9: 20 of 20 marks reproduced](overlays/figure_9_overlay.png)

Figure 9 of Chen et al. 2025 (CC BY 4.0), with markers added.

![Figure 10f: 100 of 100 marks reproduced](overlays/figure_10_overlay.png)

Figure 10 of Chen et al. 2025 (CC BY 4.0), panel f, with markers added.

## Supporting observations (`python checks.py`, numbered as in its output)

1. **Axis calibration.** Tick marks give 26.83 pt per eGFR unit and 24.45 pt per Prediction Result unit (largest tick residual 1.8·10⁻⁴ units); the box and line panels calibrate to 1·10⁻⁶ units or better.
2. **One stream.** The six `randn` blocks are consecutive (draws 4220-4819, no gap). Figure 10f uses `rng(42)` and Figure 9b a fresh `rng(1)`, so the program restarted its generator at least twice.
3. **No free constant.** A free least-squares fit of the published Prediction Result on eGFR and the next two blocks gives intercept -0.00006 and coefficients 0.5000, 0.3000, 0.5000 (residual SD 1.1·10⁻⁵).
4. **Round constants.** Free fits of each group's published numbers on the standard draws give (a, b) = (0.2000, 0.1000), (0.5000, 0.1500), (0.8000, 0.1000) for Figure 7b, (0.7000, 0.3000) for each Figure 9b group, and (0.8900, 0.0200) for Figure 10f.
5. **Red line.** The red line of Figure 7c is the least-squares fit of the dots (Prediction Result = -0.0136 + 0.5989·eGFR, r = 0.784), drawn at 100 points from the smallest to the largest eGFR (largest distance of a vertex from the fit 1.2·10⁻⁴).
6. **Colour axis.** The colour bar spans -2.763 to 2.426 (pixel-row centres); the colour draws span -2.7555 to 2.4238.
7. **Specificity.** Among 12,000 window starts, the box numbers of Figure 7b match only draws 4220 (Low), 4320 and 4321 (Medium), 4420 (High); those of Figure 9b only 0 and 1 (Young), 100 (Middle-aged), 200, 201 and 204 (Elderly), 288 and 300-302 (Comorbid). Windows a few positions apart share most values and can give the same box numbers; the consecutive reading 0, 100, 200, 300 is the one used.
8. **Text vs plot.** The 100 plotted AUC values have mean 0.8891 and SD 0.0207 (mean ± 2 SD: 0.8478 to 0.9305); the text says the stability is "0.87 ± 0.02" and the ensemble AUC is 0.89.
9. **Precision.** The largest |published - generated| is 0.27 of its tolerance over all 341 non-colour values.

## Not explained

- **Draws 0-4219** of the `randn` stream before Figure 7b: no plotted mark in the PDF matches them (`screen/other_series_scan.txt`, `screen/rngdetect_screen_pdf_series.txt`).
- **Other panels** without a match: Figures 7a and 7d, 9a, 9c, 9d, 10d and 10e (round numbers or smooth curves; `rngdetect screen` of every vector series of the PDF found only Figures 7c and 10f). Figures 5, 6 and 8 and the top panels of page 10 are raster images and were not tested.
- **Dot colours** are reproduced only to the colour bar's resolution, not at an exact value.
- **The replay kit's "0 of 175"** ("Generator details" below) compares PDF positions at 1·10⁻⁸ (float32 coordinates); `replay.py` uses 0.01 pt, and the largest difference found is 0.0013 pt.
- **Why Figure 9b uses `rand`, the rest `randn`, and why seeds 1 and 42** is not shown.

## Open checks

- The Supplementary material named in the Data availability statement was not available here; whether it contains these values is unknown.
- No earlier version (dissertation, preprint) by the authors was searched for.
- `replay.m` was run in GNU Octave only (it rebuilds MATLAB's `rand` and `randn` from the Mersenne Twister state); the MATLAB branch was not run.
- The re-implemented `randn` equals MATLAB's exported draws 4520-4619 for seed 1 (kit files, `checks.py` item 10); seed 42 was not compared with a MATLAB export.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-20).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## Technical notes

- MATLAB's `randn` is a 256-layer ziggurat on the Mersenne Twister's 32-bit words (two per attempt, two more for a wedge test, four for the tail). `replay.py` rebuilds it; draw numbers count from the start of a fresh `rng(seed)` stream and are 0-based (MATLAB indices are one more). `rand` is two words per 53-bit double and equals `numpy.random.RandomState(seed).random_sample`.
- `rng(1)` and `rng(42)` seed the generator with `init_genrand(seed)`; `mt19937_seed1_state.txt` and `mt19937_seed42_state.txt` hold the initial states (624 words, then 1) for Octave.
- Box statistics follow `boxplot`: percentiles by interpolation at (i - 0.5)/n, whiskers at the most extreme data within 1.5 interquartile ranges of the box.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12598044.1/PMC12598044.1.pdf [page 10], x 'p10-fam6' | `matlab:normal`, seed 1, value = `172.75402696192828 + 26.827580905708267 * draw` | — | 4520–4619 | 0 of 99 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12598044.1/PMC12598044.1.pdf [page 10], x 'p10-fam7' | `matlab:normal`, seed 1, value = `172.75410305311638 + 26.827496610503605 * draw` | — | 4524–4549 | 0 of 25 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12598044.1/PMC12598044.1.pdf [page 10], x 'p10-fam7' | `matlab:normal`, seed 1, value = `172.75399054230337 + 26.827658676012035 * draw` | — | 4570–4584 | 0 of 13 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12598044.1/PMC12598044.1.pdf [page 10], x 'p10-fam7' | `matlab:normal`, seed 1, value = `172.75406182177173 + 26.827508287622575 * draw` | — | 4586–4600 | 0 of 13 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12598044.1/PMC12598044.1.pdf [page 10], x 'p10-fam7' | `matlab:normal`, seed 1, value = `172.75400258042777 + 26.82754864899793 * draw` | — | 4605–4619 | 0 of 14 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC12598044.1/PMC12598044.1.pdf [page 10], x 'p10-fam7' | `matlab:normal`, seed 1, value = `172.75407144200233 + 26.827544758916893 * draw` | — | 4551–4562 | 0 of 11 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `replay.py`, `replay.m` | regenerate every value and compare (NumPy; MATLAB/Octave with `zig_randn_from_state.m`, `mt_uniform_from_state.m`, `boxstats.m`, `mt19937_seed*_state.txt`) |
| `compare.csv` | published, generated, difference and tolerance of all 441 values |
| `checks.py` | the supporting observations |
| `extract_figure_points.py` | reads dots, box statistics and the AUC line from `sources/10.3389--fmed.2025.1598065.pdf` |
| `Frontiers-in-Medicine-2025-PMC12598044-10.3389--fmed.2025.1598065-ckd-egfr-scatter-dots.csv`, `boxplot_stats.csv`, `stability_line.csv`, `fit_line.csv`, `axes.csv` | the values read from the PDF |
| `make_overlays.py`, `overlays/` | figures with markers |
| `scan_other_series.py`, `screen/` | search of the other plotted series of the PDF |
| `readme_tables.py` | builds the tables above from `compare.csv` |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
octave --no-gui --quiet replay.m
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "The author(s) declare that no financial support was received for the research and/or publication of this article."
