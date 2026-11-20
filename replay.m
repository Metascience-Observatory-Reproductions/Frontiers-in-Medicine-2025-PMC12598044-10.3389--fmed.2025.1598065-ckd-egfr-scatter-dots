% Regenerate the plotted values of Figures 7b, 7c, 9b and 10f of Chen, Huang & Chen, "Ensemble machine
% learning for predicting renal function decline in chronic kidney disease: development and external
% validation", Frontiers in Medicine 12 (2025), https://doi.org/10.3389/fmed.2025.1598065, from MATLAB's
% random stream, and compare them with the values read from the article PDF (CSV files of this folder).
% Runs in MATLAB and in GNU Octave; same recipe and tolerances as replay.py (0.01 pt of PDF coordinate;
% colour: inside the dot's colour-bar stretch +/- 0.06).
%
% MATLAB: rng(seed); rand / randn are MATLAB's own. Octave's rand/randn are different algorithms, so
% there the Mersenne Twister state of rng(seed) (mt19937_seed<S>_state.txt: 624 words, then a position
% line) is loaded into mt_uniform_from_state.m / zig_randn_from_state.m, which rebuild MATLAB's rand and
% its ziggurat randn.

N = 100;  PT = 0.01;  COLOUR_TOL = 0.06;
if exist('OCTAVE_VERSION', 'builtin')
  u = mt_uniform_from_state(4 * N, 'mt19937_seed1_state.txt');
  z = zig_randn_from_state(4820, 'mt19937_seed1_state.txt');
  z42 = zig_randn_from_state(N, 'mt19937_seed42_state.txt');
else
  rng(1);  u = rand(4 * N, 1);
  rng(1);  z = randn(4820, 1);
  rng(42); z42 = randn(N, 1);
end
printf('first draws after rng(1): rand %.4f, randn %.4f\n', u(1), z(1));
ok = 0;  total = 0;  worst = 0;

% ---- Figure 7c: eGFR, Prediction Result, colour of the 100 dots (draws 4520-4819, 1-based 4521-4820)
P = dlmread('Frontiers-in-Medicine-2025-PMC12598044-10.3389--fmed.2025.1598065-ckd-egfr-scatter-dots.csv', ',', 1, 0);
egfr = z(4521:4620);  colour = z(4621:4720);  noise = z(4721:4820);
pred = 0.5 * egfr + 0.3 * colour + 0.5 * noise;
px = polyfit(P(:, 2), P(:, 4), 1);  py = polyfit(P(:, 3), P(:, 5), 1);
okx = abs(P(:, 4) - egfr) <= PT * abs(px(1));
oky = abs(P(:, 5) - pred) <= PT * abs(py(1));
okc = colour >= P(:, 9) - COLOUR_TOL & colour <= P(:, 10) + COLOUR_TOL;
printf('Figure 7c eGFR, x axis: %d of %d\n', sum(okx), N);
printf('Figure 7c Prediction Result, y axis: %d of %d\n', sum(oky), N);
printf('Figure 7c dot colours: %d of %d\n', sum(okc), N);
ok = ok + sum(okx) + sum(oky) + sum(okc);  total = total + 3 * N;

% ---- Figures 7b and 9b: box statistics (rows of boxplot_stats.csv in the same order)
B = dlmread('boxplot_stats.csv', ',', 1, 3);          % x_pt, y_pt, value
g7 = {0.2 + 0.10 * z(4221:4320), 0.5 + 0.15 * z(4321:4420), 0.8 + 0.10 * z(4421:4520)};
g9 = {0.7 + 0.3 * u(1:100), 0.7 + 0.3 * u(101:200), 0.7 + 0.3 * u(201:300), 0.7 + 0.3 * u(301:400)};
gen7 = [];  for k = 1:3, gen7 = [gen7; boxstats(g7{k})]; end
gen9 = [];  for k = 1:4, gen9 = [gen9; boxstats(g9{k})]; end
pub7 = B(1:21, :);  pub9 = B(22:41, :);
if numel(gen7) ~= 21 || numel(gen9) ~= 20
  error('box statistics: %d and %d generated, 21 and 20 drawn', numel(gen7), numel(gen9));
end
s7 = abs(polyfit(pub7(:, 2), pub7(:, 3), 1)(1));  s9 = abs(polyfit(pub9(:, 2), pub9(:, 3), 1)(1));
ok7 = abs(pub7(:, 3) - gen7) <= PT * s7;
ok9 = abs(pub9(:, 3) - gen9) <= PT * s9;
printf('Figure 7b box statistics: %d of %d\n', sum(ok7), 21);
printf('Figure 9b box statistics: %d of %d\n', sum(ok9), 20);
ok = ok + sum(ok7) + sum(ok9);  total = total + 41;

% ---- Figure 10f: the 100 vertices of the AUC line, rng(42)
S = dlmread('stability_line.csv', ',', 1, 0);         % iteration, x_pt, y_pt, AUC
auc = 0.89 + 0.02 * z42;
s10 = abs(polyfit(S(:, 3), S(:, 4), 1)(1));
ok10 = abs(S(:, 4) - auc) <= PT * s10;
printf('Figure 10f AUC line: %d of %d\n', sum(ok10), N);
ok = ok + sum(ok10);  total = total + N;

printf('%d of %d plotted values reproduced\n', ok, total);
if ok ~= total, exit(1); end
