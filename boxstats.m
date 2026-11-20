function s = boxstats(w)
% MATLAB boxplot statistics of the sample w, ascending: low outliers, lower whisker end, 25th
% percentile, median, 75th percentile, upper whisker end, high outliers. Percentiles interpolate
% at (i - 0.5)/n (as prctile does); whiskers end at the most extreme data within 1.5 interquartile
% ranges of the box.
  x = sort(w(:));
  n = numel(x);
  q = interp1(1:n, x, [25 50 75] / 100 * n + 0.5);
  lo = q(1) - 1.5 * (q(3) - q(1));
  hi = q(3) + 1.5 * (q(3) - q(1));
  inside = x(x >= lo & x <= hi);
  s = [x(x < lo); inside(1); q(1); q(2); q(3); inside(end); x(x > hi)];
end
