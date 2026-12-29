"""power_dose.py (lab scale128): how often would the dose rule say the right word? Made-up curves, noise from the finished runs. Late gain G = score(128x) - score(16x), each start gives both readings.
Noise: start-to-start spread of one reader sd_s (.013/sqrt2 = .009 from the finished doses; .013 pessimistic), shared places: spread of G over places sd_p with 79 places. Interval = t on n starts combined with places."""
import numpy as np; rng = np.random.default_rng(1); from math import sqrt
T = {2: 4.303, 3: 3.182, 5: 2.571, 7: 2.365, 1: 12.7}
def word(G, se_p, n):
    m = G.mean(1); s = G.std(1, ddof=1) / sqrt(n); h = np.sqrt((T[n - 1] * s) ** 2 + (1.96 * se_p) ** 2); lo, hi = m - h, m + h; return (lo > 0).mean(), ((hi < .015) & (lo <= 0)).mean()
print('true gain a doubling | starts | noise     | CLIMBING | FLAT | NOT SETTLED')
for g in (0., .003, .005, .01, .015, .02):
    for n in (3, 4, 6):
        for nm, ss, sp in (('usual', .009, .006), ('high', .013, .009)):
            p = rng.normal(0, sp, (40000, 1)); G = 3 * g + p + rng.normal(0, ss * sqrt(2), (40000, n)); c, f = word(G, sp, n); print(f'{g:.3f} | {n} | {nm:6s} | {c:.0%} | {f:.0%} | {1-c-f:.0%}')
