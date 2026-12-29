"""power.py: how often would REAL2's one word on the fresh 0814 set come out? P16 - P0, places as the unit (106 places on 9 pieces, 3 starts), 95 %: the lower end of BOTH intervals (places redrawn; t over places) above 0, and above 0 at each of the three starts and with any one piece left out. Noise is a GUESS: a place's own difference varies by .04 or .06, a piece's by .012, a training's by .006."""
import numpy as np
from scipy import stats
g = np.random.default_rng(1)
def one(true, sp, places=106, pieces=9, B=300):
    pc = g.integers(0, pieces, places); d = (true + g.normal(0, .012, pieces)[pc][:, None] + g.normal(0, sp, (places, 1)) + g.normal(0, .006 * 2 ** .5, (1, 3)) + g.normal(0, .02, (places, 3))); each = (d.mean(0) > 0).all(); d = d.mean(1); left = all(d[pc != q].mean() > 0 for q in range(pieces)); T3 = stats.t.ppf(.975, 2); m, s = d.mean(), d.std(ddof=1) / places ** .5; q = stats.t.ppf(.975, places - 1); b = d[g.integers(0, places, (B, places))].mean(1); lo, hi = min(m - q * s, np.percentile(b, 2.5)), max(m + q * s, np.percentile(b, 97.5)); return lo > 0 and each and left, hi < .03, lo > 0
print('true gain of P16 - P0 | word HELPS | route closes (upper end below +.03) | place noise .04 / .06')
for t in (0, .01, .014, .02, .03, .042, .06):
    r = [np.mean([one(t, sp) for _ in range(400)], 0) for sp in (.04, .06)]; print(f'{t:+.3f} ({t / 6.3:+.4f} a doubling seen) | {r[0][0]:.2f} / {r[1][0]:.2f} | {r[0][1]:.2f} / {r[1][1]:.2f} | places alone: {r[0][2]:.2f} / {r[1][2]:.2f}', flush=True)
