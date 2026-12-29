"""power_real2.py: lab realp4's made-up noise (realp4/code/power.py) read with read_real1.py's gap() instead: the larger error of places and of whole pieces plus the starts' own. How often does 'helps' come, and how often is it wrong? Made-up numbers only."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, read_real1 as R
g = np.random.default_rng(1)
def one(true, sp, places=106, pieces=9, piece=.012, start=.006):
    pc = g.integers(0, pieces, places); arms = [np.zeros((3, places)) + g.normal(0, start, (3, 1)) + g.normal(0, .02 / 2 ** .5, (3, places)) for _ in range(5)]
    arms[1] = arms[1] + true + g.normal(0, piece, pieces)[pc][None] + g.normal(0, sp, (1, places)); m, h = R.gap(arms[1], arms[0], pc, arms); d = arms[1] - arms[0]; left = all(d[:, pc != q].mean() > 0 for q in range(pieces)); each = (d.mean(1) > 0).all(); return m - h > 0 and each and left, m + h < .03, m - h > 0, h
print('true gain | word HELPS | route closes (upper end below +.03) | lower end above 0 alone | half width; place noise .04 / .06')
for t in (0, .01, .014, .02, .03, .042):
    r = [np.mean([one(t, sp) for _ in range(1500)], 0) for sp in (.04, .06)]; print(f'{t:+.3f} | {r[0][0]:.3f} / {r[1][0]:.3f} | {r[0][1]:.2f} / {r[1][1]:.2f} | {r[0][2]:.3f} / {r[1][2]:.3f} | {r[0][3]:.3f} / {r[1][3]:.3f}', flush=True)
