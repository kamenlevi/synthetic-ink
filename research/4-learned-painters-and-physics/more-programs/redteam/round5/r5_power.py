"""r5_power.py LOOK.json: round 5 design from the FIRST LOOK's own printed numbers (gap, half-width, three starts a candidate; nothing else is opened).
Noise: hw = t x sqrt(places^2 + pooled start variance / 3) -> places is solved from hw. Rule tested = rank_ft.py's: t shared over m rows, start spread pooled over the rows.
RUNS: 'new starts' = every run has its own starting reader and batches (the look's spread / n). 'new batches' = more batch seeds on the same three readers: only a share b of the variance shrinks (b unknown; shown for .5 and 1)."""
import sys, json, numpy as np
from scipy import stats
SL = .35; J = json.load(open(sys.argv[1]))['rows']; M = 6; n0 = 3; R = np.random.default_rng(0); N = 10000
E = {c: np.array(v['each']) for c, v in J.items()}; vb = float(np.mean([e.var(ddof=1) for e in E.values()])); df = len(E) * (n0 - 1); t = stats.t.ppf(1 - .05 / (2 * M), df)
pl = {c: max((v['hw'] / t) ** 2 - vb / n0, 0) ** .5 for c, v in J.items()}; P = float(np.sqrt(np.mean([x ** 2 for x in pl.values()]))); s = vb ** .5
print(f'from the look (raw): spread of one start {s:.4f} on {df} df, 80 % interval {(vb * df / stats.chi2.ppf(.9, df)) ** .5:.4f} to {(vb * df / stats.chi2.ppf(.1, df)) ** .5:.4f}; places error', {c: round(float(x), 4) for c, x in pl.items()}, f'typical {P:.4f}')
print(f'smallest true gain seen 4 times in 5 with endless starts, places alone (full units): m=6 {(stats.norm.ppf(1 - .05 / 12) + .8416) * P / SL:.3f}, m=3 {(stats.norm.ppf(1 - .05 / 6) + .8416) * P / SL:.3f}, m=1 {(1.96 + .8416) * P / SL:.3f}')
def power(g, P, s, n, m, N=8000):
    """share of worlds where a true gain g (full units) reads BETTER. s = spread of one candidate-minus-parent gap"""
    a = R.normal(0, s / 2 ** .5, (N, m + 1, n)); d = a[:, 1:] - a[:, :1]; v = d.var(2, ddof=1).mean(1); h = stats.t.ppf(1 - .05 / (2 * m), m * (n - 1)) * np.sqrt(P ** 2 + v / n); return float((d[:, 0].mean(1) + R.normal(0, P, N) + g * SL > h).mean())
def need(P, s, m, g=.03):
    if power(g, P, s, 40, m, 4000) < .79: return '>40'
    a, b = 1, 40          # power rises with n: bisect
    while b - a > 1:
        c = (a + b) // 2; a, b = (a, c) if power(g, P, s, c, m, 8000) >= .8 else (c, b)
    return b
lo, hi = (vb * df / stats.chi2.ppf(.9, df)) ** .5, (vb * df / stats.chi2.ppf(.1, df)) ** .5
for nm, q in (('all places', 1.), ('twice the places', 2.), ('three times', 3.), ('four times', 4.)):
    for lab, S in (('spread low', lo), ('spread as seen', s), ('spread high', hi)): print(f'{nm:17s} {lab:15s} runs needed for +.030:', {f'm={m}': need(P / q ** .5, S, m) for m in (1, 3, 6)}, '| power at 3 / 6 / 9 runs, m=6:', '/'.join(f'{power(.03, P / q ** .5, S, n, 6):.2f}' for n in (3, 6, 9)))
print('smallest gain seen 4 times in 5, m=6, spread as seen:', {n: next((float(g) for g in np.arange(.02, .3, .005).round(3) if power(g, P, s, n, 6, 4000) >= .8), None) for n in (3, 6, 9, 12)})
def drop(P, s, n, m, true):
    """drop when the upper end of the shared interval lies below +.030: how often is a painter of this true gain dropped"""
    a = R.normal(0, s / 2 ** .5, (N, m + 1, n)); d = a[:, 1:] - a[:, :1]; v = d.var(2, ddof=1).mean(1); h = stats.t.ppf(1 - .05 / (2 * m), m * (n - 1)) * np.sqrt(P ** 2 + v / n); return float((d[:, 0].mean(1) + R.normal(0, P, N) + true * SL + h < .03 * SL).mean())
print('drop rule (upper end below +.030), share dropped, m=6:', {f'{n} runs': {f'true {g:+.2f}': round(drop(P, s, n, 6, g), 3) for g in (.03, 0., -.03, -.06)} for n in (3, 6)})
