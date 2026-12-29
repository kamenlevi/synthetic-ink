"""doors.py (lab breakink): how often would PERFECT made ink fail the test rules's doors by chance, and how large a fault would slip through? Door 1 from OWNINK's v0 answers on PHerc 0139 (75 pairs, 31 strokes): strokes drawn whole, 200 crops from 56 strokes a side. Door 2: made-up scores, crops of one stroke alike by a share rho. Sums only, no scan."""
import numpy as np, runpy, sys, io, contextlib; sys.argv = ['bystroke.py', 'judge_v0_38_1', 'judge', '1']
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path('bystroke.py')
m, e, S = g['m'], g['e'], g['g']; px = g['K'].sum((1, 2)); r = np.random.default_rng(3); ids = np.unique(S); I = [np.flatnonzero(S == k) for k in ids]
def draw(v, st): j = np.concatenate([r.choice(I[k], 4) for k in st])[:200]; return v[j], px[j]
def door1(a, wa, b, wb, half=1.): q = np.percentile(a, (25, 75)) - np.percentile(b, (25, 75)); R = np.average(a, weights=wa) / np.average(b, weights=wb); return .9 <= R <= 1.1, bool((abs(q) <= .1).all()), R
for nm, same, f in (('perfect ink, the same 56 strokes', 1, 1.), ('perfect ink, 56 other strokes', 0, 1.), ('ink that answers 10 % lower', 1, .9), ('ink that answers 15 % lower', 1, .85), ('ink that answers 20 % lower', 1, .8)):
    o = []
    for _ in range(400): s = r.integers(len(I), size=56); t = s if same else r.integers(len(I), size=56); a, wa = draw(m, s); b, wb = draw(m, t); o.append(door1(a * f, wa, b, wb))
    o = np.array(o, float); print(f'door 1, {nm:34s} ratio .9 to 1.1: {o[:, 0].mean():.0%}, quarter points within .1: {o[:, 1].mean():.0%}, both {(o[:, 0] * o[:, 1]).mean():.0%}')
def auc(p, n): o = np.concatenate([p, n]).argsort().argsort() + 1.; return (o[:len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
from statistics import NormalDist; nd_ = NormalDist()
for true in (.5, .6, .65):
    d = nd_.inv_cdf(true) * 2 ** .5
    for rho in (.1, .4):
        ok, wrong, w = [], [], []
        for _ in range(80):
            k = 28; c = np.repeat(np.arange(k), 4)[:100]; A, B = (np.sqrt(rho) * r.normal(size=k)[c] + np.sqrt(1 - rho) * r.normal(size=100) + x for x in (d, 0)); a = auc(A, B); L = [np.flatnonzero(c == q) for q in range(k)]; bs = [auc(A[np.concatenate([L[q] for q in r.integers(k, size=k)])], B[np.concatenate([L[q] for q in r.integers(k, size=k)])]) for _ in range(60)]; bc = [auc(A[r.integers(100, size=100)], B[r.integers(100, size=100)]) for _ in range(60)]; hs, hc = np.percentile(bs, 97.5), np.percentile(bc, 97.5); ok.append(a < .6 and hs < .68); wrong.append(a < .6 and hc < .68); w.append(hs - a)
        print(f'door 2, true AUC {true:.2f}, crops of a stroke alike by {rho}: passes in {np.mean(ok):.0%} (error by strokes), {np.mean(wrong):.0%} (error by crops); upper end lies {np.mean(w):.3f} above the number')
