"""
THE RULE. s(k) = the letter's own strength at base w after depth shift k (unit: pooled B's mean real ink). Target strength t is log-uniform on [lo, hi]; factor f = t / s(k), set to the nearest end of the valid range when it falls outside.
Valid range = (30) 2(b): painter 0 x .50-2.45, painter 1 x .20-1.0. Top: hi = 8 for every law, above anything reachable, so the top of the draw is always the top of the valid range; no free choice of top.
OUT OF RANGE. A shift can push a letter's ink out of the 17 layers. If even the top factor leaves it below the scroll's FLOOR (f_top x s(k) < floor), that shift is not usable for that letter: redraw k from the same depth law, up to 50 times; if none works the letter is not painted (dropped, counted). Same rule at use in A3. It applies FLOOR's purpose, 'no near-zero ink labelled as ink', to every crop instead of to a percentile.
Bottom: lo = the LOWEST value of the grid .10, .15 ... 1.00 for which FLOOR, BOTTOM and MASS all hold in >= 95 % of 400 bootstrap draws of components (fresh depth and strength draws). None: the best lo is named and the cell is NOT MET.
A cell with fewer than 20 spent letters takes the painter's 0139 strength law with its own scroll's floor, and is marked NOT TESTED.
"""
import sys, json; OUT = sys.argv[1]; sys.path.insert(0, __file__.rsplit('/', 1)[0]); import numpy as np, covcheck as C, dial
BAND = {'PHerc0139': (.485, .2425, 3.20), 'PHerc0814': (.375, .1875, 2.44)}; FR = {0: (.5, 2.45), 1: (.2, 1.)}; DEP = {(0, 'PHerc0139'): (-2.25, 2.), (1, 'PHerc0139'): (-3.5, 3.75), (0, 'PHerc0814'): (0., 2.), (1, 'PHerc0814'): (0., 3.75)}; HI, SEED = 8., 20261216; G = np.round(np.arange(.10, 1.01, .05), 2); KS = range(-9, 10); TD = {0: 3.5, 1: 4.}
def rows(m, sc): Z = np.load(f'{dial.RUN}/PROFILES.npz' if m == 0 else 'DISK/prizes_renders/the painter lab/cgen5_dial1/PROFILES_M1.npz'); k = (Z['setting'] == ('w 1', 'w 2.5')[m]) & (Z['scroll'] == sc) & ((Z['fold'] == m) | (Z['part'] == 'unseen')); return Z['prof'][k], Z['comp'][k], Z['st'][k]
def table(P): return np.array([[C.unit(dial.mv(x, k)) for k in KS] for x in P])                        # s(k) per letter
def shifts(S, c, a, top, floor, rg, rule=True):
    """k per letter (or None = dropped) and whether it was redrawn"""
    o, red = [], 0; dr = lambda: int(np.floor(c + rg.uniform(-a, a) + rg.random()))
    for s in S:
        k = dr(); n = 0
        while rule and top * s[k + 9] < floor and n < 50: k = dr(); n += 1
        red += n > 0; o.append(None if rule and top * s[k + 9] < floor else k)
    return o, red
def bars(x, b): p5, p10, p50, p90 = np.percentile(x, [5, 10, 50, 90]); ms = ((x >= b[0]) & (x <= b[2])).mean(); return p5 >= b[1], p10 <= b[0], ms >= 1 / 3, p5, p10, p50, p90, ms
def fit(S, g, c, a, b, fr, rg, rule, grid=G):
    u = np.unique(g); by = [np.flatnonzero(g == q) for q in u]; T = []; R = []
    for lo in grid:
        O = []
        for _ in range(400): i = np.concatenate([by[q] for q in rg.integers(0, len(u), len(u))]); ks, red = shifts(S[i], c, a, fr[1], b[1], rg, rule); j = np.array([z for z, k in enumerate(ks) if k is not None]); s = S[i][j, np.array([ks[z] for z in j]) + 9]; t = np.exp(rg.uniform(np.log(lo), np.log(HI), len(s))); O.append(bars(np.clip(t / np.maximum(s, 1e-3), *fr) * s, b)); R.append((red / len(i), 1 - len(j) / len(i)))
        O = np.array(O, float); T.append([O[:, :3].all(1).mean(), *O.mean(0)])
    return np.array(T), np.mean(R, 0)
def depthcheck(P, S, g, st, m, c, a, top, floor, rg, rule):
    """dial.py's shape reading of 0139's mid + strong rows, one shift per letter by the law, 100 law draws -> share meeting corr / distance / DEPTH, median offset"""
    sp = dial.ref(); j = np.flatnonzero(st != 'faint'); o = []
    for _ in range(100):
        ks, _ = shifts(S[j], c, a, top, floor, rg, rule); q = [z for z, k in enumerate(ks) if k is not None]; X = np.array([dial.mv(P[j[z]], ks[z]) for z in q]); gg = g[j][q]; A = np.array([X[gg == u].mean(0) for u in np.unique(gg)]); p, r, d = dial.bs(sp, A, sp.D, 500, rg); lo, hi = np.percentile(d[1:], [2.5, 97.5]); o.append((np.percentile(sp.cc(p[1:], r[1:]), 2.5) > 0, sp.dist(p[0], sp.REF) <= sp.LIM, max(abs(lo), abs(hi)) <= TD[m], d[0]))
    o = np.array(o, float); return f'corr {o[:, 0].mean():.2f}, distance {o[:, 1].mean():.2f}, DEPTH {o[:, 2].mean():.2f}, all three {o[:, :3].all(1).mean():.2f}, median offset {np.median(o[:, 3]):+.2f}'
if __name__ == '__main__':
    J = dict(rule=dial.m5(__file__), seed=SEED, depth={}, strength={}, floor={s: b[1] for s, b in BAND.items()}, met={}); rg = np.random.default_rng(3803)
    for (m, sc), (c, a) in DEP.items():
        P, g, st = rows(m, sc); b, fr = BAND[sc], FR[m]; k = f'{m} {sc}'; J['depth'][k] = dict(c=c, a=a)
        if len(P) < 20: J['strength'][k] = dict(J['strength'][f'{m} PHerc0139']); J['met'][k] = 'NOT TESTED'; print(f'painter {m} {sc}: only {len(P)} spent letters -> the 0139 law, NOT TESTED on this scroll'); continue
        S = table(P); T, (red, drop) = fit(S, g, c, a, b, fr, rg, True); ok = np.flatnonzero(T[:, 0] >= .95); j = int(ok[0]) if len(ok) else int(T[:, 0].argmax()); J['strength'][k] = dict(lo=float(G[j]), hi=HI, f=list(fr)); J['met'][k] = float(T[j, 0]); old = fit(S, g, c, a, b, fr, rg, False)[0]; w = int(old[:, 0].argmax())
        print(f'painter {m} {sc}: {len(P)} letters, {len(set(g))} components -> lo {G[j]:.2f}, {"MET" if len(ok) else "NOT MET"}: all three in {T[j, 0]:.2f} of draws (FLOOR {T[j, 1]:.2f}, BOTTOM {T[j, 2]:.2f}, MASS {T[j, 3]:.2f}) | mean P5 {T[j, 4]:.2f} (>= {b[1]}), P10 {T[j, 5]:.2f} (<= {b[0]}), P50 {T[j, 6]:.2f}, P90 {T[j, 7]:.2f}, in band {T[j, 8]:.2f} | letters redrawn {red:.3f}, dropped {drop:.3f}\n   lo:share ' + ' '.join(f'{x:.2f}:{y:.2f}' for x, y in zip(G, T[:, 0])) + f'\n   without the redraw rule the best is lo {G[w]:.2f}: {old[w, 0]:.2f} (FLOOR {old[w, 1]:.2f}), mean P5 {old[w, 4]:.2f}', flush=True)
        if sc == 'PHerc0139': print('   depth check on these rows WITH the rule   :', depthcheck(P, S, g, st, m, c, a, fr[1], b[1], rg, True), '\n   depth check on these rows WITHOUT the rule:', depthcheck(P, S, g, st, m, c, a, fr[1], b[1], rg, False), flush=True)
    json.dump(J, open(OUT, 'w'), indent=1); print('lawfit.py', J['rule'], '| LAWS draft', dial.m5(OUT))
