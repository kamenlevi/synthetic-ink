"""Planning numbers for the v4 gate, before any run. Labels only + the audit's spread; no CT value, no reader.
1. how often a harmless reader (an answer map with no link to the ink) reads the place-free painted labels outside .5 +- .05; maps: smooth noise of three sizes, and the strongest place habit there is (bright centre, dark rim)
2. the loss of a reader that knows only WHICH crops hold ink, per arm: how far the share of ink in a crop shifts the training loss
3. chance of LEARNED (lower end > +.05) for a true gain, by seeds a cell; seed and place spread from CROSS_READ.json (NO, the only painted readers that learned)
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.argv += ['x'] * 0; import numpy as np, gate4 as G; from scipy.ndimage import gaussian_filter; from scipy import stats
pack, split, root = sys.argv[1:4]; cg5, px, a2, run = G.A.frozen(); SP = json.load(open(split)); r = np.random.default_rng(6); n = 320; yy, xx = np.mgrid[-63.5:64, -63.5:64]; mid = -np.hypot(yy, xx); L = {}
for c in G.SEEDS:
    D, TU, W, src, ink = G.world(pack, px, a2, c, split, root, SP, 1)
    for arm in 'WBR':
        p = G.pool(arm, a2, px, D, TU, W, 1, ink, src); y = np.stack([p.one(np.random.default_rng([9393, int(c[0]), j]))[1] for j in range(n)]); L[arm, c] = y; k, b = (y == 1).sum(), (y == 0).sum(); f = b / (b + 8 / 8 * n * 128 * 128 * .75); q = np.linspace(.01, .99, 99); base = float(np.min(-.5 * np.log(q) - .5 * f * np.log(1 - q)))
        if arm == 'R': print(f'{c} R: knows only which crops hold ink: loss {base:.3f} (knows nothing: .693 for every arm, the loss weighs ink and blank equally)'); continue
        A = {}
        for s in (8, 24, 48): A[f'noise {s} px'] = np.array([np.mean([G.auc(m[v != 255], v[v != 255]) for v in y[::2]]) for m in (gaussian_filter(r.standard_normal((128, 128)), s) for _ in range(60))]) - .5
        h = np.mean([G.auc(mid[v != 255], v[v != 255]) for v in y]) - .5; print(f'{c} {arm}: ink crops hold {k / (k + b):.2f} ink; loss knowing only which crops hold ink {base:.3f} | harmless maps: ' + ', '.join(f'{k}: sd {v.std():.3f}, outside +-.05 {np.mean(abs(v) > .05):.0%}' for k, v in A.items()) + f' | centre habit reads {.5 + h:.3f}', flush=True)
J = json.load(open(f'{H}/../../../data/teach/CROSS_READ.json'))['R']; sd = {}
for c, k in (('0B', '0B NO without seed 35'), ('1B', '1B NO')):
    for a, b, w in (('PO', 'BO', 'own'), ('PX', 'BX', 'other')):
        g = np.array(J[k]['seeds'][a]) - J[k]['seeds'][b]; v, lo, hi, np_ = J[k][w]; e = (hi - lo) / 2; ss = g.std(ddof=1) / len(g) ** .5; pl = max(e ** 2 - (stats.t.ppf(.975, len(g) - 1) * ss) ** 2, 0) ** .5 / stats.t.ppf(.975, np_ - 1) * np_ ** .5; sd[c, w] = (g.std(ddof=1), pl); print(f'{k} {w}: gain {v:+.3f}, seed sd {g.std(ddof=1):.3f}, place sd {pl:.3f}')
def power(true, ns, sds, sdp, lim, reps=20000):
    P = (29, 44); m = np.zeros(reps); vs = vp = 0
    for k in P: x = true + r.standard_normal((reps, ns)) * sds; z = r.standard_normal((reps, k)) * sdp; m += (x.mean(1) + z.mean(1)) / 2; vs = vs + x.var(1, ddof=1) / ns / 4; vp = vp + z.var(1, ddof=1) / k / 4
    return float(np.mean(m - np.sqrt(stats.t.ppf(.975, 2 * ns - 2) ** 2 * vs + stats.t.ppf(.975, sum(P) - 2) ** 2 * vp) > lim))
S = np.sqrt(np.mean([sd[c, 'other'][0] ** 2 for c in G.SEEDS])); Pp = np.sqrt(np.mean([sd[c, 'other'][1] ** 2 for c in G.SEEDS])); print(f'used: seed sd {S:.3f}, place sd {Pp:.3f}; chance of LEARNED for lower end above +.05 / above 0')
for ns in (3, 4, 5, 6, 8): print(f'  {ns} seeds a cell: ' + ', '.join(f'true +{t:.2f}: {power(t, ns, S, Pp, .05):.0%} / {power(t, ns, S, Pp, 0):.0%}' for t in (0, .05, .10, .15)))
