"""the test rules: seed count for mixed strengths. HELPS (read_mix4.py's deciding line: mixed minus base, mean of two scrolls, gate4.add) at a true +.02 / +.03, 4 / 6 / 8 seeds a recipe, at the middle, 25 % and 10 % level of the noise D2 MEASURED (printed numbers of D2_READ.txt only, nothing rescored).
NOISE of one arm on .068 paint: base = D2's weak-trained readers (seed values printed); mixed = D2's strong-trained readers read on weak paint (only the 95 % half-width is printed, so their seed spread is taken as the same share of the gain as on strong paint). Half-width squared = place part + seed part (gate4.add); what the seeds don't explain is places. A spread measured on few seeds or places can be too small by luck: each part's variance is raised to its 50 / 25 / 10 % pessimistic value (chi-square, 3 df a scroll and arm for seeds, effective places - 1 for places). The two recipes are taken as independent (careful: they share crops).
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_mix4 as R; from scipy.stats import chi2, t as tt; G, A, T = R.G, R.A, R.T
S = {('0B', 'base'): (.0035, np.std([.015, .014, .015, .016], ddof=1)), ('1B', 'base'): (.004, np.std([.003, .007, .004, .003], ddof=1)), ('0B', 'mixed'): (.0145, .055 * np.std([.142, .154, .155, .167], ddof=1) / .1545), ('1B', 'mixed'): (.0055, .019 * np.std([.057, .053, .047, .050], ddof=1) / .05175)}
pack, split, root = sys.argv[1:4]; cg5, px, a2, run = A.frozen(); sp = json.load(open(split)); r = np.random.default_rng(76); I = {}; g = {}; df = {}
for c, d in (('1B', '1A'), ('0B', '0A')): D, TU, W, src, ink = T.world(pack, px, a2, d, split, root, sp, 1, scroll=T.SCROLL[c]); q = G.pool('L', a2, px, D, TU, W, 1, ink, src); g[c] = np.array([D.seg[q.one(np.random.default_rng([7575, A.CELLS.index(d), j]))[3][0]] for j in range(320)]); I[c] = np.unique(g[c], return_inverse=True)[1]; n = np.bincount(I[c]); df[c] = n.sum() ** 2 / (n ** 2).sum() - 1
pn = lambda c: (lambda i: r.normal(0, .05, i.max() + 1)[i] + r.normal(0, .12, len(i)))(I[c]); unit = {c: np.mean([G.add([np.tile(pn(c), (2, 1))], [g[c]])[1] for _ in range(200)]) for c in I}; K = {}
for (c, a), (hw, sd) in S.items(): sp_ = tt.ppf(.975, 3) * sd / 2; p = np.sqrt(max(hw ** 2 - sp_ ** 2, (.3 * hw) ** 2)); K[c, a] = (p / unit[c], sd); print(f'{T.SCROLL[c]} {a:5s}: half-width {hw:.4f} = places {p:.4f}, seeds {sp_:.4f} (seed spread {sd:.4f}), effective places {df[c] + 1:.1f}', flush=True)
OK = {}
for nm, q in (('middle', .5), ('25 % level', .25), ('10 % level', .10)):
    fs, fp = np.sqrt(3 / chi2.ppf(q, 3)), {c: np.sqrt(df[c] / chi2.ppf(q, df[c])) for c in df}
    for n in (4, 6, 8):
        def arm(c, a): kp, sd = K[c, a]; return kp * fp[c] * pn(c) + fs * sd * r.standard_normal((n, 1))
        o = []; hw = []
        for e in (0., .02, .03):
            k = k8 = 0
            for _ in range(600): X = [e + arm(c, 'mixed') - arm(c, 'base') for c in ('1B', '0B')]; v, h = G.add(X, [g[c] for c in ('1B', '0B')]); k += v - h > 0; hw.append(h); v, h = G.add(X[:1], [g['1B']]); k8 += v - h > 0
            o.append(f'+{e:.2f} {k / 6:.0f} % (0814 alone {k8 / 6:.0f} %)'); OK[nm, n, e] = k / 600
        print(f'{nm:10s} {n} seeds: ' + ', '.join(o) + f' | half-width {np.mean(hw):.4f}', flush=True)
print('COUNT by the rule:', next((n for n in (4, 6, 8) if OK['25 % level', n, .03] >= .8), 8))
