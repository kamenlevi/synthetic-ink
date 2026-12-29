"""the test rules, before any run: 0814 at 20 runs, two designs, same machinery and noise as power_learn3d.py (762f08b3).
 A = 8 seeds of cell 1B on 1A's 0814 places. B = 4 seeds of 1B on 1A + 4 seeds of 1A on 1B, pooled over both directions (gate4.add, two parts).
 """
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_learn3d as R; from scipy.stats import chi2, t as tt; from types import SimpleNamespace as N; G, A = R.G, R.A
sc = 'PHerc0814'; g0, hw, q = .045, .0165, (.053, .050, .041, .035); a = N(pack=sys.argv[1], split=sys.argv[2], ink=sys.argv[3], n=320); cg5, px, a2, run = A.frozen(); sp = json.load(open(a.split)); r = np.random.default_rng(79); GR = [R.crops(a, px, a2, d, sc, sp)[1] for d in ('1A', '1B')]; assert not set(GR[0]) & set(GR[1])
def prep(g): u, i = np.unique(g, return_inverse=True); n = np.bincount(i); return len(u), i, n.sum() ** 2 / (n ** 2).sum() - 1
Q = [prep(g) for g in GR]; pn = lambda p: r.normal(0, .05, p[0])[p[1]] + r.normal(0, .12, len(p[1])); sd = np.std(q, ddof=1) / g0; se = tt.ppf(.975, 3) * sd / 2; pl = np.sqrt(max((hw / g0) ** 2 - se ** 2, (.3 * hw / g0) ** 2)); one = np.mean([G.add([np.tile(pn(Q[0]), (2, 1))], [GR[0]])[1] for _ in range(200)])
print(f'{sc}: 1A {Q[0][0]} places (effective {Q[0][2] + 1:.1f}), 1B {Q[1][0]} places (effective {Q[1][2] + 1:.1f}); noise shares: places {pl:.2f}, seeds {sd:.2f}; 2000 draws a number')
for nm, m in (('25 % level', 1), ('twice that', 2)):
    sp_, ss = m * np.sqrt(Q[0][2] / chi2.ppf(.25, Q[0][2])) * pl / one, m * np.sqrt(3 / chi2.ppf(.25, 3)) * sd
    for des, parts in (('A: 8 seeds, 1B on 1A', [(0, 8)]), ('B: 4 + 4 seeds, both directions', [(0, 4), (1, 4)])):
        for e in (.02, .05, .08, .10, .14):
            z = [G.add([e * (1 + sp_ * pn(Q[k]) + ss * r.standard_normal((ns, 1))) for k, ns in parts], [GR[k] for k, _ in parts]) for _ in range(2000)]; L = np.mean([v - h > .05 for v, h in z]); T = np.mean([v < .05 or v - h <= 0 for v, h in z]); print(f'   {nm}, {des}: true +{e:.2f}: LEARNED {L:.0%}, TOO HARD {T:.0%}, OPEN {1 - L - T:.0%}', flush=True)
