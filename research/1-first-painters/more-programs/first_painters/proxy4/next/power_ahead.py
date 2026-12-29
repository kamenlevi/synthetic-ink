""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, away3d as W, proof3d as P; from scipy import stats
Z = json.load(open(sys.argv[2])); u, B, N = W.lines(sys.argv[1], Z, 'INK AWAY FROM PLACE', 'PHerc0814')['places']; y, z, me, vp, s1, vs, df = u.parts(u.X['RP'], B); v = float(y.mean()); C, k = y.shape; f = me - 1
print(f'measured on 0814 in step 1: gain {v:+.3f}, {me:.1f} effective places, standard error from places {vp ** .5:.4f}, from seeds {vs ** .5:.4f} ({C} cells x {k} seeds)')
for name, m2, C2 in (('step 1 itself', me, C), ('23 places, 2 cells (no pod)', 23.0, 2), ('40 places, 3 cells (with RP 1A)', 40.4, 3)):
    o = []
    for q in (None, .9, .1): s = 1 if q is None else f / stats.chi2.ppf(q, f); o.append(P.power((v, 0, m2, (vp * me / m2 * s, vs * C / C2, m2, df * C2 / C)))[1])
    o2 = P.power((v, 0, m2, (vp * me / m2, vs * C / C2, m2, df * C2 / C)))[0]
    print(f'  {name}: expected power {o[0]:.0%} if places are unrelated (if the true place scatter is at the low / high end: {o[1]:.0%} / {o[2]:.0%}); {o2:.0%} if both kinds of reader find the same places hard')
