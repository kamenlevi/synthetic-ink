""""""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, train3arms as Q; pk, sp, ik, c, s = sys.argv[1:6]; s = int(s); cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); a = argparse.Namespace(pack=pk, split=sp, ink=ik); S = json.load(open(sp)); D, TU, W, src, ink = Q.T3.world(a, px, a2, c, s, S, True)
ref = Q.X.pool('MX', a2, px, D, TU, W, c, s, src, ink); P = {arm: Q.pool(arm, a2, px, D, TU, W, c, s, src, ink) for arm in ('MX',)}; o = []
for k in (0, 1, 2, 777):
    X0 = ref.at(k); Q.MODE = 'X'; X1 = P['MX'].at(k); assert all((X0[i] == X1[i]).all() for i in (0, 1)), 'MX changed'
    for arm in ('MS', 'MH', 'MF'):
        Q.MODE = arm; Xa = Q.pool(arm, a2, px, D, TU, W, c, s, src, ink).at(k); keep = [i for i in range(16) if i not in (6, 7, 14, 15)]; assert (Xa[0][keep] == X0[0][keep]).all() and (Xa[1] == X0[1]).all(), f'{arm}: real crops or labels changed'; o.append((arm, k, float(np.abs(Xa[0][[6, 7, 14, 15]] - X0[0][[6, 7, 14, 15]]).max())))
print('MX through put2 = train3mix MX byte for byte; MS, MH, MF: real crops and ALL labels unchanged; largest change of a painted crop (normalised units):', o)
