""""""
import os, sys, json, pickle; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, a3data as A, flags3 as F3
J = json.load(open(f'{A.S}/data/proxy4/LIST_ea1.json')); W = sorted(J['windows']); X = pickle.load(open(f'{A.S}/data/night/UNITS_33.pkl', 'rb')); u, tm = [], []
for i, w in enumerate(W):
    q = X.get(w)
    if q: u += [i] * q['n']; tm += list(q['tmed'])
u, tm = np.array(u), np.array(tm, float); cc = np.unique([J['windows'][w]['comp'] for w in W], return_inverse=True)[1]; nc = cc.max() + 1; print('letters', len(u), 'components', nc, 'with letters', len(set(cc[u])))
for G in (.033, .055):
    for k in (3, 5, 8):
        o = []
        for i in range(150):
            r = np.random.default_rng([11, i, k]); R = {}
            for a in ('R', 'R25'):
                fx = r.normal(0, .052, nc)
                for c in ('0B', '1B'):
                    for s in range(11, 11 + k): R['HS', a, c, s] = dict(wins=np.array(W), u_win=u, u_tmed=tm, u_auc=.5 + r.normal(0, G) + (fx + r.normal(0, .0235, nc))[cc][u] + r.normal(0, .0815, len(u)), u_auc0=np.full(len(u), .5))
            E = F3.reader(R, J, ('0B', '1B')); d = E.ci(E.gain('HS_R', 0, F3.ALL) - E.gain('HS_R25', 0, F3.ALL)); o.append((d['v'], d['se']))
        o = np.array(o); sp = o[:, 0].std(); print(f'G {G}, {k} seeds x 2 cells: true spread {sp:.4f}, printed SE {o[:, 1].mean():.4f}, difference found 80 % of the time (one-sided 97.5 %): {(1.96 * o[:, 1].mean() + .84 * sp):.3f}', flush=True)
