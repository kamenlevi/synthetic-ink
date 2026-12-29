"""The strength fix's look (the checker, 16 Dec 21:34, C): kit3.py's judge, then with the same crossed numbers the 10 / 25 / 50 / 75 / 90 % points of 'strength' per scroll (bare papyrus, real, painter v2, with the fix), and: did s land on the grid's end in either half (then the fit has no number, no PASS)?
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, kit3 as K
if __name__ == '__main__':
    d, pf = sys.argv[1:3]; n = int(sys.argv[4]) if '--procs' in sys.argv else 5; f = f'{H}/v3_strength.py'; ok = K.judge(d, f, pf, True, n); T, A, P = K.crossed(d, [f], n); s = {h: P[h][0]['s'] for h in P}; end = [h for h, v in s.items() if v >= 1.6 - 1e-6 or v <= 1e-6]; sc = np.array([x['sc'] for x in T['J']]); w = np.zeros(len(sc))
    for q in K.F.SC:
        i = np.flatnonzero(sc == q)
        if len(i): w[i] = K.F.weigh([T['J'][k] for k in i])
    print("'strength' points, weighted as in the judge (papyrus noise included, so ink alone is narrower):")
    for q in K.F.SC:
        i = np.flatnonzero(sc == q)
        for nm, S in (('bare papyrus', T['BLANK']), ('real', T['REAL']), ('painter v2', T['BASE']), ('with the fix', A)):
            if len(i): v = np.array([S[k]['strength'] for k in i]); o = np.argsort(v); c = np.cumsum(w[i][o]); c = (c - w[i][o] / 2) / c[-1]; print(f'  {q} {nm:13s}', ' '.join(f'{p}%: {np.interp(p / 100, c, v[o]):+.3f}' for p in (10, 25, 50, 75, 90)))
    print('s per judged half', {k: round(v, 3) for k, v in s.items()}, '| on the grid\'s end:', end or 'no'); print('LOOK:', 'NO NUMBER, NO PASS' if end else 'PASS (does not put it into painter v3; that is the judge\'s step)' if ok else 'NO PASS')
