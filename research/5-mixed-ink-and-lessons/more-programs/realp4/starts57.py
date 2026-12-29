"""starts57.py: would more starts help REAL64? Real scatter of places and pieces (RALLP_S - RBARE, 57 open windows), spread of the starts .015 / .020 / .024 as measured on three pairs of readers with different letters. Columns: starts 3, 4, 5. 'fresh' = the same with 106 places on 9 pieces, place noise as here."""
import sys, numpy as np; sys.path.insert(0, 'LABS/scale128/code'); from read_big1 import gap
Z = np.load('DISK/Prizes/scale128_maps/real1s_home/SCROLL_MOVED.npz'); R = Z['reader'].astype(str).tolist(); sg = Z['seg'].astype(str); g = lambda a: np.array([Z['auc'][R.index(f'{a}|{s}')] for s in (511, 512, 513)]); D = g('RALLP_S') - g('RBARE'); d = D.mean(0) - D.mean(); e = (D - D.mean(1, keepdims=True) - D.mean(0) + D.mean()); se = e.std() * (9 / 4) ** .5; r = np.random.default_rng(64); u = sorted(set(sg)); N = 1000
for where in ('57 open', 'fresh'):
    for ss in (.015, .020, .024):
        for t in (0, .03, .045, .06):
            o = []
            for S in (3, 4, 5):
                c = np.zeros(2)
                for _ in range(N):
                    if where == 'fresh': k = r.integers(0, len(sg), 106); q = r.integers(0, 9, 106).astype(str); q[:9] = [str(i) for i in range(9)]; f = {x: r.choice((-1, 1)) for x in set(q)}; dd = np.abs(d[k]) * r.choice((-1, 1), 106)
                    else: q = sg; f = {x: r.choice((-1, 1)) for x in u}; dd = d * np.array([f[x] for x in q])
                    X = t + dd + r.normal(0, ss, (S, 1)) + r.normal(0, se, (S, len(q))); z = np.zeros_like(X); a, h = gap(X, z, q, [X, z], 1); c += (a - h > 0 and X.mean(1).min() > 0 and min(X.mean(0)[q != x].mean() for x in set(q)) > 0, a + h < .03)
                o.append(c / N)
            print(f'{where:8s} spread {ss:.3f} true {t:+.3f} | HELPS', ' / '.join(f'{x[0]:.0%}' for x in o), '| closes', ' / '.join(f'{x[1]:.0%}' for x in o), flush=True)
