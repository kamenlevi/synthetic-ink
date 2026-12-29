"""(27) part A: can the relative A* (17 statistics) be passed at V2's size? Own-window screen rows of relbase.py (no V2 data). Design fixed before its numbers.
One simulated look: draw V2's number of places (full halo: 72 with mid + strong ink, 106 in all) with replacement from the own-window components (both models pooled, training + unseen windows). A component drawn twice is always left out together, so no score is ever made by a model that saw it. Version v vs real and base vs real -> |AUC - .5| difference, one-sided 95 % upper bound over the drawn places (500 joint redraws) <= .05.
v: b2 = a second untouched spot (must pass >= 80 %) ; X = the delta ; ptaper, plain = controls (must fail).
Limit: V2 has ~5 letters per place, these rows ~1.5, so V2's real power is somewhat higher; run also with twice the places as a generous upper case."""
import os, sys; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['VECLIB_MAXIMUM_THREADS'] = '1'; sys.path.insert(0, 'LABS/first_painters/code/cgen4')
import numpy as np, multiprocessing as mp; import detector5 as det
O = 'DISK/prizes_renders/the painter lab/cgen5_relbase'; VS = ('real', 'X', 'base', 'paste', 'ptaper', 'plain'); Z = {}
for f in (0, 1):
    for p in ('train', 'inner'):
        z = np.load(f'{O}/R_{f}_{p}.npz'); n = len(z['st'])
        for k, v in dict(st=z['st'], g=np.char.add(f'{f}{p}_', z['g']), h=z['has'], b2=z['sc2'], **{v: z['sc'][:, i] for i, v in enumerate(VS)}).items(): Z.setdefault(k, []).append(v)
Z = {k: np.concatenate(v) for k, v in Z.items()}
def fit(a, b, g):
    A, B = det.feats(a), det.feats(b); sa, sb = np.zeros(len(g)), np.zeros(len(g))
    for q in np.unique(g): t = g != q; X = np.r_[A[t], B[t]]; m, s = X.mean(0), X.std(0) + 1e-6; w = det.logit((X - m) / s, np.r_[np.ones(t.sum()), np.zeros(t.sum())]); sa[~t], sb[~t] = ((A[~t] - m) / s) @ w[:-1], ((B[~t] - m) / s) @ w[:-1]
    return sa, sb
def look(a):
    kind, places, seed = a; r = np.random.default_rng([27, places, seed]); k = Z['h'] & (np.isin(Z['st'], ['mid', 'strong']) if kind == 'ms' else True); u = np.unique(Z['g'][k]); d = r.choice(u, places); by = {q: np.flatnonzero(k & (Z['g'] == q)) for q in u}; i = np.concatenate([by[q] for q in d]); pl = np.repeat(np.arange(places), [len(by[q]) for q in d]); g = Z['g'][i]; base = fit(Z['base'][i], Z['real'][i], g); loc = [np.flatnonzero(pl == j) for j in range(places)]; T = [np.concatenate([loc[j] for j in r.integers(0, places, places)]) for _ in range(500)]; o = {}
    for v in ('b2', 'X', 'ptaper', 'plain'): s = fit(Z[v][i], Z['real'][i], g); D = [abs(det.auc(s[0][t], s[1][t]) - .5) - abs(det.auc(base[0][t], base[1][t]) - .5) for t in T]; o[v] = float(np.percentile(D, 95))
    return o
if __name__ == '__main__':
    import hashlib; print('powerastar.py', hashlib.md5(open(__file__, 'rb').read()).hexdigest(), '| letters', len(Z['g']), 'components', len(set(Z['g']))); N = int(sys.argv[1])
    with mp.Pool(5) as P:
        for kind, places in (('ms', 72), ('all', 106), ('ms', 144), ('all', 212)):
            R = P.map(look, [(kind, places, s) for s in range(N)]); print(f'{kind:4s} {places:4d} places, {N} looks | share that PASSES (ub <= .05): ' + ', '.join(f'{v} {np.mean([r[v] <= .05 for r in R]):.2f}' for v in R[0]) + ' | median ub: ' + ', '.join(f'{v} {np.median([r[v] for r in R]):+.3f}' for v in R[0]), flush=True)
