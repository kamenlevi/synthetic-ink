"""the judge the test rules, A* DILUTION, pooled 'all' cell at V2's 106 places: v5's plain repaint on mid + strong letters only, faint letters left as their untouched base. Same looks (seeds), detector, bootstrap and margin rule as powerastar2.py 69414334; the margin is recomputed from the same looks and must print .077.
PASS = the diluted repaint FAILS the cell (upper bound > margin) in >= 80 % of looks. Report-only: the mirror (repaint on faint only), and the diluted one for each model's own 'all' cell."""
import os; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
import sys; sys.path.insert(0, 'LABS/first_painters/code/cgen4')
import numpy as np, multiprocessing as mp, hashlib; import powerastar2 as p; Z = p.Z; ms = np.isin(Z['st'], ['mid', 'strong']); w = lambda c: np.where(c.reshape((-1,) + (1,) * (Z['base'].ndim - 1)), Z['plain'], Z['base']); Z['dil'] = w(ms); Z['mir'] = w(~ms)
def look(a):
    mod, places, seed = a; r = np.random.default_rng([29, 3 if mod == 'pooled' else mod, places, seed]); k = (True if mod == 'pooled' else Z['m'] == mod) & Z['h']; u = np.unique(Z['g'][k]); d = r.choice(u, places); by = {q: np.flatnonzero(k & (Z['g'] == q)) for q in u}; i = np.concatenate([by[q] for q in d]); pl = np.repeat(np.arange(places), [len(by[q]) for q in d]); g = Z['g'][i]; base = p.fit(Z['base'][i], Z['real'][i], g); loc = [np.flatnonzero(pl == j) for j in range(places)]; T = [np.concatenate([loc[j] for j in r.integers(0, places, places)]) for _ in range(500)]; o = {'share ms': float(ms[i].mean())}
    for v in ('b2', 'dil', 'mir'): s = p.fit(Z[v][i], Z['real'][i], g); o[v] = float(np.percentile([abs(p.det.auc(s[0][t], s[1][t]) - .5) - abs(p.det.auc(base[0][t], base[1][t]) - .5) for t in T], 95))
    return o
if __name__ == '__main__':
    print('dilution.py', hashlib.md5(open(__file__, 'rb').read()).hexdigest(), '| letters', len(ms), 'mid + strong', int(ms.sum()), 'faint', int((~ms).sum()), flush=True)
    with mp.Pool(5) as P:
        for mod in ('pooled', 0, 1):
            R = P.map(look, [(mod, 106, q) for q in range(400)]); U = {v: np.array([x[v] for x in R]) for v in R[0]}; p5 = (U['b2'] <= .05).mean(); m = .05 if p5 >= .8 else float(np.percentile(U['b2'], 80)); f = (U['dil'] > m).mean()
            print(('' if mod == 'pooled' else 'REPORT-ONLY ') + f"{mod} all: margin {m:.3f}{' (over the .10 cap: uninformative cell)' if m > .1 else ''}; mid + strong share of letters {U['share ms'].mean():.2f}; DILUTED repaint fails in {f:.3f} of 400 looks (its upper bound: 5/50 % {np.percentile(U['dil'], 5):.3f} / {np.median(U['dil']):.3f}); mirror, faint only, fails in {(U['mir'] > m).mean():.3f}" + (f" -> DILUTION {'PASS' if f >= .8 and m <= .1 else 'FAIL'}" if mod == 'pooled' else ''), flush=True)
