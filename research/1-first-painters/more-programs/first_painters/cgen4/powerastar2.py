"""Version 2, the test rules part B: per model and pooled, per deciding bin, 17 statistics; stand-in, plain repaint, paste and taper; margin .05, else m* = P80 of the stand-in's upper bounds (cap .10, every control must fail it in >= 80 % of looks), else UNINFORMATIVE. Own-window screen rows of relbase.py (no V2 data). N >= 200 looks.
One simulated look: draw V2's number of places (full halo: 72 with mid + strong ink, 106 in all) with replacement from the own-window components (both models pooled, training + unseen windows). A component drawn twice is always left out together, so no score is ever made by a model that saw it. Version v vs real and base vs real -> |AUC - .5| difference, one-sided 95 % upper bound over the drawn places (500 joint redraws) <= .05.
v: b2 = a second untouched spot ; X = the delta (report-only) ; paste, ptaper, plain = controls.
The CNN isn't simulated: its paste control missed (AUC about .51), so condition (b) can't hold for it; the judge rules.
Limit: V2 has ~5 letters per place, these rows ~1.5, so V2's real power is somewhat higher; twice the places is run too, report-only (upper case)."""
import os, sys; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['VECLIB_MAXIMUM_THREADS'] = '1'; sys.path.insert(0, 'LABS/first_painters/code/cgen4')
import numpy as np, multiprocessing as mp; import detector5 as det
O = 'DISK/prizes_renders/the painter lab/cgen5_relbase'; VS = ('real', 'X', 'base', 'paste', 'ptaper', 'plain'); Z = {}
for f in (0, 1):
    for p in ('train', 'inner'):
        z = np.load(f'{O}/R_{f}_{p}.npz'); n = len(z['st'])
        for k, v in dict(m=np.full(n, f), st=z['st'], g=np.char.add(f'{f}{p}_', z['g']), h=z['has'], b2=z['sc2'], **{v: z['sc'][:, i] for i, v in enumerate(VS)}).items(): Z.setdefault(k, []).append(v)
Z = {k: np.concatenate(v) for k, v in Z.items()}
def fit(a, b, g):
    A, B = det.feats(a), det.feats(b); sa, sb = np.zeros(len(g)), np.zeros(len(g))
    for q in np.unique(g): t = g != q; X = np.r_[A[t], B[t]]; m, s = X.mean(0), X.std(0) + 1e-6; w = det.logit((X - m) / s, np.r_[np.ones(t.sum()), np.zeros(t.sum())]); sa[~t], sb[~t] = ((A[~t] - m) / s) @ w[:-1], ((B[~t] - m) / s) @ w[:-1]
    return sa, sb
def look(a):
    mod, kind, places, seed = a; r = np.random.default_rng([29, 3 if mod == 'pooled' else mod, places, seed]); k = (True if mod == 'pooled' else Z['m'] == mod) & Z['h'] & (np.isin(Z['st'], ['mid', 'strong']) if kind == 'ms' else True); u = np.unique(Z['g'][k]); d = r.choice(u, places); by = {q: np.flatnonzero(k & (Z['g'] == q)) for q in u}; i = np.concatenate([by[q] for q in d]); pl = np.repeat(np.arange(places), [len(by[q]) for q in d]); g = Z['g'][i]; base = fit(Z['base'][i], Z['real'][i], g); loc = [np.flatnonzero(pl == j) for j in range(places)]; T = [np.concatenate([loc[j] for j in r.integers(0, places, places)]) for _ in range(500)]; o = {}
    for v in ('b2', 'X', 'paste', 'ptaper', 'plain'): s = fit(Z[v][i], Z['real'][i], g); D = [abs(det.auc(s[0][t], s[1][t]) - .5) - abs(det.auc(base[0][t], base[1][t]) - .5) for t in T]; o[v] = float(np.percentile(D, 95))
    return o
if __name__ == '__main__':
    import hashlib; print('powerastar.py', hashlib.md5(open(__file__, 'rb').read()).hexdigest(), '| letters', len(Z['g']), 'components', len(set(Z['g']))); N = int(sys.argv[1])
    assert N >= 200, 'at least 200 looks'
    with mp.Pool(5) as P:
        for kind, places, rep in (('ms', 72, ''), ('all', 106, ''), ('ms', 144, 'REPORT-ONLY, twice the places: '), ('all', 212, 'REPORT-ONLY, twice the places: ')):
            for mod in (0, 1, 'pooled'):
                R = P.map(look, [(mod, kind, places, q) for q in range(N)]); U = {v: np.array([x[v] for x in R]) for v in R[0]}; fail = lambda v, m: (U[v] > m).mean(); ctl = ('plain', 'paste', 'ptaper'); p5 = 1 - fail('b2', .05); ms = float(np.percentile(U['b2'], 80)); use = .05 if p5 >= .8 else ms; ok = use <= .10 and all(fail(c, use) >= .8 for c in ctl)
                k = Z['h'] & ((Z['m'] == mod) if mod != 'pooled' else True) & (np.isin(Z['st'], ['mid', 'strong']) if kind == 'ms' else True); print(f"{rep}{'model ' + str(mod) if mod != 'pooled' else 'pooled'} {kind} {places} places, {N} looks, from {len(set(Z['g'][k]))} components: stand-in passes .05 in {p5:.2f}; m* {ms:.3f}; controls fail at {use:.3f}: " + ', '.join(f'{c} {fail(c, use):.2f}' for c in ctl) + f"; delta passes {1 - fail('X', use):.2f} -> " + (f'margin {use:.3f}' + ('' if p5 >= .8 else ' (m*)') if ok else 'UNINFORMATIVE'), flush=True)
