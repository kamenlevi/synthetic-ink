"""
Painter training = every window the painting model may have seen: its whole fold, inner windows included."""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import a3data as A, split3 as Q; from winleak import Leak
GD = sys.argv[1]; F = f'{GD}/SPLIT3.json'; SM = A.md5f(F)
for p, m in Q.PINS.items(): assert A.md5f(p).startswith(m), p
SP = json.load(open(F)); J = json.load(open(Q.FO)); I = J['window_info']; L = {s: Leak(s) for s in sorted({q['sample'] for q in I.values()})}; R = {}
def one_way(X, T):
    """largest share of a window of X that lies in the union of T"""
    r = 0.
    for s in L:
        k = lambda ws: [(I[w]['seg'], I[w]['y0'], I[w]['x0']) for w in ws if I[w]['sample'] == s]; x, t = k(X), k(T); assert all(q in L[s].id for q in x + t)
        if x and t: m = L[s].mask(t); r = max([r] + [float(np.nan_to_num(L[s].share(q, mask=m))) for q in x])
    return round(r, 5)
assert not {w for q in SP['cells'].values() for w in q['train'] + q['test']} & set(SP['excluded'])
for c, q in SP['cells'].items():
    S = dict(painter_training=J['folds'][str(q['painter_fold'])]['windows'], reader_training=q['train'], test=q['test']); n = list(S); assert not any(set(S[a]) & set(S[b]) for a in n for b in n if a != b); R[c] = {f'{a} in {b}': one_way(S[a], S[b]) for a in n for b in n if a != b}; print(c, R[c], flush=True)
mx = max(v for r in R.values() for v in r.values()); assert mx < .01, mx; json.dump(dict(split='SPLIT3.json', split_md5=SM, exclude=SP['exclude'], rule='largest share of any window within 4 voxels of the union of the other set, dense, each direction; must be < .01', shares=R, largest=mx, code_md5=A.md5f(os.path.abspath(__file__))), open(f'{GD}/OVERLAP3.json', 'w'), indent=1); print('OVERLAP ASSERT PASS, largest', mx, '| OVERLAP3.json', A.md5f(f'{GD}/OVERLAP3.json'))
