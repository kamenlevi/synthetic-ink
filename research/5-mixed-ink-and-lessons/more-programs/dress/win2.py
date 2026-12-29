"""win2.py: win.py's count with a REAL group of windows in the dressed group's seat (own strokes split, rivals from two other groups of windows); then family by family; then which measures stand off from ALL three real groups in the same direction"""
import sys; sys.path.insert(0, '.'); import dress, numpy as np, tracer as R; from found import auc
z = np.load('out/FLOOR_tables.npz'); o = ('own1', 'own2', 'own3'); fam, nm = z['fam'], z['nm']
def seat(b, k, c=slice(None)):
    v = []; F = z[f'{b}_{k}'][:, c]; g = z[f'{b}_g']
    for w in o:
        for x in o:
            if len({w, x, b}) < 3: continue
            for s in (0, 1): e = g % 2 == s; v.append(auc(*R.rule(F[e], z[f'{w}_{k}'][:, c], F[~e], z[f'{x}_{k}'][:, c])))
    return round(float(np.mean(v)), 2)
for k in ('ink', 'twin'):
    print(k, 'seat:', {b: seat(b, k) for b in o + ('fit1', 'full')})
    for b in o + ('fit1',): print('   ', b, {str(f): seat(b, k, fam == f) for f in dict.fromkeys(fam)})
    u = np.array([[auc(z[f'fit1_{k}'][:, j], z[f'{w}_{k}'][:, j]) for w in o] for j in range(len(nm))]); s = np.where((u > .5).all(1), u.min(1) - .5, np.where((u < .5).all(1), .5 - u.max(1), 0)); print('    off from all three:', [f'{nm[j]} {u[j].round(2).tolist()}' for j in np.argsort(-s)[:9]])
