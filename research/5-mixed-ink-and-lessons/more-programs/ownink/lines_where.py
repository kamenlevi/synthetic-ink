"""lines_where.py NAME: where does the detector's 'lines across' come from: blocks on the seam, inside the piece, or outside it"""
import sys, numpy as np, tracer as X, own as O; from found import D
n = sys.argv[1]; A, B = (np.load(f'{D}/{n.split("_")[0]}_{k}_{n[n.index("_") + 1:]}.npy', mmap_mode='r') for k in ('twin', 'ground')); d = {k: [] for k in ('seam', 'in', 'out')}
for i in range(min(120, len(A))):
    a, b = np.array(A[i]), np.array(B[i]); ch = O.inner((a != b).any(0)[None])[0] if (a != b).any(0).ndim == 2 else None; ch = O.inner((a != b).any(0)); e = O.edt(ch); f = O.edt(~ch); q = lambda m: m.reshape(12, 8, 12, 8).max((1, 3)); inn = e.reshape(12, 8, 12, 8).min((1, 3)) > 14; out = ~q(ch); se = ~inn & ~out; la, lb = X.maps(a)['lines'], X.maps(b)['lines']
    for k, m in (('seam', se), ('in', inn), ('out', out)):
        if m.any(): d[k].append((la - lb)[:, m].mean(1))
for k, v in d.items(): v = np.array(v); print(k, len(v), 'crops; lines along, across, made less untouched (log):', v.mean(0).round(3), '+-', (v.std(0) / len(v) ** .5).round(3))
