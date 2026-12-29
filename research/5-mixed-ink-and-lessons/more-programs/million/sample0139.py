"""sample0139.py DIR LIST N SEED FILE: N rows with ink and twin on the SAME spot, 128 px round one letter, for lab inkspec's foodcheck.py (0139's measure)"""
import sys, numpy as np; sys.path.insert(0, 'LABS/million/code'); import food0139 as Q; F, M = Q.F, Q.M; F.LARGE = True
d, lst, n, seed, f = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; B = Q.Bank(d, lst); P = Q.Plan(B, seed, even=.05); o = {k: [] for k in ('host', 'ink', 'bare', 'sd', 'place', 'donor')}; g = np.random.default_rng(seed)
while len(o['ink']) < n:
    B.fresh(); r = P.next(); h = r['hosts'][0]; r['hosts'] = (h, h); x, y, z, _ = F.paint(B, r); K = np.unpackbits(r['K']).reshape(256, 256) > 0; m = K.copy(); m[:40] = m[-40:] = 0; m[:, :40] = m[:, -40:] = 0
    if not m.any(): continue
    a, b = (np.argwhere(m)[g.integers(m.sum())] - 64).clip(0, 128); q = (slice(a, a + 128), slice(b, b + 128)); o['host'].append(np.array(B.V[B.row[h[0]], :, h[1]:h[1] + 256, h[2]:h[2] + 256])[(slice(None), *q)]); o['ink'].append(x[(slice(None), *q)]); o['bare'].append(z[(slice(None), *q)]); o['sd'].append(M.signed(K)[q].astype(np.float32)); o['place'].append(B.names[h[0]]); o['donor'].append(B.names[r['pieces'][0][0]])
np.savez(f, **{k: np.array(v) for k, v in o.items()}); print(n, 'crops')
