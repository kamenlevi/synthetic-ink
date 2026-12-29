"""sample.py LIST N SEED FILE: N rows painted with ink and twin on the SAME spot, cut to 128 px round one letter, for lab inkspec's foodcheck.py (host, ink, bare, sd, place, donor). Also prints how much of the outlines is labelled ink."""
import sys, numpy as np; sys.path.insert(0, 'LABS/million/code'); import food256 as F, mill as M
lst, n, seed, f = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; names, _ = F.windows(lst); B = F.Bank(names); P = F.Plan(B, seed, even=.05); o = {k: [] for k in ('host', 'ink', 'bare', 'sd', 'place', 'donor')}; lab = []; g = np.random.default_rng(seed)
while len(o['ink']) < n:
    r = P.next(); h = r['hosts'][0]; r['hosts'] = (h, h); x, y, z, _ = F.paint(B, r); K = np.unpackbits(r['K']).reshape(256, 256) > 0; lab.append((y == 1).sum() / K.sum()); m = K.copy(); m[:40] = m[-40:] = 0; m[:, :40] = m[:, -40:] = 0
    if not m.any(): continue
    a, b = (np.argwhere(m)[g.integers(m.sum())] - 64).clip(0, 128); q = (slice(a, a + 128), slice(b, b + 128)); o['host'].append(np.array(B.V[B.row[h[0]], :, h[1]:h[1] + 256, h[2]:h[2] + 256])[(slice(None), *q)]); o['ink'].append(x[(slice(None), *q)]); o['bare'].append(z[(slice(None), *q)]); o['sd'].append(M.signed(K)[q].astype(np.float32)); o['place'].append(names[h[0]]); o['donor'].append(names[r['pieces'][0][0]])
np.savez(f, **{k: np.array(v) for k, v in o.items()}); print(n, 'crops; share of the outline labelled ink: mean', round(float(np.mean(lab)), 4), 'least', round(float(min(lab)), 3))
