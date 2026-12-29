""""""
import argparse, json, os, sys, collections; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, learn3d as L; T3, G, A = L.T3, L.G, L.A; pack, split, root, c, s, N = *sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6]); cg5, px, a2, run = A.frozen(); D, TU, W, src, ink = T3.world(argparse.Namespace(pack=pack, split=split, ink=root), px, a2, c, s, json.load(open(split)), True); rec = []; crop0 = ink.crop
def crop(B, i, e): l = sys._getframe(1).f_locals; rec.append((l['s'].w[l['w']], ink.sc[i])); return crop0(B, i, e)
ink.crop = crop; st = {k: collections.defaultdict(list) for k in ('S', 'XSa', 'XSb')}
for arm in ('S', 'XS'):
    p = L.pool(arm, a2, px, D, TU, W, c, s, src, ink)
    for j in range(N):
        r = np.random.default_rng([T3.M.ts(c, s), 8686 if arm == 'XS' else 8484, j // 8, j % 8]); k0 = len(rec); Z = p.one(r) if arm == 'S' else p.duo(r); w, sc = rec[-1]
        if sc != 'PHerc0814': continue
        for k, v, l, b in ([('S', Z[0], Z[1], Z[2])] if arm == 'S' else [('XSa', Z[0], Z[2], Z[4]), ('XSb', Z[1], Z[3], Z[4])]): st[k][w].append((float(np.tensordot(ink.q0, v - b, 1)[l == 1].mean()), float((l == 1).sum() / max((l != 255).sum(), 1))))
for k, d in st.items(): z = [x for v in d.values() for x in v]; print(k, f'0814 draws {len(z)} of {N}, {len(d)} windows, strength {np.nanmean([x[0] for x in z]):.3f}, ink share {np.mean([x[1] for x in z]):.2f} | by window', {str(w): (len(v), round(float(np.nanmean([x[0] for x in v])), 3)) for w, v in sorted(d.items())})
