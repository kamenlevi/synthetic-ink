""""""
import argparse, json, os, sys, collections; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, learn3d as L; T3, G, A = L.T3, L.G, L.A; pack, split, root, c, s, N = *sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6]); cg5, px, a2, run = A.frozen(); D, TU, W, src, ink = T3.world(argparse.Namespace(pack=pack, split=split, ink=root), px, a2, c, s, json.load(open(split)), True); rec = []; crop0 = ink.crop
def crop(B, i, e): l = sys._getframe(1).f_locals; rec.append((l['s'].w[l['w']], ink.sc[i])); return crop0(B, i, e)
ink.crop = crop
for arm in ('S', 'XS'):
    p = L.pool(arm, a2, px, D, TU, W, c, s, src, ink); rec.clear()
    for j in range(N):
        r = np.random.default_rng([T3.M.ts(c, s), 8686 if arm == 'XS' else 8484, j // 8, j % 8]); n0 = len(rec); p.one(r) if arm == 'S' else p.duo(r); last = rec[-1]; del rec[n0:]; rec.append(last)
    q = collections.Counter(x[1] for x in rec); print(c, arm, {k: f'{v / len(rec):.1%}' for k, v in sorted(q.items())}, 'windows', {k: len({x[0] for x in rec if x[1] == k}) for k in q}, flush=True)
