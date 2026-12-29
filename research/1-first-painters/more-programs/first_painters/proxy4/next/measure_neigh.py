"""Diagnosis of FE2's (G6) miss, seed 511 training draws (not the gate seed): per host-free neighbour attempt, how often neigh() places a neighbour, at train3arms12 ea3ffed9's tries (12 donors x 16 rays)
and with more tries (40 x 32). The coin is forced to 1 (CTX_Q 0, CTX_T 1) so every host-free letter attempts. Also: host-ink share (= CTX_Q's measure) and the distance asked when it fails.
"""
import sys, json, argparse, os, types, numpy as np, cv2; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('seed 511 only')
SRC = open(f'{H}/train3arms12.py').read(); import hashlib; hashlib.md5(SRC.encode()).hexdigest() == 'ea3ffed9bf0ac479fa316cc62d77e90d' or sys.exit('not train3arms12 ea3ffed9'); R = {}
for tag, (nd, nr) in (('12x16', (12, 16)), ('40x32', (40, 32))):
    src = SRC.replace('            for _ in range(12):\n                q, f, _, _ = ink.use(r, False, CM_FE2)', f'            for _ in range({nd}):\n                q, f, _, _ = ink.use(r, False, CM_FE2)').replace('                for _ in range(16):\n                    th = r.random()', f'                for _ in range({nr}):\n                    th = r.random()')
    Q = types.ModuleType(f'q{tag}'); Q.__file__ = f'{H}/train3arms12.py'; exec(compile(src, Q.__file__, 'exec'), Q.__dict__)
    cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
    D, TU, W, srcw, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
    Q.MODE, Q.LOG, Q.CTX_Q, Q.CTX_T = 'FE2', None, 0.0, 1.0; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, srcw, ink), ink, px, seed); C = dict(views=0, host=0, tried=0, placed=0, d_ok=[], d_fail=[])
    orig = type(pl).neigh
    def nb(self, r, KX, KY, box, B, sX, i, j):
        C['views'] += 1; host = bool((((box > 0) & (box != 255)) & ~cv2.dilate(KX.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & Q.canvas(KX)).any()); C['host'] += host
        g = orig(self, r, KX, KY, box, B, sX, i, j)
        if not host: C['tried'] += 1; C['placed'] += g is not None; (C['d_ok'] if g is not None else C['d_fail']).append(float(g[2]) if g is not None else 0.)
        return g
    type(pl).neigh = nb
    for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
    R[tag] = dict(views=C['views'], host=C['host'] / max(C['views'], 1), tried=C['tried'], placed=C['placed'], success=C['placed'] / max(C['tried'], 1), d_placed_median=float(np.median(C['d_ok'])) if C['d_ok'] else None)
    print(tag, R[tag], flush=True)
json.dump(R, open(a.out, 'w'), indent=1)
