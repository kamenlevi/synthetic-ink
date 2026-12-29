"""STEP 3 (3D reader, even cut), FIRST CHECK, labels only: can a fixed map of the place alone tell where the ink is? Real arms RP (all painted-from windows) and RP25 (the first quarter of them, screen2d.real_part), all 4 cells, 2 orders of the windows a cell. Crops from cutter.py 4cb99e6b, unchanged: the same crops a 3D reader gets (17 layers), here only their labels are used. Bar of the test rules: .55 or less.
The map is made on one half of the batches and read on the other. Also: ink share, distinct letters' windows in use, tries a crop.
"""
import json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cutter as C, screen2d as S; A, M = S.A, S.M
if __name__ == '__main__':
    pack, split, root = sys.argv[1:4]; nb = int(sys.argv[4]); cells = sys.argv[5].split(','); cg5, px, a2, run = A.frozen(); SP = json.load(open(split)); t = open(f'{H}/where_ink.py').read(); g = dict(__file__=f'{H}/where_ink.py'); av = sys.argv; sys.argv = ['x', pack, split, root]; exec(t[:t.index('T = {}')], g)
    for c in cells:
        D = A.Data(pack, int(c[0])); TU = A.units(px, D, D.names); w = SP['cells'][c]; src = S.sources(D, f'{root}/ink_{c}', c, w['train'])
        for s in (1, 2):
            W = a2.order(D, TU, {D.seg[n] for n in w['train']}, s)
            for nm, keep in (('RP', S.real_part(a2, D, TU, src, s, 100)), ('RP25', S.real_part(a2, D, TU, src, s, 25))):
                p = C.make(a2, px, D, TU, W, M.ts(c, s), src=keep); r = np.random.default_rng([1, 2]); t0 = time.time(); Y = [np.concatenate([np.asarray(p.batch(r)[1])[:8] for _ in range(nb)]) for _ in '12']; v = g['inside'](g['pmap'](Y[0]), Y[1]); print(f"{c} order {s} {nm:5s} {len(set(keep)):3d} windows: place alone reads {v:.3f} {'fine' if v <= .55 else 'TOO HIGH'} | ink share {(Y[0] == 1).mean():.3f}, blank {(Y[0] == 0).mean():.3f} | tries a crop {p.tries / (16 * nb):.2f} | {1000 * (time.time() - t0) / 2 / nb:.0f} ms a batch", flush=True)
