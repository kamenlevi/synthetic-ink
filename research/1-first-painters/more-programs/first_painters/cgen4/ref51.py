"""Lower-noise reference for v5.1's ink check (the judge (25)(3)(ii), (26) A1 (f)). REAL CT of v5's spent public TRAIN windows only (both folds' 'train' part, the windows look 1 used): every mid + strong letter once, and NB blank spots per letter with the letter's own mask,
blank spots from the letter's own window where one exists (flag kept). No model, no painted voxel, no fresh window, no inner window. Stores check5's own profile (prof - fill, unchanged code) and its 17 statistics per crop.
"""
import os; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
import sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2; import cg5, check5; from multiprocessing import get_context
S = os.path.dirname(os.path.dirname(H)); PACK = f'{S}/data/cgen5/pack'; SMOKE = '--smoke' in sys.argv; NB, NP = 4, 5; cv2.setNumThreads(1)
F = lambda q, M: (lambda p: p[3] * p[2] + p[1])(cg5.prep(q['x'], M, np.where(M, 0, q['T']).astype(np.uint8), q['pap']))
def blank_same(P, d, r):
    """the painter's own blank rule (blank_for: dilate(M, 8) entirely teacher-blank papyrus), in the letter's own window; None if 1,500 draws find none"""
    b = P.blank_for(d['M'], r, 1500, win=d['wi'])
    if b is None: return None
    i, y, x = b; n = d['M'].shape[0]; sl = (slice(y, y + n), slice(x, x + n)); return dict(x=P.sv[i][(slice(None),) + sl], T=cg5.clean_t(P.t[i][sl]), pap=P.pap[i][sl], win=P.names[i])
def job(a):
    f, k = a; P = cg5.Pack(PACK, f, 'train'); C = [int(c) for b in ('mid', 'strong') for c in P.by[b]]; C = C[k::NP]; C = C[:3] if SMOKE else C; o = []
    for c in C:
        r = np.random.default_rng([51, f, c]); d = P.pos(r, comp=c, r=cg5.R_APPLY, mode='own')
        if d is None: continue
        G, K = P.unit[d['wi']], d['K']; m = check5.measure(d['x'], d['M'], K, F(d, d['M'])); o.append((f'{f}|{G}', d['st'], 'real', 1, c, d['win'], m))
        for j in range(NB):
            b = blank_same(P, d, r); same = b is not None; b = b or P.neg(r, d=d)
            if b: m = check5.measure(b['x'], d['M'], K, F(b, d['M'])); g = G if same else P.unit[P.names.index(b['win'])]; o.append((f'{f}|{g}', d['st'], 'blank', int(same), c, b['win'], m))
    return f, o
if __name__ == '__main__':
    t = time.time(); Q = [(f, k) for f in (0, 1) for k in range(NP)]; Q = Q[::NP] if SMOKE else Q
    with get_context('spawn').Pool(4) as p: R = p.map(job, Q, chunksize=1)
    A = [(f, *q) for f, o in R for q in o]; np.savez(sys.argv[1], fold=np.array([a[0] for a in A]), place=np.array([a[1] for a in A]), st=np.array([a[2] for a in A]), kind=np.array([a[3] for a in A]), same=np.array([a[4] for a in A]), letter=np.array([a[5] for a in A]), win=np.array([a[6] for a in A]), prof=np.array([a[7][0] for a in A]), sc=np.array([a[7][1] for a in A]), code=cg5.md5f(os.path.abspath(__file__)))
    k = np.array([a[3] for a in A]); s = np.array([a[4] for a in A]); print('real', (k == 'real').sum(), 'blank', (k == 'blank').sum(), 'of these in the own window', int(s[k == 'blank'].sum()), f'{time.time() - t:.0f}s', cg5.md5f(sys.argv[1]))
