"""nt2.py (lab ownink, 24 Dec): THE SECOND COUNT, ready but NOT RUN: only after a line of the judge's (the checker 01:21:30). As nt.py, with five draws of 38 strokes that share no stroke (190 strokes, whole windows in a new order) -> folder nt2. Rule: the test page
  nt2.py cut | dry | card SECONDS (refuses without nt2/GO_EXT.txt)"""
import os, sys, json, numpy as np; H = 'LABS/ownink'; sys.path.insert(0, H); import nt; A = nt.N; N = f'{H}/nt2'; DR = (1, 2, 3, 4, 5); nt.N = N
nt.arms = lambda: ['judge', 'dress', 'dress2', 'calc'] + [f'{k}_{d}' for d in DR for k in ('place', 'other', 'other2', 'paint')]
def cut():
    import own as O, maker as M, teach as E, runpy, shutil; os.makedirs(f'{N}/r', exist_ok=True); s = json.load(open(f'{A}/sides2.json')); json.dump(s, open(f'{N}/sides2.json', 'w')); half = lambda V: V[np.r_[0:200:2, 1:100:2]]
    for k in ('judge', 'dress', 'dress2'): [shutil.copyfile(f'{A}/{k}{e}', f'{N}/{k}{e}') for e in ('.npy', '_l.npy')]
    shutil.copyfile(f'{A}/judge_k.npy', f'{N}/judge_k.npy'); B = s['learn']['bank']; W = [O.Win(*B[i]) for i in np.random.default_rng(2412).permutation(len(B))]; every = [p for w in W for p in O.pieces(w) if p.n <= 10000]; print(len(W), 'windows', len(every), 'strokes', flush=True); sets = [every[38 * i:38 * i + 38] for i in range(5)]; assert all(len(q) == 38 for q in sets)
    def crops(P, n_ink, n_bare, r):
        n = np.cumsum([p.n for p in P]) / sum(p.n for p in P); w = list({id(p.w): p.w for p in P}.values()); V, L = np.zeros((n_ink + n_bare, O.Z, O.T, O.T), np.uint8), np.zeros((n_ink + n_bare, O.T, O.T), np.uint8)
        for i in range(n_ink):
            at = None
            while at is None: p = P[min(int(np.searchsorted(n, r.random())), len(P) - 1)]; at = O.view(p, r)
            V[i], L[i] = p.w.cut(*at), E.label(p.w, *at, [q.k for q in P if q.w is p.w])
        for i in range(n_ink, n_ink + n_bare): V[i] = M.real(None, r, False, w)[0]
        return V, L
    class S: pass
    M_side = M.Side
    for d, P in zip(DR, sets):
        mine = {(p.w.id, p.k) for p in P}; rest = [p for p in every if (p.w.id, p.k) not in mine]; E.keep(f'{N}/place_{d}', *crops(P, 100, 50, np.random.default_rng([d, 25])))
        for k, c in (('other', 26), ('other2', 27)): E.keep(f'{N}/{k}_{d}', *crops(rest, 100, 50, np.random.default_rng([d, c])))
        q = S(); q.P, q.bank = P, list({id(p.w): p.w for p in P}.values()); q.ground = []; q.n = np.array([p.n for p in P], float); q.cum = np.cumsum(q.n) / q.n.sum(); q.all = 38; M.Side = lambda *a, **k: q; keep = E.keep; E.keep = lambda f, V, L: keep(f'{N}/paint_{d}', half(V), half(L)); E.side = lambda k: s[k]; sys.argv = ['paint.py', '38', str(100 + d), '100']; runpy.run_path(f'{H}/paint.py', run_name='__main__'); E.keep = keep; M.Side = M_side
    json.dump([[list(p.w.id) + [int(p.k)] for p in q] for q in sets], open(f'{N}/strokes.json', 'w')); print('NT2 CUT DONE', {a: len(np.load(f'{N}/{a}.npy', mmap_mode='r')) for a in nt.arms()})
def prep():
    """judge and dressed crops were read by the same net on the same card last night (nt/r): same bytes, so the same rows are taken over and the card reads only what is new"""
    import glob, shutil
    for k in ('judge', 'dress', 'dress2'):
        assert np.array_equal(np.load(f'{A}/{k}.npy', mmap_mode='r'), np.load(f'{N}/{k}.npy', mmap_mode='r')), k; g = sorted(glob.glob(f'{A}/r/{k}_[0-9][0-9][0-9][0-9].npz')); assert len(g) * 10 == len(np.load(f'{N}/{k}.npy', mmap_mode='r')); [shutil.copyfile(f, f'{N}/r/{os.path.basename(f)}') for f in g]
    print('PREP DONE', len(os.listdir(f'{N}/r')), 'row files taken over')
if __name__ == '__main__':
    if sys.argv[1] == 'card': os.path.exists(f'{N}/GO_EXT.txt') or sys.exit('REFUSED: no line of the judge\'s in nt2/GO_EXT.txt'); nt.card(int(sys.argv[2]))
    else: dict(cut=cut, dry=nt.dry, prep=prep)[sys.argv[1]]()
