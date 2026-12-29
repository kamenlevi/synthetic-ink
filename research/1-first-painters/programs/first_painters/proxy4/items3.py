"""
Letter = ink component of cg5.Pack (>= 100 px, class by its teacher median) in a training-half window. Crop and halo: cg5.Pack.pos(comp, r = r_apply, mode 'own'), unchanged. Blank spot: cg5.Pack.blank_for, unchanged (halo + 8 px entirely teacher-blank papyrus), windows drawn by blank area,
only training-half windows OTHER than the letter's own. Bins .45 / .35 / .20 at every dose. Within a bin the letters are taken in seeded rounds, so no letter is used k + 1 times before all others were used k times; each use draws a new crop, spot and noise seed.
A letter for which no spot is found in 3 x 4,000 tries is skipped in that round and counted.
Family with its own outlines: one bank per cell, an npz with T (n,160,160) uint8 painted field (0 or >= 64, one letter), win = name of the window the letter came from, letter = any id of the source letter. Class by the median of T on its ink, like a real letter; each round takes another variant of every letter. Columns comp = row in the bank, y0 = x0 = 0."""
import sys, os, json, time, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import a3data as A
SEED = 20261217; QUOTA = {d: [int(round(m * d)) for m in A.MIX] for d in A.DOSES}
assert all(sum(q) == d for d, q in QUOTA.items())
def half(P, names):
    ok = np.isin(P.names, names); assert ok.sum() == len(names); return ok
class Bank:
    """outlines of a family for one cell, checked; grouped by source letter"""
    def __init__(s, path, md5=None):
        assert md5 is None or A.md5f(path) == md5, f'{path}: md5 differs'; z = np.load(path); s.T, s.win = z['T'], [str(w) for w in z['win']]; assert s.T.dtype == np.uint8 and s.T.shape[1:] == (160, 160) and not ((s.T > 0) & (s.T < 64)).any(); s.key = list(zip(s.win, map(str, z['letter']))); s.by = {b: {} for b in A.BINS}
        for i, t in enumerate(s.T):
            K, M, _ = s.out(i); assert K.sum() >= 60 and M.mean() <= cg5.M_MAX, f'outline {i}: too small or too large'; s.by[cg5.strat(float(np.median(t[K])))].setdefault(s.key[i], []).append(i)
    def out(s, i): K = s.T[i] >= 128; return K, cg5.dil(s.T[i] >= 64, A_R), s.T[i]
def outline(P, r, bank=None):
    """of an item: ink K, hidden halo M, teacher field to paint"""
    if bank is not None: return bank.out(r[2])
    K, M = masks(P, r); return K, M, np.where(M, cg5.clean_t(P.t[r[3]][r[4]:r[4] + 160, r[5]:r[5] + 160]), 0).astype(np.uint8)
def cell(c, P, SP, OUT, bank=None, fam='v5-plain'):
    q = SP['cells'][c]; ok = half(P, q['train']); wi = P.comps[:, 0].astype(int); fr = np.array([1 - b[::4, ::4].mean() for b in P.bad]) ** 2 * ok; ci = A.CELLS.index(c); R = []; stat = {}; t0 = time.time()
    def spot(M, w, rng): p = fr.copy(); p[w] = 0; P.pw = p / p.sum(); return P.blank_for(M, rng, 4000)
    for b, bn in enumerate(A.BINS):
        L = np.array([j for j in P.by[bn] if ok[wi[j]]]) if bank is None else np.arange(len(bank.by[bn])); V = None if bank is None else [bank.by[bn][k] for k in sorted(bank.by[bn])]; need = QUOTA[A.DOSES[-1]][b]; n = 0; rnd = 0; use = np.zeros(len(L), int); nopos = set(); nospot = 0
        while n < need:
            n_ = n
            for k in np.random.default_rng([SEED, ci, b, rnd]).permutation(len(L)):
                if n == need: break
                if k in nopos: continue
                rng = np.random.default_rng([SEED, ci, b, rnd, int(L[k])]); s = None
                for _ in range(3):
                    if V: j = V[k][rnd % len(V[k])]; w = P.names.index(bank.win[j]); assert ok[w], 'an outline from outside the training half'; q = bank.out(j); d = dict(comp=j, K=q[0], M=q[1], wi=w, y0=0, x0=0)
                    else: d = P.pos(rng, comp=int(L[k]), r=A_R, mode='own')
                    if d is None: nopos.add(k); break
                    s = spot(d['M'], d['wi'], rng)
                    if s: break
                if d is None: continue
                if not s: nospot += 1; continue
                R.append((b, n, d['comp'], d['wi'], d['y0'], d['x0'], s[0], s[1], s[2], int(d['K'].sum()), int(d['M'].sum()))); use[k] += 1; n += 1
            rnd += 1; assert n > n_, f'{c} {bn}: no letter could be placed in a whole round ({n} of {need})'
        u = use[[k for k in range(len(L)) if k not in nopos]]; stat[bn] = dict(letters=len(L), usable=len(u), no_crop=len(nopos), placements_failed=nospot, items=need, reuse_mean=round(float(u.mean()), 1), reuse_max=int(u.max()), used_once_at={d: int(min(QUOTA[d][b], len(u))) for d in A.DOSES})
    I = np.array(R, np.int32); n5 = len(I); order = np.lexsort((I[:, 0], I[:, 1])); I = I[order]; seeds = (50_000_000 + 1_000_000 * ci + np.arange(n5)).astype(np.int64); cov = np.zeros((P.N, 1024, 1024), np.uint16)
    for r in I:
        K, M, _ = outline(P, r, bank); assert K.sum() == r[9] and M.sum() == r[10]; s = cov[r[6]][r[7]:r[7] + 160, r[8]:r[8] + 160]; s += M
    blank = np.array([int((~P.bad[i]).sum()) if ok[i] else 0 for i in range(P.N)]).sum(); on = cov[cov > 0]; stat['blank'] = dict(blank_mpx=round(blank / 1e6, 1), touched_mpx=round(len(on) / 1e6, 1), repaints_mean=round(float(on.mean()), 1), repaints_p95=int(np.percentile(on, 95)), repaints_max=int(on.max()), host_windows=int((cov > 0).any((1, 2)).sum()))
    assert not set(I[:, 6]) - set(np.flatnonzero(ok)) and not set(I[:, 3]) - set(np.flatnonzero(ok)) and (I[:, 3] != I[:, 6]).all()
    np.savez_compressed(f'{OUT}/ITEMS3_{c}.npz', items=I, seeds=seeds, family=fam, cols=np.array(['bin', 'rank', 'comp', 'win', 'y0', 'x0', 'host', 'hy0', 'hx0', 'npx_ink', 'npx_halo'])); print(c, f'{time.time() - t0:.0f}s', json.dumps(stat), flush=True); return stat
def masks(P, r):
    """ink component K and hidden halo M of an item, as cg5.Pack.pos(mode 'own') makes them"""
    i, y, x = r[3], r[4], r[5]; sl = (slice(y, y + 160), slice(x, x + 160)); c = int(P.comps[r[2], 1]); K = P.lab[i][sl] == c; return K, cg5.dil((P.hal[i][sl] == c) | K, A_R)
def load(d, c):
    z = np.load(f'{d}/ITEMS3_{c}.npz'); return z['items'], z['seeds']
def prefix(I, dose): return np.flatnonzero(I[:, 1] < np.array(QUOTA[dose])[I[:, 0]])
cg5, px, a2, run = A.frozen(); A_R = cg5.R_APPLY
if __name__ == '__main__':
    import gate3 as G
    GD, ff = sys.argv[1:3]; F = G.family(ff); OUT = f"{GD}/{F['name']}"; os.makedirs(OUT, exist_ok=True); SP = json.load(open(f'{GD}/SPLIT3.json')); st = {}; Pf = {}
    for c in sys.argv[3:] or A.CELLS:
        f = int(c[0]); P = Pf.get(f)
        if P is None: Pf.clear(); P = Pf[f] = cg5.Pack(f'{GD}/pack', f, 'train'); print('pack', f, P.N, flush=True)
        st[c] = cell(c, P, SP, OUT, Bank(F['outlines'][c]['file'], F['outlines'][c]['md5']) if F['outlines'] else None, F['name'])
    json.dump(dict(family=F['name'], family_md5=A.md5f(ff), split_md5=A.md5f(f'{GD}/SPLIT3.json'), code_md5=A.md5f(os.path.abspath(__file__)), quota=QUOTA, seed=SEED, stats=st, files={c: A.md5f(f'{OUT}/ITEMS3_{c}.npz') for c in st}), open(f'{OUT}/ITEMS3{"" if len(st) == 4 else "_partial"}.json', 'w'), indent=1)
