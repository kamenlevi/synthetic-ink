"""PROPOSAL of lab ink139 (copy of inkquilt.py f840cb49, one change: ties are broken by chance; not checked, not frozen).
lab match's painter by example: an outline is filled with small blocks of real clear ink (paint) or, with the SAME blocks and seams, of the donors' bare papyrus (bare). Same call as clearink.py; both return the grey change, float64 (17, H, W), 0 where w = 0 and where the host is empty.
B host CT (17, H, W); K outline; w edge weight (only w > 0 is used: nothing is painted outside it); s and k are NOT used (real ink brings its own depth and strength); seed: one a letter, the same seed gives paint and bare the same blocks. tab = BANK_<side>_<block>.npz, md5-checked. UNPROVEN: 'seen by a reader' is not 'teaches a reader'."""
import numpy as np, cv2, hashlib
_B = {}; M = 2; NEAR = 20
def bank(tab, md5):
    if tab not in _B:
        if hashlib.md5(open(tab, 'rb').read()).hexdigest() != md5: raise ValueError('inkquilt: another bank than the pinned one')
        z = np.load(tab); _B[tab] = dict(ink=z['ink'], bare=z['bare'], sd8=z['sd8'], place=z['place'].astype(str), b=int(z['block']))
    return _B[tab]
def signed(K): K = np.asarray(K, bool); d = lambda a: cv2.distanceTransform(a.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); p = np.pad(K, 1); return (d(~p) - d(p))[1:-1, 1:-1]
def _lay(which, B, K, w, seed, tab, tab_md5, not_place=None):
    T = bank(tab, tab_md5); b = T['b']; W = b + 2 * M; B = np.asarray(B); H, X = B.shape[1:]; sd = signed(K); on = np.asarray(w) > 0; use = (sd < 6) & on; g = np.random.default_rng(seed); O = np.zeros(B.shape, np.float64)
    if not use.any(): return O
    ys, xs = np.nonzero(use); r = np.minimum(np.arange(W) + 1, np.arange(W)[::-1] + 1).clip(0, 2 * M) / (2 * M); wt = ((r[:, None] * r[None]) ** 2).astype(np.float32); P = M + b; num = np.zeros((17, H + 2 * P, X + 2 * P), np.float32); den = np.zeros((H + 2 * P, X + 2 * P), np.float32); t = np.pad(np.clip(sd, -8, 6), P, mode='edge').astype(np.float32); u = np.pad(use, P); oy, ox = g.integers(0, b, 2); gt = np.random.default_rng([139, int(seed)]); free = np.ones(len(T['ink']), bool) if not_place is None else T['place'] != not_place
    for y in range(ys.min() - oy, ys.max() + 1, b):
        for x in range(xs.min() - ox, xs.max() + 1, b):
            q = (slice(y - M + P, y - M + P + W), slice(x - M + P, x - M + P + W)); i = g.integers(0, NEAR)          # always drawn, so paint and bare stay in step
            if not u[q].any(): continue
            tie = gt.random(len(T['ink'])).astype(np.float32) * 1e-4          # lab ink139: equal blocks get an equal chance; without it a spot deep in a stroke always drew from the same 20
            e = np.abs(T['sd8'] - cv2.resize(t[q], (8, 8), interpolation=cv2.INTER_AREA).ravel()).mean(1); e = e + tie; e[~free] = 1e9; j = np.argpartition(e, NEAR)[:NEAR]; j = j[np.argsort(e[j])][i]; num[(slice(None),) + q] += wt * T[which][j]; den[q] += wt
    c = (slice(P, P + H), slice(P, P + X)); f = num[(slice(None),) + c] / np.maximum(den[c], 1e-6); Bf = B.astype(np.float64); full = (B > 0).all(0); m = (sd <= 2) & full; m = m if m.any() else full
    if not m.any(): return O
    a = np.interp(sd, (0, 6), (1, 0)) * use * (den[c] > 0); O = a * (Bf[:, m].mean(1)[:, None, None] + f - Bf); O[B == 0] = 0; return O
def paint(B, K, w, s, k, seed, tab, tab_md5, not_place=None): return _lay('ink', B, K, w, seed, tab, tab_md5, not_place)
def bare(B, K, w, s, k, seed, tab, tab_md5, not_place=None): return _lay('bare', B, K, w, seed, tab, tab_md5, not_place)
