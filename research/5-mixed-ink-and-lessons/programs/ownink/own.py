"""own.py (lab ownink, 23 Dec 2026): strokes, bare papyrus and grounds of PHerc 0139 for the ink maker, and the ways of laying a piece. NOTHING OF 0211 IS OPENED HERE.
A SIDE holds windows of its own by scan height (sides.json, from pick.py): 'learn' and 'judge' lie at least 200 voxels apart, so nothing the detector learned from is judged.
In a side the windows have one role each: BANK (the few strokes, and the bare papyrus for twins, as PLACE_G and PLACE_B are both), GROUND (bare papyrus to lay on), REAL (untouched strokes and bare papyrus, what the made crops are compared with)."""
import os, sys, json; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True
import numpy as np, cv2; cv2.setNumThreads(1)
from scipy import ndimage as nd
A = 'DISK/Prizes/atra9'; L = 'DISK/Prizes/OURREADER_W/labels'; H = os.path.dirname(os.path.abspath(__file__))
Z, W, T, RIM, LEAST = 17, 1024, 128, 16, 600
FILES = {}
def pack(p):
    if p[0] == '/' and p not in FILES: FILES[p] = np.load(f'{p}/v.npy', mmap_mode='r'), np.load(f'{p}/b0.npy', mmap_mode='r')          # a pack in PLACE_G's form, by its folder
    if p not in FILES: FILES[p] = np.load(f'{A}/{p}/v.npy', mmap_mode='r'), np.load(f'{L}/{p}_b.npy', mmap_mode='r')
    return FILES[p]
def edt(m): return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def inner(m): return m[..., RIM:-RIM, RIM:-RIM]
def quarter(m): h, w = m.shape[-2:]; return m.reshape(m.shape[:-2] + (h // 4, 4, w // 4, 4))
def grain(v):
    f = np.moveaxis(v.astype(np.float32), 0, -1); b = [np.concatenate([cv2.GaussianBlur(f[..., k:k + 4], (0, 0), z).reshape(*f.shape[:2], -1) for k in range(0, f.shape[2], 4)], -1) for z in (1.5, 3., 6.)]; e = [quarter(np.moveaxis((p - q) ** 2, -1, 0)).mean((2, 4)) for p, q in zip(b, b[1:])]; return np.log(np.stack([x[g].mean(0) for x in e for g in (slice(0, 5), slice(5, 11), slice(11, 17))]) + .5).astype(np.float32)
class Win:
    """one window: labels in memory, a coarse copy of the scan (blocks of 4 px), the scan itself read from the disk when it's asked for"""
    def __init__(s, p, i):
        s.id = (p, int(i)); f = f'{p}/INFO.json'; s.tiles = json.load(open(f)).get('tiles', 0) if p[0] == '/' and os.path.exists(f) else 0          # tiles: the window is put together of squares, a crop stays in one
        v, b = pack(p); s.v, s.b = v[i], np.array(b[i]); a = np.asarray(s.v); s.open = (a != 0).all(0)
        s.b[~s.open] = 255; s.low = np.rint(quarter(a).mean((2, 4), dtype=np.float32)).astype(np.uint8); s.bare = s.b == 0; s.bare4 = quarter(s.bare).all((1, 3)); s.open4 = quarter(s.open).all((1, 3))
    def cut(s, y, x): return np.array(s.v[:, y:y + T, x:x + T])
    @property
    def grain(s):
        """how grainy the papyrus is: log strength of waves 1.5 to 3 px and 3 to 6 px in three groups of layers, blocks of 4 px -> (6, W/4, W/4)"""
        if getattr(s, 'g_', None) is None: s.g_ = grain(np.asarray(s.v))
        return s.g_
class Piece:
    """joined ink of LEAST px or more"""
    def __init__(s, w, k, lab, box):
        s.w, s.k = w, k; s.y, s.x = box[0].start, box[1].start; s.at = np.argwhere(lab[box] == k) + (s.y, s.x); s.n = len(s.at)
def pieces(w):
    lab, n = nd.label(w.b == 1); w.lab = lab.astype(np.int16); c = np.bincount(lab.ravel())
    return [Piece(w, k, lab, box) for k, box in enumerate(nd.find_objects(lab), 1) if c[k] >= LEAST]
def view(p, r, tries=30):
    """a corner from which a crop sees enough of the piece (lab grow's rule): 500 px of ink or .4 of the piece in the inner field"""
    for _ in range(tries):
        y, x = p.at[r.integers(p.n)]; y, x = (int(np.clip(v - r.integers(24, 104), 0, W - T)) for v in (y, x))
        if (inner(p.w.lab[y:y + T, x:x + T]) == p.k).sum() >= min(500, .4 * p.n): return y, x
    return None
def outline(p, y, x, full=16):
    """what of the crop at (y, x) is the piece and its surroundings: K ink of the piece, d distance to it, room = px that may be taken along: open, nearer to this piece than to other ink"""
    c = np.s_[y:y + T, x:x + T]; K = p.w.lab[c] == p.k; other = (p.w.b[c] == 1) & ~K; d = edt(~K); e = edt(~other) if other.any() else np.full(K.shape, 1e4, np.float32); o = edt(np.pad(p.w.open[c], 1, constant_values=True))[1:-1, 1:-1] if not p.w.open[c].all() else np.full(K.shape, 1e4, np.float32)
    return K, d, e, o
def prof(v, m): return v[:, m].astype(np.float32).mean(1)
# ------------------------------------------------------------------ laying
def soft(d, e, o, full=16, end=24, s=8):
    """version 0, lab grow's weight (the test rules: full to 16 px beside the stroke, faded out at 24; faded over 8 px towards other ink and closed papyrus"""
    return np.minimum(np.minimum(np.interp(d, (full, end), (1, 0)), np.clip(o / s, 0, 1)), np.clip((e - d) / s, 0, 1)).astype(np.float32)
def mix(g, v, a): return np.where(a > 0, np.maximum(np.rint(a * v.astype(np.float32) + (1 - a) * g.astype(np.float32)), 1), g).astype(np.uint8)
def lows(v): f = v.astype(np.float32); return np.stack([cv2.GaussianBlur(q, (0, 0), 4., borderType=cv2.BORDER_REFLECT) for q in f])
def keep(g, v, a):
    """the same weight, but where the two overlap the grain keeps its strength: slow part mixed by a and 1 - a, fine part divided by the root of a^2 + (1 - a)^2"""
    m = (a > 0) & (a < 1); lg, lv = lows(g), lows(v); f = a / np.sqrt(a * a + (1 - a) ** 2); h = (1 - a) / np.sqrt(a * a + (1 - a) ** 2)
    y = a * lv + (1 - a) * lg + f * (v - lv) + h * (g - lg); return np.where(m, np.clip(np.rint(y), 1, 255), np.where(a >= 1, np.maximum(v, 1), g)).astype(np.uint8)
def bands(g, v, m, cov, sig=(1.5, 3., 6.)):
    """joined along a line without mixing the grain: every wave length is blended over its own width (Burt and Adelson's way): finer than 1.5 px cut hard, slow brightness over about 12 px. m: the piece (bool), cov: px where v holds papyrus. The papyrus farther than about 20 px from the line stays px for px"""
    M = lambda x: np.moveaxis(x, 0, -1); f, w = M(g.astype(np.float32)), M(v.astype(np.float32)); c = cov.astype(np.float32); room = np.clip(edt(np.pad(cov, 1, constant_values=True))[1:-1, 1:-1] / 6., 0, 1) if not cov.all() else np.ones_like(c); o = np.zeros_like(f); p, q, W0 = f, w, m.astype(np.float32)
    for k in (*sig, None):
        if k is None: lp, lq = 0., 0.
        else: lp = cv2.GaussianBlur(f, (0, 0), k, borderType=cv2.BORDER_REPLICATE); n = np.maximum(cv2.GaussianBlur(c, (0, 0), k, borderType=cv2.BORDER_REPLICATE), 1e-3)[..., None]; lq = cv2.GaussianBlur(w * c[..., None], (0, 0), k, borderType=cv2.BORDER_REPLICATE) / n
        o += (p - lp) * (1 - W0[..., None]) + (q - lq) * W0[..., None]; p, q = lp, lq
        if k is not None: W0 = np.where(room < 1, np.minimum(cv2.GaussianBlur(m.astype(np.float32), (0, 0), k, borderType=cv2.BORDER_REPLICATE), room), cv2.GaussianBlur(m.astype(np.float32), (0, 0), k, borderType=cv2.BORDER_REPLICATE)); W0[~cov] = 0
    far = edt(~m) > 20; o = np.where(far[..., None], f, o); deep = edt(m) > 20; o = np.where(deep[..., None], w, o); return np.clip(np.rint(np.moveaxis(o, -1, 0)), 1, 255)
def seam(cost, sure, never, step=2, power=3):
    """the cheapest closed line between 'sure' (the piece's own px) and 'never' (the ground's): a minimum cut on blocks of step px. cost (T, T): how much the two sheets differ at a px, summed over all layers -> mask, True = the piece"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import maximum_flow, breadth_first_order
    h = cost.shape[0] // step; q = lambda m: m.reshape(h, step, h, step); c = q(cost).mean((1, 3)) ** power; S = q(sure).any((1, 3)); N = q(never).any((1, 3)) & ~S; c = np.maximum((c / max(np.median(c), 1e-6) * 100).astype(np.int64), 1).clip(1, 100000)
    n = h * h; I = np.arange(n).reshape(h, h); BIG = 10 ** 8; a, b, w = [], [], []
    for u, v, cu, cv_ in ((I[:-1], I[1:], c[:-1], c[1:]), (I[:, :-1], I[:, 1:], c[:, :-1], c[:, 1:])): e = (cu + cv_).ravel(); a += [u.ravel(), v.ravel()]; b += [v.ravel(), u.ravel()]; w += [e, e]
    for m, to in ((S, True), (N, False)): i = I[m]; f = np.full(len(i), n if to else n + 1); a.append(f if to else i); b.append(i if to else f); w.append(np.full(len(i), BIG))
    G = coo_matrix((np.concatenate(w).astype(np.int32), (np.concatenate(a), np.concatenate(b))), shape=(n + 2, n + 2)).tocsr(); r = maximum_flow(G, n, n + 1); R = G - r.flow; R.data[R.data < 0] = 0; R.eliminate_zeros(); o = breadth_first_order(R, n, return_predecessors=False); M = np.zeros(n + 2, bool); M[o] = True
    return np.repeat(np.repeat(M[:n].reshape(h, h), step, 0), step, 1)
