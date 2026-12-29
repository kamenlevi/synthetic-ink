"""Painter version P2 'real grain' (PLAN_BETTER_FASTER.md; the test rulesdec03b s.4 and s.2.4). lab p2, 17 Dec 2026. A drop-in for paintv.apply():
    apply('P2', L, B, K, M, e, iqr, w, r, scroll=...) -> new e (17, px of M)          L = law(cell, side); scroll = the painted letter's scroll (window name)
WHAT IT CHANGES (painter only; everything else of today's paint stays):
 - Inside the painted stroke, at the ink's depth, the finest in-plane pattern of the painted letter (papyrus + today's paint) is REPLACED by the finest pattern of
   REAL letters at their own place, not added on top of it.
 - 'Finest pattern' = in-plane spatial frequencies above F1 = .04 cycles/px, fully above F2 = .15 (wavelengths under ~7 px fully, 7-25 px partly; half power at
   ~.095 = 10.5 px, where paintv's bands 0-1 + 1-2, i.e. X - blur(X, 2), also have it). The split is power-complementary (low^2 + high^2 = 1 at every frequency):
   in the stroke core out = low(X) + high(donor), so the pattern keeps its size at every scale (no smoothing, no roughening); only its source changes.
 - Weight a = depth(w) (paintv's ink-depth weights) x soft (stroke blurred 1 px, as P1) x M x mix; new = X - (1 - sqrt(1 - a^2)) (X - low(X)) + a high(donor).
 - Grain level: each donor's pattern is measured against the bare papyrus around its own stroke (ring RING px out, no labelled ink), layer by layer, and laid at
   the level of the bare papyrus around the painted stroke: real ink's stroke-to-papyrus ratio is kept, the windows' different texture levels are not carried
   (IQR scaling, as swap4 moves paint, left strokes .5-3x rougher than their papyrus in the dry run). Donors are laid on the stroke one after the other, each at the shift with
   the most stroke-on-stroke overlap (ties drawn from r), until every stroke pixel has real-ink grain (<= NMAX donors; pixels left keep their own pattern and are
   counted by lay()). Stroke pixels only ever get grain from a donor's own STROKE; the 1-3 px rim gets the donor's grain around it.
 - Strength: the change's mean over the stroke is removed per layer (as P1), and no voxel is pushed past 0 / 255 (4 rounds of clip + mean removal, stroke and
   rim only), so gate4 Ink.level on the paint and the same measure on the 8-bit crop are both unchanged: each scroll's cap stays.
 - No paint (e all 0) -> no change. L['mix'] (default 1) is P2's own knob: mix 0 -> e returned unchanged.
 - SAME SCROLL (the painter lab 14:00 / 14:06): donors are drawn only from the painted letter's scroll on the law's side. A side with fewer than MINDON donors or
   MINPL places of that scroll gives TODAY'S PAINT unchanged for that scroll (law() prints which; 0B / 0814 on both sides).
 - B must be the papyrus the paint is laid on, in the paint's frame (REFUSED for a constant B such as fam3d's zeros). Helpers: host(), dress() (usual recipe S),
   under_moved() (XS's moved letter). See README.md 'How to plug it in'.
SOURCES (the test rules s.4): build_p2bank.py makes P2BANK_<cell>.npz from the real letters of <cell>'s TRAINING half only (ITEMS3_<cell> letters, own place),
and SPLIT_P2.json splits them BY PLACE (a3data seg = surface component) with a seeded rule: side 'train' = grain of the paint a reader of <cell> trains on,
side 'read' = grain of the paint it is read on (always the reader's TRAINING cell, as fam3d.dress). Never from the half it is read on, LIST_ea1 or V2."""
import os, json, hashlib, numpy as np, cv2, scipy.fft as sfft
H = os.path.dirname(os.path.abspath(__file__)); F1, F2 = .04, .15; PAD = 16; RING = (4, 12); SFLOOR = .5; SOFT = 1.0; NMAX = 64; RIM = 1e-3; KINDS = ('P2',); SIDES = ('train', 'read'); _TF = {}
SCROLLS = ('0139', '0814'); MINDON, MINPL = 20, 4
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def tf(h, w):
    """power-complementary in-plane split on an (h, w) grid: low = cos(pi/2 s), high = sin(pi/2 s), s = smoothstep of (|f| - F1) / (F2 - F1), |f| in cycles/px"""
    if (h, w) not in _TF:
        f = np.sqrt(np.fft.fftfreq(h)[:, None] ** 2 + np.fft.rfftfreq(w)[None, :] ** 2); t = np.clip((f - F1) / (F2 - F1), 0, 1); t = t * t * (3 - 2 * t); _TF[h, w] = (np.cos(np.pi / 2 * t).astype(np.float32), np.sin(np.pi / 2 * t).astype(np.float32))
    return _TF[h, w]
def band(X, part, pad=PAD):
    """(L, h, w) -> 'own' = X - low(X), the pattern taken out of the painted letter; 'put' = high(X), its power-complementary partner, the pattern put in. Reflected border, pad px"""
    X = np.asarray(X, np.float32); Y = np.pad(X, ((0, 0), (pad, pad), (pad, pad)), mode='reflect'); h, w = Y.shape[1:]; lo, hi = tf(h, w)
    return sfft.irfft2(sfft.rfft2(Y, workers=1) * ((1 - lo) if part == 'own' else hi), s=(h, w), workers=1)[:, pad:pad + X.shape[1], pad:pad + X.shape[2]].astype(np.float32)
def ring(K, ok=None):
    """bare papyrus around a stroke: RING[0]-RING[1] px out (ok = where it may be counted); if under 50 px, everything at least RING[0] px out"""
    d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); z = (d >= RING[0]) & (d <= RING[1]) & (True if ok is None else ok)
    return z if z.sum() >= 50 else (d >= RING[0]) & (True if ok is None else ok)
def level(F, z): return np.maximum(F[:, z].std(1), SFLOOR).astype(np.float32)                          # grain level per layer, grey levels
def depth(w): v = np.abs(np.asarray(w, np.float32)); return (v / v.max()).astype(np.float32)          # = paintv.depth
def scroll_of(x):
    """a window name ('fx_0814_...', 'a8_0139_...'), 'PHerc0814' or '0814' -> '0814': the one token of the name that is a scroll"""
    q = {t for t in str(x).replace('PHerc', '').split('_') if t in SCROLLS}; assert len(q) == 1, f'REFUSED: unknown scroll {x!r}'; return q.pop()
class Bank:
    """one side of one cell's grain bank: donor i -> stroke mask k(i) (h, w) bool and grain f(i) (17, h, w) float16 = high(letter's own voxels) / level of its own
    papyrus ring. Only this side's donors stay in memory (the other side's are dropped while the file is read); grain is not cached as float32"""
    def __init__(s, path, side):
        z = np.load(path); s.cell = str(z['cell']); s.idx = np.flatnonzero(z['side'] == SIDES.index(side)); assert len(s.idx) >= 10, f'REFUSED: {len(s.idx)} donors'
        off, kk, ff = z['off'], z['k'], z['f']; q = [slice(int(off[j]), int(off[j + 1])) for j in s.idx]; s.shape = z['shape'][s.idx]; s.off = np.concatenate([[0], np.cumsum([b.stop - b.start for b in q])]).astype(np.int64)
        s.kk = np.concatenate([kk[b] for b in q]); s.ff = np.concatenate([ff[:, b] for b in q], 1); del kk, ff
        s.place, s.letter, s.win = z['place'][s.idx], z['letter'][s.idx], z['win'][s.idx]; s.n = len(s.idx); s.side = side; s._k = {}
        s.scroll = np.array([scroll_of(w) for w in (z['p2win'] if 'p2win' in z.files else z['win'])[s.idx]])   # the DONOR's scroll (a cue bank keeps its donors' windows in p2win)
        s.sub = {q: np.flatnonzero(s.scroll == q) for q in SCROLLS}; s.nplaces = {q: len(set(s.place[s.sub[q]].tolist())) for q in SCROLLS}
    def k(s, i):
        if i not in s._k: s._k[i] = s.kk[s.off[i]:s.off[i + 1]].reshape(s.shape[i])
        return s._k[i]
    def f(s, i): h, w = s.shape[i]; return s.ff[:, s.off[i]:s.off[i + 1]].reshape(-1, h, w)
_LAW = {}
def law(cell, side, root=H, split='SPLIT_P2.json'):
    """-> L for apply('P2', ...): the grain of <cell>'s training half, <side> 'train' (paint a reader of <cell> trains on) or 'read' (paint it is read on)"""
    assert side in SIDES, 'REFUSED: side is train or read'; key = (os.path.abspath(root), cell, side, split)
    if key not in _LAW:
        S = json.load(open(f'{root}/{split}')); c = S['cells'][cell]; b = f"{root}/{c['bank']}"; assert md5f(b) == c['bank_md5'], 'REFUSED: bank differs from SPLIT_P2.json'
        assert not set(c['places']['train']) & set(c['places']['read']) and not set(c['letters']['train']) & set(c['letters']['read']), 'REFUSED: the two sides share a place or letter'
        bk = Bank(b, side); assert sorted(set(bk.place.tolist())) == sorted(c['places'][side]) and sorted(bk.letter.tolist()) == sorted(c['letters'][side]), 'REFUSED: bank side differs from SPLIT_P2.json'
        sc = {q: dict(donors=len(bk.sub[q]), places=bk.nplaces[q], ok=len(bk.sub[q]) >= MINDON and bk.nplaces[q] >= MINPL) for q in SCROLLS}
        _LAW[key] = dict(kind='P2', cell=cell, side=side, bank=bk, mix=1.0, split_md5=md5f(f'{root}/{split}'), bank_md5=c['bank_md5'], scrolls=sc)
    return _LAW[key]
def overlap(need, k):
    """stroke-on-stroke pixel count for every placement of donor mask k (h, w) that touches need -> counts (P, Q) int32, and (oy0, ox0): donor's top-left for entry [0, 0]"""
    ys, xs = np.nonzero(need); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; h, w = k.shape; p = np.zeros((y1 - y0 + 2 * h - 2, x1 - x0 + 2 * w - 2), np.float32); p[h - 1:h - 1 + y1 - y0, w - 1:w - 1 + x1 - x0] = need[y0:y1, x0:x1]
    return np.rint(cv2.matchTemplate(p, k.astype(np.float32), cv2.TM_CCORR)).astype(np.int32), (int(y0) - h + 1, int(x0) - w + 1)
def lay(bank, K, M, r, nl=17, sub=None):
    """real grain for the stroke K (and its rim inside M): -> G (nl, 160, 160) in source-IQR units, cov (160, 160) bool where G is real grain, donor letters used (ids), stroke px left without.
    sub: the donors that may be drawn (apply passes the painted letter's scroll's); None = all of the side"""
    Z = (cv2.GaussianBlur(K.astype(np.float32), (0, 0), SOFT) > RIM) & M; need = K.copy(); cov = np.zeros(K.shape, bool); G = np.zeros((nl,) + K.shape, np.float32); ids = []
    for _ in range(NMAX):
        if not need.any(): break
        i = int(r.integers(bank.n)) if sub is None else int(sub[int(r.integers(len(sub)))]); k = bank.k(i); h, w = k.shape; c, (oy0, ox0) = overlap(need, k); best = int(c.max())
        if best < 1: continue
        q = np.flatnonzero(c.ravel() == best); q = int(q[int(r.integers(len(q)))]); oy, ox = oy0 + q // c.shape[1], ox0 + q % c.shape[1]
        y0, y1, x0, x1 = max(oy, 0), min(oy + h, K.shape[0]), max(ox, 0), min(ox + w, K.shape[1]); sy, sx = slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox); t = (slice(y0, y1), slice(x0, x1))
        tk = need[t] & k[sy, sx]; tr = Z[t] & ~K[t] & ~cov[t]; tk_r = tk | tr; f = bank.f(i); assert f.shape[0] == nl, 'REFUSED: layers differ'
        g = G[:, t[0], t[1]]; g[:, tk_r] = f[:, sy, sx][:, tk_r]; cov[t] |= tk_r; need[t] &= ~tk; ids.append(int(bank.letter[i]))
    return G, cov, ids, int(need.sum())
def apply(kind, L, B, K, M, e, iqr, w, r, *, scroll):
    """B (17,160,160) the papyrus the paint is laid on, grey; K stroke, M painted area, bool; e (17, px of M) today's paint, grey; iqr of B's window (kept for the
    interface; P2 lays grain at the level of B's own papyrus ring, not by IQR); w ink's depth weights; r random stream of its own; scroll: the painted letter's
    scroll (its window's name, e.g. ink.w[i]; keyword only) -> new e. Donors only of that scroll; below the bar (MINDON donors, MINPL places) today's paint"""
    if kind not in KINDS: raise SystemExit('REFUSED: no such version')
    assert L.get('kind') == 'P2' and L['side'] in SIDES, 'REFUSED: not a P2 law'; K, M = np.asarray(K, bool), np.asarray(M, bool); e = np.asarray(e, np.float32); B = np.asarray(B)
    assert B.shape == (len(w),) + K.shape and e.shape == (len(w), int(M.sum())) and not (K & ~M).any(), 'REFUSED: shapes, or stroke outside the painted area'
    sc = scroll_of(scroll)
    if not e.any() or L.get('mix', 1.0) == 0 or not L['scrolls'][sc]['ok']: return e.copy()             # no paint, P2's knob at 0, or too few donors of this scroll: today's paint
    assert B.max() > B.min(), 'REFUSED: P2 needs the papyrus the paint is laid on (B), not a constant array'
    E = np.zeros(B.shape, np.float32); E[:, M] = e; G, cov, _, _ = lay(L['bank'], K, M, r, len(w), L['bank'].sub[sc]); hh, ww = K.shape
    ys, xs = np.nonzero(K); c = (slice(max(ys.min() - RING[1] - PAD, 0), min(ys.max() + 1 + RING[1] + PAD, hh)), slice(max(xs.min() - RING[1] - PAD, 0), min(xs.max() + 1 + RING[1] + PAD, ww)))   # the stroke, its ring, real context
    Bc = B[:, c[0], c[1]].astype(np.float32); Kc = K[c]; s_t = level(band(Bc, 'put', 8), ring(Kc))                  # grain level of the bare papyrus around the painted stroke
    soft = (cv2.GaussianBlur(K.astype(np.float32), (0, 0), SOFT) * M * cov)[c]; a = np.clip(float(L.get('mix', 1.0)) * depth(w)[:, None, None] * soft[None], 0, 1)
    Dc = a * (G[:, c[0], c[1]] * s_t[:, None, None]) - (1 - np.sqrt(1 - a * a)) * band(Bc + E[:, c[0], c[1]], 'own', 8)   # the stroke's finest pattern: real grain IN PLACE of its own
    sk = soft[Kc].mean(); X0 = Bc + E[:, c[0], c[1]]; on = (soft > 0)[None]
    for _ in range(4):                                                                                     # no new voxel past 0 / 255, and the mean over the stroke unchanged per layer,
        Dc = np.where(on, np.clip(X0 + Dc, 0, 255) - X0, Dc)                                               # so the strength stays both in the paint (Ink.level) and in the 8-bit crop
        if sk > 0: Dc -= (Dc[:, Kc].mean(1) / sk)[:, None, None] * soft[None]
    D = np.zeros(B.shape, np.float32); D[:, c[0], c[1]] = Dc; return (E + D)[:, M]
def host(D, ink, i):
    """the papyrus today's paint of item i is laid on in the usual recipe (S) and in XS's own letter: its host crop, as cutter.py / swap4 cut it (window ink.w[i] at I[i][7:9])"""
    h = ink.I[i]; return np.asarray(D.V(ink.w[i])[:, h[7]:h[7] + 160, h[8]:h[8] + 160])
def dress(ink, D, cell, side, root=H, split='SPLIT_P2.json'):
    """fam3d.dress for P2, usual recipe (S) only: today's paint -> P2's, laid on its own host crop. side 'train' in training pools, 'read' for the crops the
    reader is read on; cell = the reader's TRAINING cell in both. Random stream of its own: [2719, i, r's state], r only looked at (as fam3d's [2718, ...]).
    NOT for XS's moved letter: there the paint lands on another letter's papyrus; use under_moved() at the swap's placement (README)."""
    L = law(cell, side, root, split); use0 = type(ink).use; un = lambda x, i: np.unpackbits(x[i]).reshape(160, 160).astype(bool)
    def use(r, mix, cm):
        i, e, k, f = use0(ink, r, mix, cm); g = np.random.default_rng([2719, i, int(r.bit_generator.state['state']['state'] % 2 ** 62)])
        return i, apply('P2', L, host(D, ink, i), un(ink.K, i), un(ink.M, i), np.asarray(e, np.float32), ink.iqr[ink.w[i]], ink.q0, g, scroll=ink.w[i]), k, f
    ink.use = use; return ink
def under_moved(V, ty, tx, dy, dx):
    """XS (swap4 / learn3d): the papyrus letter j's paint lands on, in letter j's OWN frame, when swap4's moved(E, dy, dx) puts it on the crop at (ty, tx) of
    window volume V: V at (ty + dy, tx + dx); rows / columns outside the window repeat the edge (those pixels are cut by moved() anyway)"""
    Hh, Ww = V.shape[1:]; y0, x0 = ty + dy, tx + dx; a0, a1, b0, b1 = max(y0, 0), min(y0 + 160, Hh), max(x0, 0), min(x0 + 160, Ww)
    return np.pad(np.asarray(V[:, a0:a1, b0:b1]), ((0, 0), (a0 - y0, y0 + 160 - a1), (b0 - x0, x0 + 160 - b1)), mode='edge')
