"""ROUND 6b (made by mk_dv6b.py from 593fc3e80ef0fa6615ced0d92019d59b: + the bare twin of a pasted look).
ROUND 6 (lab round6, made by mk_dv6.py from round 5's dv.py 29f5092ea93227944d61e8c25cb77fc1): new are whole_tiles, duo_whole (Pg "whole") and the crop seed handed to a look module that asks for it (CROP).
lab diverse dv.py: the DIVERSE painter = a wrapper on Round 2's painter (train3p4r2 6dacd7bb -> train3arms15 ebc6a6be Swap.duo_fe2, MODE FE3) that changes ONLY what is
drawn per letter (the test rules dd36a1fe section 2). Nothing in the painter lab's folder is edited: install(pool, ...) sets an instance attribute pool.duo = duo_dv on the swap pool that
train3p4r2.build already made, so MixB / MixD / C.Ahead call it exactly where they called Swap.duo.
duo_dv is duo_fe2's text, line for line, with hooks. ALL DIALS OFF -> the hooks draw nothing and change nothing, so the batch stream is Round 2's ((281) 3 (a), checked byte for byte

is keyed by batch index and pair, so rd is too: C.Ahead's helpers give the same batches, (281) 3 (b)).
DIALS (each on / off, each with a written range; the values live in DIALS and are fixed by md5 in READY):
  S  shapes: SP  outline from ANY usable donor item of ink_0B (PHerc0139 / PHerc0814, cgen5 fold 0 train; K >= 2 MIN px, box <= 138 px), drawn with weight = real P4B area density /
                 pool area density (log-area bins, P4B letters' shape[0]); the STRENGTH is the Round 2 faint-bin law draw of the same letter (ink.use, unchanged: k = F x S_i(k) f / KREF_H).
             SS  scale s = exp(U[-a, a]) about the outline's centroid; SR rotation U[-t, t] deg; SW stroke width: K -> {sd_K < d}, d ~ U[-w, w] px (distance threshold; d > 0 dilates, d < 0 erodes)
  P  papyrus: the letter's spot drawn from ALL of HOSTS_P4M's host windows (uniform window, uniform tile, K's box uniform inside the tile with an 11 px margin), K wholly on window label 0
             after (255f)'s strict() (pool label 0 is off BD = dil((T >= 64) | ~P, 8)), E4 ring >= 200 px; strength x iqr(new host) / iqr(item host), as Round 2 does for partners.
  D  depth: per letter, shares A_FE3 / sum x Dirichlet(c x shares) x sum (sum and mean shares kept); offset s4 + j, j in {-1, 0, +1} with P(j != 0) = q.
  E  edge: per letter, the edge curve w(sd) = interp(sd / g, XS_FE, YS_FE), log g ~ U[-b, b] (g > 1 wider / softer, g < 1 sharper); the reach stays <= 11 px (clipped at 11).
  T  texture: per letter texture share m ~ U[m0 - v, m0 + v] (m0 = M_FE2 .76, clipped to [0, 1]); grain: paint x (1 + z G_l), G_l = unit-SD Gaussian-smoothed white noise (l px), z ~ U[0, zmax].
  X  damage: per letter, n ~ Poisson(lam) gaps: a band of width U[2, 6] px across the letter at a uniform angle through a uniform K pixel, paint x (1 - loss) inside it, loss ~ U[.5, 1];
             the LABEL is unchanged (real P4B labels are one component by construction: shape[3] = 1 for all 1 264, so no label breaks).
  Kept as Round 2 ((281) 2): the strength law, F (the cell's), layouts, PUB's real pool, P_FE3 = 0, the crop and augmentation lines."""
import numpy as np, cv2, hashlib, json

# ---------------------------------------------------------------- dial settings (OFF = Round 2). Ranges written in READY with their sources.
OFF = dict(SP=False, DT=0.0, SS=0.0, SR=0.0, SW=0.0, P=False, Dc=None, Dq=0.0, Eb=0.0, Tv=0.0, Tz=0.0, Tl=2.0, Xlam=0.0,
           Wa=0.0, Wl=8.0, Dg=1.0, Sv=0.0, Hh=0.0, Hr0=3.0, Hr1=9.0, SF=None, TX=None, Pm=1.0, Pw=0.0, Sc=1.0, Ro=0.0, Nb=0, Ct=0, Tm=None, Nd=None, Wd=None, Js=0, Ap=None, Rp=None, St=None, Bg=0, Pg=None, Ci=None)
V3KEYS = ('Wa', 'Wl', 'Dg', 'Sv', 'Hh', 'Hr0', 'Hr1', 'SF', 'TX', 'Pm', 'Pw', 'Sc', 'Ro', 'Nb', 'Ct', 'Tm', 'Nd', 'Wd', 'Js', 'Ap', 'Rp', 'St', 'Bg', 'Pg', 'Ci')     # v3 dials (night 20-21 Dec); a dials file without them = these OFF values
DSEED = 28101          # the side stream's own salt ((281)'s number, so it never collides with the painter's 8686 / 6161 / 6262 / 6363 streams)
MARGIN = 11            # = train3arms15.REACH_FE2: the box margin inside the tile
CLEAR = 24      # ((281f) 3 (1), context fix): a moved letter's spot / a P-on partner position needs host label 0 or 255 on K's CANVAS = its box +- CLEAR px (= difftable's CTX_M canvas, where context is counted; Round 2's fixed spots keep it clear)
def is_off(D): return D['DT'] == 0 and D['SP'] is False and D['SS'] == 0 and D['SR'] == 0 and D['SW'] == 0 and D['P'] is False and D['Dc'] is None and D['Dq'] == 0 and D['Eb'] == 0 and D['Tv'] == 0 and D['Tz'] == 0 and D['Xlam'] == 0 and D['Wa'] == 0 and D['Dg'] == 1 and D['Sv'] == 0 and D['Hh'] == 0 and D['SF'] is None and D['TX'] is None and D['Pm'] == 1 and D['Pw'] == 0 and D['Sc'] == 1 and D['Nb'] == 0 and D['Ct'] == 0 and D['Tm'] is None and D['Nd'] is None and D['Wd'] is None and D['Js'] == 0 and D['Ap'] is None and D['Rp'] is None and D['St'] is None and D['Bg'] == 0 and D['Pg'] is None and D['Ci'] is None
def shape_on(D): return D['SP'] is not False or D['SS'] != 0 or D['SR'] != 0 or D['SW'] != 0 or D['Wa'] != 0
def paint_on(D): return D['Dc'] is not None or D['Dq'] != 0 or D['Eb'] != 0 or D['Tv'] != 0 or D['Tz'] != 0 or D['Xlam'] != 0 or D['Dg'] != 1 or D['Sv'] != 0 or D['Hh'] != 0 or D['SF'] is not None or D['TX'] is not None or D['Pm'] != 1 or D['Pw'] != 0 or D['Sc'] != 1 or D['Tm'] is not None or D['Js'] != 0 or D['Ap'] is not None or D['Ci'] is not None
def side_rng(r):
    """a generator keyed by the pair's generator STATE, without advancing it (PCG64's 128-bit state and increment)"""
    st = r.bit_generator.state['state']; a, b = int(st['state']), int(st['inc'])
    return np.random.default_rng([DSEED, a & (2 ** 64 - 1), a >> 64, b & (2 ** 64 - 1), b >> 64])
NEWID = 100000          # v7 Nd: donor-letter ids of the added letters start here (the stock's are < 10 000)
def dials_md5(D): return hashlib.md5(json.dumps(D, sort_keys=True, default=str).encode()).hexdigest()

# ---------------------------------------------------------------- shapes
def own_comp(K):
    """the largest 8-connected component (TABLE v2.1's 'own component')"""
    nc, cc, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8)
    return cc == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if nc > 2 else K.astype(bool)
def donor_only(lab, n_own):
    """v5 Nb / Ct: which stored piece is the donor itself? Pieces by the real letters' own rule (closing & ink = ink: 4-connected pieces); the donor is the one whose px count is the item's own (items column 9).
    That rule also drops the 3 px next to the donor WINDOW's border, so for ink on the tile's edge the count is tried again with a 3 px band left out on the touched sides. No piece, or more than one, of that size: not identified, stored outline kept.
    -> (new uint8 array: 1 = the donor alone, 0 = everything else; bool per item: the donor (or, not identified, any ink) runs into the tile's edge = a letter cut off by its window or tile; counts)"""
    from scipy import ndimage as ndi
    out = (np.asarray(lab) == 1).astype(np.uint8); cut = np.zeros(len(out), bool); c = dict(items=len(out), no_neighbour=0, cleaned=0, by_edge_rule=0, largest_piece_changed=0, not_identified=0, px_removed=0, cut_off=0); SD = ((slice(0, 3), slice(None)), (slice(-3, None), slice(None)), (slice(None), slice(0, 3)), (slice(None), slice(-3, None)))
    edge = lambda k: bool(k[[0, -1]].any() or k[:, [0, -1]].any())
    for i, K in enumerate(out):
        K = K.astype(bool); n = int(n_own[i]); l, nl = ndi.label(K); hit = set((np.flatnonzero(np.bincount(l.ravel())[1:] == n) + 1).tolist()); er = False
        if not hit and edge(K):
            sd = [q for q, v in enumerate((K[0], K[-1], K[:, 0], K[:, -1])) if v.any()]
            for m in range(1, 2 ** len(sd)):
                k = K.copy()
                for b_, q in enumerate(sd):
                    if m >> b_ & 1: k[SD[q]] = False
                hit |= set((np.flatnonzero(np.bincount(l[k], minlength=nl + 1)[1:] == n) + 1).tolist())
            er = len(hit) == 1
        if len(hit) != 1: c['not_identified'] += 1; cut[i] = edge(K); continue
        N = l == hit.pop(); cut[i] = edge(N); c['by_edge_rule'] += er
        if N.sum() == K.sum(): c['no_neighbour'] += 1; continue
        c['cleaned'] += 1; c['px_removed'] += int(K.sum() - N.sum()); c['largest_piece_changed'] += not np.array_equal(own_comp(K), own_comp(N)); out[i] = N
    c['cut_off'] = int(cut.sum()); return out, cut, c
def usable(lab, MIN, fit=160 - 2 * MARGIN):
    """-> bool per item: K = lab == 1 has >= 2 MIN px and its box fits the tile with the margin (duo_fe2's own partner tests)"""
    K = lab == 1; a = K.sum((1, 2)); ok = a >= 2 * MIN
    hy = np.array([np.ptp(np.flatnonzero(k.any(1))) + 1 if k.any() else 999 for k in K]); hx = np.array([np.ptp(np.flatnonzero(k.any(0))) + 1 if k.any() else 999 for k in K])
    return ok & (hy <= fit) & (hx <= fit)
def area_bins(real_area, nbins=12):
    """the training side's own-component area distribution as log-area bins (edges = real quantiles) and shares -> written into the dials file (no letter file ships)"""
    ra = np.log(np.asarray(real_area, float)); e = np.quantile(ra, np.linspace(0, 1, nbins + 1)); e[0] -= 1e-9; e[-1] += 1e-9
    return dict(edges=[float(v) for v in e], share=[float(v) for v in np.histogram(ra, e)[0] / len(ra)], n=int(len(ra)))
def pool_weights(lab, ok, bins):
    """weight per usable item so the pool's own-component area follows the training side's real letters (items outside real's range: weight 0) -> (cumulative p, info)"""
    edges, rs = np.asarray(bins['edges']), np.asarray(bins['share']); nb = len(rs)
    ao = np.array([own_comp(lab[i] == 1).sum() if ok[i] else 0 for i in range(len(lab))], float); b = np.digitize(np.log(np.maximum(ao, 1)), edges) - 1
    inb = ok & (b >= 0) & (b < nb); cnt = np.bincount(b[inb], minlength=nb).astype(float)
    w = np.zeros(len(lab)); w[inb] = rs[b[inb]] / np.maximum(cnt[b[inb]], 1)
    p = w / w.sum(); return np.cumsum(p), dict(usable=int(ok.sum()), weighted=int((w > 0).sum()), pool_per_bin=cnt.astype(int).tolist(), real_share=[round(float(v), 4) for v in rs], empty_bins=int((cnt == 0).sum()))
def bin_items(lab, ok, bins, comp):
    """the usable items of each real area class (pool_weights' classes), grouped by donor COMPONENT (A2: within a class a component is drawn uniformly, then one of its items, so one component's
    many items do not repeat its outline) -> (per class: list of item arrays, one per component; the classes' real shares renormalised over non-empty classes)"""
    edges, rs = np.asarray(bins['edges']), np.asarray(bins['share']); nb = len(rs)
    ao = np.array([own_comp(lab[i] == 1).sum() if ok[i] else 0 for i in range(len(lab))], float); b = np.digitize(np.log(np.maximum(ao, 1)), edges) - 1
    inb = ok & (b >= 0) & (b < nb); comp = np.asarray(comp); its = []
    for c in range(nb):
        q = np.flatnonzero(inb & (b == c)); its.append([q[comp[q] == u] for u in np.unique(comp[q])])
    sh = np.array([rs[c] if len(its[c]) else 0. for c in range(nb)]); return its, sh / sh.sum()
def warp_field(seed, amp, ell, P3):
    """v3 Wa: a smooth random displacement field on the 3P canvas: control points every ell px with N(0, amp) offsets (y and x), bicubic upsampled -> (map_y, map_x) for cv2.remap"""
    g = np.random.default_rng(seed); n = int(np.ceil(P3 / ell)) + 3; U = g.normal(0, amp, (2, n, n)).astype(np.float32); sz = int(round(ell * (n - 1)))
    F = [cv2.resize(u, (sz, sz), interpolation=cv2.INTER_CUBIC)[:P3, :P3] for u in U]; Y, X = np.mgrid[:P3, :P3].astype(np.float32); return Y + F[0], X + F[1]
def transform(K, M, s, th, d, cy=None, cx=None, warp=None, ro=0.0):
    """K (label outline) and M (halo) on a 160 tile -> scaled by s and rotated by th deg about K's centroid, then K -> {sd_K < d} (d > 0 dilates, d < 0 erodes; M dilated by max(d, 0));
    returned cropped to K's box on a canvas big enough to hold them: (Kc, Mc, (oy, ox) = the canvas offset of Kc's box). None if K vanishes."""
    P = 160; Kp = np.zeros((3 * P, 3 * P), np.uint8); Mp = np.zeros_like(Kp); Kp[P:2 * P, P:2 * P] = K; Mp[P:2 * P, P:2 * P] = M
    ys, xs = np.nonzero(K); c = (float(xs.mean()) + P, float(ys.mean()) + P) if cy is None else (float(cx) + P, float(cy) + P)          # v6: a given centre, so that a donor and its neighbours turn together
    if s != 1 or th != 0:
        A = cv2.getRotationMatrix2D(c, float(th), float(s))
        if ro: Kp = (cv2.warpAffine(cv2.GaussianBlur(Kp.astype(np.float32), (0, 0), float(ro)), A, Kp.shape[::-1], flags=cv2.INTER_CUBIC) >= .5).astype(np.uint8)          # v4 Ro: the px mask blurred by ro px BEFORE the turn / scale, cubic, same .5 cut: the turn no longer adds px-level roughness (tests/synth_turn.py 'c<ro>'); the halo M is left as in v2
        else: Kp = (cv2.warpAffine(Kp.astype(np.float32), A, Kp.shape[::-1], flags=cv2.INTER_LINEAR) >= .5).astype(np.uint8)
        Mp = (cv2.warpAffine(Mp.astype(np.float32), A, Mp.shape[::-1], flags=cv2.INTER_LINEAR) >= .5).astype(np.uint8)
    if warp is not None:          # v3 Wa: elastic warp of the outline (and its halo) after scale / rotation, before the stroke-width step
        my_, mx_ = warp_field(warp[0], warp[1], warp[2], 3 * P)
        Kp = (cv2.remap(Kp.astype(np.float32), mx_, my_, cv2.INTER_LINEAR, borderValue=0) >= .5).astype(np.uint8); Mp = (cv2.remap(Mp.astype(np.float32), mx_, my_, cv2.INTER_LINEAR, borderValue=0) >= .5).astype(np.uint8)
    if d != 0:
        Kb = Kp.astype(bool)
        if d > 0: dout = cv2.distanceTransform((~Kb).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); Kp = (Kb | (dout < d)).astype(np.uint8); Mp = (Mp.astype(bool) | (dout < d)).astype(np.uint8)
        else: din = cv2.distanceTransform(np.pad(Kb, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; Kp = (Kb & (din > -d)).astype(np.uint8)
    Kb = Kp.astype(bool)
    if not Kb.any(): return None
    ys, xs = np.nonzero(Kb); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    Mb = Mp.astype(bool) | Kb; my, mx = np.nonzero(Mb)
    return Kb[y0:y1, x0:x1], Mb, (int(y0), int(x0))
def apart(K, N, M, s, th, d, warp=None, ro=0.0):
    """v6 Nb 2: K = a donor N and its neighbours' ink on one tile -> transform()'s output with the neighbours kept as separate pieces. Both get the same scale, turn, blur and stroke step about the same centre, each on its own; then the neighbours lose every px closer to the
    donor than they were in the stored tile (that smallest distance x scale, at least 2 px = one empty px between). No free number. If a neighbour then is as large as the donor or larger, the test and the size classes would take IT for the letter: the donor is returned alone."""
    ys, xs = np.nonzero(K); cy, cx = float(ys.mean()), float(xs.mean()); R = K & ~N; gap = float(cv2.distanceTransform((~N).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[R].min())
    a = transform(N, M, s, th, d, cy, cx, warp, ro); b = transform(R, M, s, th, d, cy, cx, warp, ro)
    if a is None or b is None: return a
    def full(o): z = np.zeros(o[1].shape, bool); y, x = o[2]; z[y:y + o[0].shape[0], x:x + o[0].shape[1]] = o[0]; return z
    A, B = full(a), full(b); B &= cv2.distanceTransform((~A).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= max(gap * s, 2.)
    if not B.any(): return a
    nc, _, st, _ = cv2.connectedComponentsWithStats(B.astype(np.uint8), connectivity=8)
    if st[1:, cv2.CC_STAT_AREA].max() >= own_comp(A).sum(): return a
    U = A | B; ys, xs = np.nonzero(U); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1; return U[y0:y1, x0:x1], a[1] | b[1], (int(y0), int(x0))
class WList(list):
    """v7 Wd: one area class's donor components with their cumulative weights; a plain list draws uniformly, as before"""
    cw = None
def pick(rd, items):
    """one item: a donor component of the class (uniform, or by its weight), then one of its items"""
    cw = getattr(items, 'cw', None); g = items[int(rd.integers(len(items)))] if cw is None else items[min(int(np.searchsorted(cw, rd.random(), 'right')), len(items) - 1)]; return int(g[int(rd.integers(len(g)))])
def pinned(spec):
    """v7: a donor or weight file named in the dials {'path', 'md5'}, md5-checked"""
    import os; f = os.path.join(os.environ['DV_DONORS'], os.path.basename(spec['path'])) if os.environ.get('DV_DONORS') else spec['path']          #
    hashlib.md5(open(f, 'rb').read()).hexdigest() == spec['md5'] or (_ for _ in ()).throw(AssertionError('dv: donor / weight file md5')); return np.load(f)
def weigh(BI, BS, ids, spec):
    """v7 Wd: file with 'comp' (donor letter ids) and 'w' (> 0; mean weight 1 over the unweighted draw). A letter's chance = its v6 chance x w: class shares x the class's mean weight, inside a class by weight. Every donor of the pool must have a weight."""
    z = pinned(spec); W = dict(zip(z['comp'].tolist(), z['w'].astype(float).tolist())); out, sh = [], np.zeros(len(BS))
    for c, g in enumerate(BI):
        v = np.array([W[int(ids[x[0]])] for x in g]); (len(g) == 0 or (v > 0).all()) or (_ for _ in ()).throw(AssertionError('dv: weights must be > 0')); q = WList(g)
        if len(g): q.cw = np.cumsum(v / v.sum()); sh[c] = BS[c] * v.mean()
        out.append(q)
    return out, sh / sh.sum()
def draw_shape(rd, D, ink_lab, ink_M_un, cum, i0, MIN, items=None, own=None):
    """-> (item whose outline is used, K box crop, the halo on the same 3P canvas, box offset) for one letter. SP off -> the drawn item i0's own outline."""
    for _ in range(20):
        it = (pick(rd, items) if items is not None else int(np.searchsorted(cum, rd.random(), 'right'))) if D['SP'] else i0      # items: the pair's drawn area class (A2)
        s = float(np.exp(rd.uniform(-D['SS'], D['SS']))) if D['SS'] else 1.0; th = float(rd.uniform(-D['SR'], D['SR'])) if D['SR'] else 0.0; d = float(rd.uniform(-D['SW'], D['SW'])) if D['SW'] else 0.0
        wp = (int(rd.integers(2 ** 62)), float(D['Wa']), float(D['Wl'])) if D['Wa'] else None
        K_ = ink_lab[it] == 1; N_ = own[it] == 1 if own is not None else K_          # v6 Nb 2 (own = the donors alone)
        o = transform(K_, ink_M_un(it), s, th, d, warp=wp, ro=float(D['Ro'])) if own is None or np.array_equal(N_, K_) else apart(K_, N_, ink_M_un(it), s, th, d, wp, float(D['Ro']))
        if o is None: continue
        Kc = o[0]
        if Kc.sum() < 2 * MIN or Kc.shape[0] > 160 - 2 * MARGIN or Kc.shape[1] > 160 - 2 * MARGIN: continue
        return it, Kc, o[1], o[2], (s, th, d)
    return None
def place(Kc, Mfull, off, dy, dx):
    """the outline box crop Kc put with its top-left at (dy, dx) on a 160 tile; the halo moved with it (clipped to the tile)"""
    K = np.zeros((160, 160), bool); K[dy:dy + Kc.shape[0], dx:dx + Kc.shape[1]] = Kc
    P3 = Mfull.shape[0]; oy, ox = off; sy, sx = oy - dy, ox - dx; M = np.zeros((160, 160), bool)
    y0, x0 = max(sy, 0), max(sx, 0); y1, x1 = min(sy + 160, P3), min(sx + 160, P3); M[y0 - sy:y1 - sy, x0 - sx:x1 - sx] = Mfull[y0:y1, x0:x1]; return K, M | K

# ---------------------------------------------------------------- per-letter paint parameters and the paint itself
def draw_paint(rd, D, X15):
    """-> dict of one letter's paint parameters (Round 2's values where a dial is off)"""
    A = np.array(X15.A_FE3, float); sh = A / A.sum(); p = dict(A=tuple(X15.A_FE3), j=0, g=1.0, m=float(X15.M_FE2), z=0.0, gaps=[])
    if D['Dc'] is not None: p['A'] = tuple(float(v) for v in rd.dirichlet(D['Dc'] * sh) * A.sum())
    if D['Ap'] is not None: p['off'], p['A'] = tuple(int(o) for o, _ in D['Ap']), tuple(float(v) for _, v in D['Ap'])          # loop round 4 Ap: another depth shape; no draw
    if D['Dq']: u = rd.random(); p['j'] = (-1 if rd.random() < .5 else 1) if u < D['Dq'] else 0
    if D['Js']: p['j'] += int(D['Js'])          # loop round 2 Js: every letter's paint moved by a fixed number of layers (+ = deeper); no draw is made, so spots, outlines and strengths stay the parent's
    if D['Eb']: p['g'] = float(np.exp(rd.uniform(-D['Eb'], D['Eb'])))
    if D['Tv']: p['m'] = float(np.clip(rd.uniform(X15.M_FE2 - D['Tv'], X15.M_FE2 + D['Tv']), 0, 1))
    if D['Tm'] is not None: p['m'] = float(D['Tm'])                                                               # v5 Tm (= v3b's): fixed texture share m (0 = the paint is flat, the papyrus texture is only added to; 1 = purely multiplicative). None = Round 2's .76
    if D['Tz']: p['z'] = float(rd.uniform(0, D['Tz'])); p['gseed'] = int(rd.integers(2 ** 62))
    if D['Xlam']:
        for _ in range(int(rd.poisson(D['Xlam']))): p['gaps'].append((float(rd.uniform(2, 6)), float(rd.uniform(0, np.pi)), float(rd.random()), float(rd.uniform(.5, 1))))
    if D['Dg'] != 1: p['A'] = tuple(a * D['Dg'] if o >= 1 else a for o, a in zip(X15.OFF_FE3, p['A']))          # v3 Dg: depth gain on the deep layers (offsets >= +1)
    if D['Sc'] != 1: p['sc'] = float(D['Sc'])                                                                     # v3 Sc: strength compression about the mean letter (k = 1 is the mean letter, KREF_H): k -> 1 + Sc (k - 1)
    if D['Sv']: p['ks'] = float(np.exp(D['Sv'] * rd.standard_normal() - .5 * D['Sv'] ** 2))                       # v3 Sv: per-letter strength spread, lognormal, mean 1
    if D['Hh']: p['h'] = (float(D['Hh']), float(D['Hr0']), float(D['Hr1']))                                       # v3 Hh: halo ring
    if D['SF'] is not None: p['sf'] = True                                                                         # v3 SF: scan filter module
    if D['TX'] is not None: p['tx'] = int(rd.integers(2 ** 62))                                                    # v3 TX: texture / damage module (its own seed)
    if D['Pm'] != 1 or D['Pw']: p['pol'] = float(D['Pm'] + (rd.uniform(-D['Pw'], D['Pw']) if D['Pw'] else 0.))    # v3 polarity: signed multiplier on the letter's paint (1 bright = Round 2, 0 neutral, < 0 dark)
    if D['Ci'] is not None: p['ci'] = int(side_rng(rd).integers(2 ** 62))          # round 5 Ci: the letter's own seed for the clear-ink look; rd isn't advanced, so spots and outlines stay the parent's
    return p
def w_dv(K, g, X15):
    """FE's edge weight from K with the sd axis stretched by g (g = 1 -> X15.w_fe itself); support clipped at sd < 11 (the reach)"""
    if g == 1.0: return X15.w_fe(K)
    K = np.asarray(K, bool); din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; dout = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sd = dout.astype(np.float64) - din.astype(np.float64); w = np.interp(sd / g, X15.XS_FE, X15.YS_FE); w[sd >= X15.XS_FE[-1]] = 0; return w
def gapmask(K, gaps):
    """multiplier field (1 inside, 1 - loss in each gap band) for the damage dial"""
    f = np.ones(K.shape, np.float64)
    if not gaps: return f
    ys, xs = np.nonzero(K); Y, X = np.mgrid[:K.shape[0], :K.shape[1]]
    for wd, ang, u, loss in gaps:
        q = int(u * len(ys)) % len(ys); cy, cx = ys[q], xs[q]; dist = np.abs((Y - cy) * np.cos(ang) - (X - cx) * np.sin(ang)); f[dist < wd / 2] *= (1 - loss)
    return f
def bare_dv(B, k, s_, K, p, X15):
    """round 6b: the look module's own bare twin of fe3_dv's Ci paint, for the other view; None if the look has none"""
    if 'ci' not in p or not hasattr(MODS['Ci'], 'bare') or s_ < 0: return None
    K = np.asarray(K, bool); w = w_dv(K, p['g'], X15); O = MODS['Ci'].bare(B, K, w, int(s_) + int(p['j']), k, p['ci'], **{q: MODS['Ci_args'][q] for q in ('tab', 'tab_md5')}, **(dict(crop=p.get('crop', p['ci'])) if getattr(MODS['Ci'], 'CROP', False) else {}))
    (O.shape == B.shape and np.isfinite(O).all() and not O[:, ~(w > 0)].any()) or (_ for _ in ()).throw(AssertionError('dv Ci: bare twin outside the reach')); return O
def fe3_dv(B, k, m, s_, K, p, X15):
    """fe3's form with ONE letter's drawn parameters: layers s_ + j + OFF_FE3, amounts p['A'], edge w_dv(g), texture share p['m'], grain z, gaps. k is passed in (the Round 2 law's
    k = F x mean over the ITEM's halo of the column sum / KREF_H, computed by the caller exactly as fe3 does). With Round 2's parameters this is fe3's arithmetic (unit-checked)."""
    if not np.asarray(m, bool).any() or s_ < 0: return np.zeros(B.shape, np.float64)
    if 'sc' in p: k = 1. + p['sc'] * (k - 1.)
    K = np.asarray(K, bool); m = np.asarray(m, bool); w = w_dv(K, p['g'], X15); sup = w > 0; Bf = np.asarray(B, np.float64); O = np.zeros(B.shape, np.float64); M_ = p['m']
    if 'ci' in p:          # round 5 Ci: the clear-ink look replaces the layers below; it may only act inside this letter's reach
        O = MODS['Ci'].paint(B, K, w, int(s_) + int(p['j']), k, p['ci'], **{q: MODS['Ci_args'][q] for q in ('tab', 'tab_md5')}, **(dict(crop=p.get('crop', p['ci'])) if getattr(MODS['Ci'], 'CROP', False) else {})); (O.shape == B.shape and np.isfinite(O).all() and not O[:, ~sup].any()) or (_ for _ in ()).throw(AssertionError('dv Ci: paint outside the reach')); return O
    gr = 1.0
    if p['z'] > 0:
        n = np.random.default_rng(p['gseed']).standard_normal((160, 160)); n = cv2.GaussianBlur(n, (0, 0), 2.0); n /= max(n.std(), 1e-12); gr = np.clip(1 + p['z'] * n, 0, None)[sup]
    gm = gapmask(K, p['gaps'])[sup] if p['gaps'] else 1.0
    if 'h' in p: sdh = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * (~K)
    for o, A in zip(p.get('off', X15.OFF_FE3), p['A']):
        z = int(s_) + int(p['j']) + o
        if not 0 <= z < B.shape[0]: continue
        mo = float(Bf[z][m].mean()); mw = float((w[sup] * Bf[z][sup]).sum() / w[sup].sum()); (mw > 0) or (_ for _ in ()).throw(AssertionError('FE3dv: weighted layer mean not positive'))
        O[z][sup] = (k * p['ks'] if 'ks' in p else k) * A * mo * w[sup] * ((1 - M_) + M_ * Bf[z][sup] / mw) * gr * gm
        if 'h' in p:          # v3 halo: a ring outside K at sd in (r0, r1] px, amplitude h x the letter's own k A mo (signed: h < 0 darkens); inside the 11 px reach, so the pair rules still hold
            ring = (sdh > p['h'][1]) & (sdh <= p['h'][2]); O[z][ring] += (k * p['ks'] if 'ks' in p else k) * A * mo * p['h'][0]
    if 'tx' in p: O = MODS['TX'].apply(O, K=K, sup=sup, seed=p['tx'], **MODS['TX_args'])
    if 'pol' in p: O = O * p['pol']          # polarity is the true ink's property: before the scan filter
    if 'sf' in p: O = MODS['SF'].apply(O, K=K, s=int(s_) + int(p['j']), **MODS['SF_args'])
    return O
def k_of(E, m, X15):
    """fe3's own k line"""
    return X15.F_FE3 * float(np.asarray(E, np.float64)[:, m].sum(0).mean()) / X15.KREF_H

# ---------------------------------------------------------------- spots
class Donors:
    """loop round 4 Rp: real faint letters of the named windows as donors: outline, own CT and a bare place of the same window"""
    def __init__(s, pool, spec, MIN):
        need = lambda c, m: c or (_ for _ in ()).throw(AssertionError('dv Rp: ' + m)); need(spec['ink'] in ('sham', 'prof', 'real'), 'ink'); s.ink, s.p = spec['ink'], pool; s.L, lab, s.W, s.Q = [], [], [], []
        s.n = dict(letters=len(spec['letters']), size=0, edge=0, empty_ct=0, ring=0, no_bare_place=0); cc = {}
        for name, area, y, x in spec['letters']:
            need(name in pool.ix, 'a donor window is not in the training pool'); w = pool.ix[name]; l = pool.lab[w]; HW = l.shape[-1]
            if w not in cc: cc = {w: cv2.connectedComponents((l == 1).astype(np.uint8), connectivity=4)[1]}
            ys, xs = np.nonzero(cc[w] == cc[w][y, x]); need(l[y, x] == 1 and abs(len(ys) - area) <= .02 * area, f'donor letter {name} {y} {x} is not the listed one'); hy, hx = int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1
            if len(ys) < 2 * MIN or max(hy, hx) > 160 - 2 * MARGIN: s.n['size'] += 1; continue
            if min(ys.min(), xs.min()) < MARGIN or max(ys.max(), xs.max()) >= HW - MARGIN: s.n['edge'] += 1; continue
            y0, x0 = (int(np.clip(int(v.min()) - (160 - h) // 2, 0, HW - 160)) for v, h in ((ys, hy), (xs, hx)))          # the 160 px tile with the letter as near its middle as the window allows
            K = np.zeros((160, 160), bool); K[ys - y0, xs - x0] = True; q = l[y0:y0 + 160, x0:x0 + 160]; wt, ring = s.geom(K, hostink(q) & ~K)
            if (np.asarray(pool.v[w][:, y0:y0 + 160, x0:x0 + 160]) == 0).mean(0)[wt > 0].mean() >= .01: s.n['empty_ct'] += 1; continue
            if (ring & (q == 0)).sum() < 200: s.n['ring'] += 1; continue
            q = s.places(w, K, wt > 0, ring)
            if not len(q): s.n['no_bare_place'] += 1; continue
            s.L.append((w, y0, x0)); lab.append(K); s.W.append(wt); s.Q.append(tuple(int(v) for v in q[int(np.random.default_rng([DSEED, w, y0, x0]).integers(len(q)))]))          # one fixed bare place a donor: its bare patch comes back as often as its ink patch
        need(len(lab) > 0, 'no donor letter'); s.lab = np.stack(lab).astype(np.uint8); s.n['kept'] = len(lab); s.n['windows'] = len({q[0] for q in s.L})
    @staticmethod
    def geom(K, other=None):
        """-> blending weight (1 up to 5 px outside K, 0 at 11 px; 0 on and next to other ink, rising to 1 over 5 px, but always 1 on K), ring 11-20 px"""
        d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64); w = np.clip((MARGIN - d) / (MARGIN - 5), 0, 1)
        if other is not None and other.any(): w = np.where(K, 1., w * np.clip((cv2.distanceTransform((~other).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64) - 1) / 5, 0, 1))
        return w, (d >= MARGIN) & (d <= 20)
    def places(s, w, K, sup, ring):
        """the top-left corners in window w (every 8 px; all of them if that finds none) at which the whole patch lies on label 0 with no empty CT and its ring holds >= 200 px of label 0"""
        b = ((np.asarray(s.p.lab[w]) != 0) | (np.asarray(s.p.v[w]) == 0).any(0)).astype(np.float32); a = cv2.matchTemplate(b, sup.astype(np.float32), cv2.TM_CCORR) < .5; g = cv2.matchTemplate(1 - b, ring.astype(np.float32), cv2.TM_CCORR) >= 199.5; q = a & g; h = np.argwhere(q[::8, ::8]) * 8; return h if len(h) else np.argwhere(q)
    def patch(s, w, y0, x0, ring, host, hring, f):
        """the 160 px tile at (y0, x0) of window w, levelled per layer to the host's ring; f = iqr(host) / iqr(donor)"""
        V = np.asarray(s.p.v[w][:, y0:y0 + 160, x0:x0 + 160], np.float64); r_ = ring & (np.asarray(s.p.lab[w][y0:y0 + 160, x0:x0 + 160]) == 0); return host[:, hring].mean(1)[:, None, None] + (V - V[:, r_].mean(1)[:, None, None]) * f
    def pair(s, B, box, w, its, KK, st):
        """-> per letter (P1, P0, weight) on the host tile B, or None if a letter's ring there holds < 200 bare px (then the pair is drawn again: no label without ink)"""
        Bf = np.asarray(B, np.float64); out = []; bad = False
        for it, K in zip(its, KK):
            dw, y0, x0 = s.L[it]; K0 = s.lab[it] == 1; wt, ring = s.W[it], s.geom(K0)[1]; y1, x1 = s.Q[it]
            (a, b), (c, d) = ((int(np.flatnonzero(K.any(1))[0]), int(np.flatnonzero(K.any(0))[0])), (int(np.flatnonzero(K0.any(1))[0]), int(np.flatnonzero(K0.any(0))[0]))); rh = s.geom(K)[1] & (box == 0)
            if rh.sum() < 200: bad = True; continue
            f = float(st[w][1]) / float(st[dw][1]); dy, dx = a - c, b - d; mv = lambda v: moved_(v, dy, dx); out.append((mv(s.patch(dw, y0, x0, ring, Bf, rh, f)), mv(s.patch(dw, y1, x1, ring, Bf, rh, f)), mv(wt)))
        return None if bad else out
def moved_(a, dy, dx):
    """the tile moved by (dy, dx); the uncovered rim is 0 and never used (the weight is 0 there: every patch lies >= 11 px inside both tiles)"""
    o = np.zeros_like(a); h, w = a.shape[-2:]; o[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = a[..., max(-dy, 0):h - max(dy, 0), max(-dx, 0):w - max(dx, 0)]; return o
def paste(B, Pa, Pb, wa, wb):
    """B with patch Pa blended in by wa and Pb by wb (where both reach a px, their weights are scaled to a sum of 1)"""
    Bf = np.asarray(B, np.float64); n = np.maximum(wa + wb, 1); return Bf + (wa / n) * (Pa - Bf) + (wb / n) * (Pb - Bf)
def prof_paint(B2, R, K, X15):
    """r4prof: the parent's edge and texture share, but each layer's amount set so that the view's mean over K is that of the real patch R"""
    w = X15.w_fe(K); sup = w > 0; O = np.zeros(B2.shape, np.float64); m = float(X15.M_FE2); k = K[sup]
    for z in range(len(B2)):
        a = float(R[z][K].mean() - B2[z][K].mean()); mw = float((w[sup] * B2[z][sup]).sum() / w[sup].sum()); t = w[sup] * ((1 - m) + m * B2[z][sup] / max(mw, 1e-6)); O[z][sup] = a * t / t[k].mean()
    return O
def batch_seed(r):
    """the training's own batch seed: first entry of the key every pair generator is made from ([seed, 8686, batch, pair])"""
    e = r.bit_generator.seed_seq.entropy; isinstance(e, (list, tuple)) or (_ for _ in ()).throw(AssertionError('dv: pair generator without a key')); return int(e[0])
def bare_far(l, ty, tx, d=8):
    """round 5 Bg: px of the 160 tile at (ty, tx) that the window's label map calls bare (0) and that lie >= d px from any labelled ink, ink outside the tile included"""
    y0, x0 = max(ty - d, 0), max(tx - d, 0); q = np.asarray(l[y0:ty + 160 + d, x0:tx + 160 + d]); b = q == 0; HI = hostink(q)
    if HI.any(): b &= cv2.distanceTransform((~HI).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= d
    return b[ty - y0:ty - y0 + 160, tx - x0:tx - x0 + 160]
def paint_only(D, k): return not paint_on(dict(D, **{k: None}))
def page_tile(rd, gen, spec):
    """a fresh page of writing -> (160 px ink mask, letter ids on it), cut where the middle 128 px hold >= min_px of odd AND of even letters"""
    n = int(spec['size'])
    for _ in range(20):
        S = gen.scribe(rd, float(rd.uniform(*spec['pitch'])))
        if spec.get('height'): v = (S['h'] / S['pitch'] - .45) / .2; k = (spec['height'][0] + v * (spec['height'][1] - spec['height'][0])) * S['pitch'] / S['h']; S['h'] *= k; S['pen'] *= k
        f = float(spec.get('pen', 1)); S['gap'] += (f - 1) * S['pen'] / S['h']; S['pen'] *= f; M, ID, _, S = gen.page(rd, S, n); I = [cv2.integral(((ID > 0) & (ID % 2 == q)).astype(np.uint8)) for q in (1, 0)]
        c = [(i[128:, 128:] - i[:-128, 128:] - i[128:, :-128] + i[:-128, :-128])[16:n - 144 + 1, 16:n - 144 + 1] for i in I]; q = np.argwhere((c[0] >= spec['min_px']) & (c[1] >= spec['min_px']))
        if len(q): y, x = (int(v) for v in q[int(rd.integers(len(q)))]); return ID[y:y + 160, x:x + 160].copy()
    raise AssertionError('dv Pg: no page tile')
def whole_tiles(rd, gen, spec):
    """round 6 whole: two 160 px tiles of ONE fresh page (one scribe), each centred like a real training crop: on a random ink px, moved by up to 64 px, with lo to hi ink px in its middle 128 px -> two id maps"""
    n = int(spec['size']); lo, hi = spec['whole']; c = (slice(16, 144),) * 2
    for _ in range(20):
        S = gen.scribe(rd, float(rd.uniform(*spec['pitch'])))
        if spec.get('height'): v = (S['h'] / S['pitch'] - .45) / .2; k = (spec['height'][0] + v * (spec['height'][1] - spec['height'][0])) * S['pitch'] / S['h']; S['h'] *= k; S['pen'] *= k
        f = float(spec.get('pen', 1)); S['gap'] += (f - 1) * S['pen'] / S['h']; S['pen'] *= f; ID = gen.page(rd, S, n)[1]; q = np.argwhere(ID > 0); o = []
        if not len(q): continue
        for _ in range(60):
            y, x = (int(v) for v in q[int(rd.integers(len(q)))] + rd.integers(-64, 64, 2) - 80)
            if min(y, x) < 0 or max(y, x) > n - 160: continue
            T = ID[y:y + 160, x:x + 160]
            if lo <= int((T[c] > 0).sum()) <= hi: o.append(T.copy())
            if len(o) == 2: return o
    raise AssertionError('dv whole: no page tile')
def page_pieces(rd, ID0, draw):
    """the control: pieces from draw() scattered over the tile, 12 px or more apart, until the odd and the even group each hold the px of the page tile ID0 in the middle 128 px -> ids, or None"""
    c = (slice(16, 144),) * 2; O = np.zeros_like(ID0); far = np.ones(O.shape, bool); have = [0, 0]; g = 0
    for q in (1, 0):
        want = int(((ID0 > 0) & (ID0 % 2 == q))[c].sum())
        for _ in range(60):
            if have[q] >= want: break
            K = draw(); y, x = int(rd.integers(0, 160 - K.shape[0] + 1)), int(rd.integers(0, 160 - K.shape[1] + 1)); F = np.zeros(O.shape, bool); F[y:y + K.shape[0], x:x + K.shape[1]] = K; add = int(F[c].sum())
            if add < 60 or not far[F].all() or have[q] + add > 1.5 * want + 300: continue
            g += 1; O[F] = 2 * g + q; have[q] += add; far = cv2.distanceTransform((O == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 12
        if have[q] < .5 * want: return None
    return O
def page_fit(ID, box):
    """the strokes that may be painted on this host tile -> (ids kept, px lost). A stroke px needs host label 0 and >= CLEAR px to the host's own ink; pieces under 60 px are dropped"""
    HI = hostink(box); bad = box != 0
    if HI.any(): bad |= cv2.distanceTransform((~HI).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) < CLEAR
    keep = np.where(bad, 0, ID); nc, cc, st, _ = cv2.connectedComponentsWithStats((keep > 0).astype(np.uint8), connectivity=8); small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < 60)
    if len(small): keep[np.isin(cc, small)] = 0
    return keep, (ID > 0) & (keep == 0)
def hostink(box): return (box > 0) & (box != 255)
def clear_box(ink_, y0, y1, x0, x1):
    """no host ink on the canvas of an outline whose box is rows y0..y1-1, cols x0..x1-1 (the box +- CLEAR px, clipped to the tile)"""
    return not ink_[max(y0 - CLEAR, 0):y1 + CLEAR, max(x0 - CLEAR, 0):x1 + CLEAR].any()
class Spots:
    """papyrus dial: host windows of HOSTS_P4M (the remapped ink.w set) that are in the swap pool; a spot = (window index, ty, tx)"""
    def __init__(s, pool, ink):
        s.ws = sorted({pool.ix[w] for w in set(ink.w)}); s.names = [pool.w[w] for w in s.ws]
    def draw(s, rd, pool, Kc, n=60):
        hy, hx = Kc.shape
        for _ in range(n):
            w = s.ws[int(rd.integers(len(s.ws)))]; H, W = pool.lab[w].shape[-2:]; ty, tx = int(rd.integers(0, H - 160 + 1)), int(rd.integers(0, W - 160 + 1))
            dy, dx = int(rd.integers(MARGIN, 160 - MARGIN - hy + 1)), int(rd.integers(MARGIN, 160 - MARGIN - hx + 1)); box = np.asarray(pool.lab[w][ty:ty + 160, tx:tx + 160])
            if (box[dy:dy + hy, dx:dx + hx][Kc] == 0).all() and clear_box(hostink(box), dy, dy + hy, dx, dx + hx): return w, ty, tx, dy, dx
        return None

def canon24(K):
    """variety.canon (192 px canvas centred on the centroid, 48 x 48 block means) pooled 2 x 2 -> 24 x 24"""
    K = np.asarray(K, bool); ys, xs = np.nonzero(K); cy, cx = int(round(ys.mean())), int(round(xs.mean())); C = np.zeros((192, 192), np.float32)
    y0, x0 = cy - 96, cx - 96; sy0, sx0 = max(y0, 0), max(x0, 0); sy1, sx1 = min(y0 + 192, K.shape[0]), min(x0 + 192, K.shape[1])
    C[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = K[sy0:sy1, sx0:sx1]; return C.reshape(24, 8, 24, 8).mean((1, 3)).ravel()
def trim_typical(its, lab, comp, dt, sc=None, knn=10):
    """v3 DT ((281i) 5). ISOLATION SCORE of an item = mean (1 - soft IoU) to its knn nearest items in OTHER donor components of the same area class (own-component canon24); a component's isolation
    score = the median of its items' scores. DT drops the round(dt x n) components with the HIGHEST isolation (the most isolated), keeping >= 1. Donor items only: no real letter enters the score.
    Deterministic. -> (its trimmed, info per class: n / kept / dropped components, score cut, sign check, dropped share by donor scroll, kept-item md5)"""
    out, inf = [], []; comp = np.asarray(comp); sc = None if sc is None else np.asarray(sc)
    for ci, g in enumerate(its):
        if len(g) < 2: out.append(g); inf.append(dict(cls=ci, n=len(g), kept=len(g), dropped=0, cut=None, sign_ok=None)); continue
        q = np.concatenate(g); cq = comp[q]; X = np.stack([canon24(own_comp(lab[i] == 1)) for i in q])
        Dm = np.empty((len(q), len(q)), np.float32)
        for a in range(0, len(q), 64): A = X[a:a + 64, None]; Dm[a:a + 64] = 1 - np.minimum(A, X[None]).sum(2) / np.maximum(np.maximum(A, X[None]).sum(2), 1e-9)
        Dm[cq[:, None] == cq[None, :]] = np.inf; k = min(knn, int(np.isfinite(Dm).sum(1).min())) if np.isfinite(Dm).any() else 0
        sc_i = np.sort(Dm, 1)[:, :max(k, 1)].mean(1) if k else np.zeros(len(q)); s_c = np.array([float(np.median(sc_i[cq == comp[x[0]]])) for x in g])
        nd = min(int(round(dt * len(g))), len(g) - 1); order = np.argsort(s_c, kind='stable'); keep = np.sort(order[:len(g) - nd]); drop = np.sort(order[len(g) - nd:])
        d = dict(cls=ci, n=len(g), kept=int(len(keep)), dropped=int(len(drop)), cut=float(np.sort(s_c)[len(keep) - 1]),
                 iso_med_kept=float(np.median(s_c[keep])), iso_med_dropped=float(np.median(s_c[drop])) if len(drop) else None)
        d['sign_ok'] = None if not len(drop) else bool(d['iso_med_dropped'] > d['iso_med_kept'])
        if sc is not None:
            sg = np.array([sc[x[0]] for x in g]); d['by_scroll'] = {str(u): dict(n=int((sg == u).sum()), dropped=int((sg[drop] == u).sum()) if len(drop) else 0) for u in np.unique(sg)}
        out.append([g[j] for j in keep]); inf.append(d)
    return out, inf
MODS = {}
def load_mod(name, spec):
    """v3 SF / TX: spec = {'path': module file, 'md5': its md5, 'args': {...}}; the module's apply(O, ...) returns the letter's paint field (same shape). md5-checked."""
    import importlib.util as iu; hashlib.md5(open(spec['path'], 'rb').read()).hexdigest() == spec['md5'] or (_ for _ in ()).throw(AssertionError(f'dv: {name} module md5'))
    sp = iu.spec_from_file_location(f'dvmod_{name}', spec['path']); m = iu.module_from_spec(sp); sp.loader.exec_module(m); MODS[name] = m; MODS[name + '_args'] = dict(spec.get('args', {}))
# ---------------------------------------------------------------- the pair draw
def install(pool, ink, px, X15, D, log=None):
    """pool = the swap pool train3p4r2.build made (class Swap, MODE FE3). Sets pool.duo = duo_dv(D). Returns an info dict."""
    X15.MODE == 'FE3' or (_ for _ in ()).throw(AssertionError('dv: the painter is not in MODE FE3'))
    s = pool; D = dict(OFF, **D); MIN = X15.L.MIN; n = px.TR; ids = ink.I[:, 2]; moved = X15._mv; un = lambda q, i: np.unpackbits(q[i]).reshape(160, 160).astype(bool)
    info = dict(dials=D, dials_md5=dials_md5(D), off=is_off(D), MIN=int(MIN)); cum = None
    (D['Hh'] == 0 or 0 <= D['Hr0'] < D['Hr1'] < X15.REACH_FE2) or (_ for _ in ()).throw(AssertionError('dv: halo ring must lie inside the 11 px reach'))
    for nm in ('SF', 'TX'):
        if D[nm] is not None: load_mod(nm, D[nm]); info[nm] = dict(path=D[nm]['path'], md5=D[nm]['md5'])
    RP = Donors(s, D['Rp'], MIN) if D['Rp'] is not None else None; DS = D if RP is None else dict(D, SS=0.0, SR=0.0, SW=0.0)          # round 4 Rp: a real letter keeps its outline
    if D['Ci'] is not None:
        paint_only(D, 'Ci') or (_ for _ in ()).throw(AssertionError('dv: Ci replaces every other ink dial')); load_mod('Ci', dict(D['Ci'], args={q: D['Ci'][q] for q in ('tab', 'tab_md5')})); MODS['Ci'].table(D['Ci']['tab'], D['Ci']['tab_md5'])
    if not hasattr(ink, 'by_all'): ink.by_all = list(ink.by)          # round 5 St: the stock's donors by window number
    STK = None if D['St'] is None else np.isin(np.asarray(ink.I)[:, 3], np.asarray(D['St'])); ink.by = list(ink.by_all) if STK is None else [b[STK[b]] for b in ink.by_all]; info['stock'] = [len(b) for b in ink.by]
    len(ink.by[0]) > 0 or (_ for _ in ()).throw(AssertionError('dv St: no faint donor left'))
    if D['Pg'] is not None:
        (D['P'] and D['Rp'] is None and D['Nd'] is None and X15.P_FE3 == 0) or (_ for _ in ()).throw(AssertionError('dv: Pg needs P, and neither Rp nor Nd')); load_mod('Pg', D['Pg'])
        P_ = {q for q, v in D['Pg'].items() if v}; no_ = lambda x: (_ for _ in ()).throw(AssertionError('dv Pg: ' + x)); bad_ = P_ - {'path', 'md5', 'pitch', 'size', 'min_px', 'key', 'pen', 'height', 'reuse', 'pieces', 'whole', 'cap', 'capb', 'bare2', 'b1', 'xb', 'bgn'}; not bad_ or no_(f'unknown dial {bad_}')          # round 6: no dial is ignored without a word
        ('whole' in P_ or not P_ & {'cap', 'capb', 'bare2', 'b1', 'xb'}) or no_('cap / capb / bare2 / b1 / xb need whole'); (not ('whole' in P_ and (P_ & {'reuse', 'pieces', 'bgn'} or D['Bg']))) or no_('whole goes with none of reuse, pieces, bgn, Bg'); ('bare2' in P_ or not P_ & {'b1', 'xb'}) or no_('b1 / xb need bare2'); (not {'bare2', 'capb'} <= P_) or no_('capb is not for bare2'); ('bgn' not in P_ or D['Bg']) or no_('bgn needs Bg')
    (not D['Bg'] or D['P']) or (_ for _ in ()).throw(AssertionError('dv: Bg needs P'))
    LAB = ink.lab          # the outlines the shape dials draw from; the drawn item's own strength still comes from ink.use, unchanged
    if D['Nb'] or D['Ct']:          # v5 Nb: the donor alone, without neighbouring ink. v5 Ct: donors cut off by their window / tile edge are not used
        D['SP'] or (_ for _ in ()).throw(AssertionError('dv: Nb / Ct need SP')); L1, CUT, info['donor'] = donor_only(ink.lab, ink.I[:, 9]); LAB = L1 if D['Nb'] else LAB; D['Nb'] in (0, 1, 2) or (_ for _ in ()).throw(AssertionError('dv: Nb is 0, 1 or 2'))
    ids_ = ids; lab_ = ink.lab; Mx = None
    if D['Nd'] is not None:          # v7 Nd: more donor letters (outlines only: their item numbers follow the stock's; strength, halo depth law and host rules still come from ink.use's own item)
        D['Ct'] and D['Nb'] == 2 or (_ for _ in ()).throw(AssertionError('dv: Nd needs Ct 1 and Nb 2')); zn = pinned(D['Nd']); ln = zn['lab'].astype(np.uint8); mn = zn['meta']; L2, C2, info['donor_new'] = donor_only(ln, mn[:, 4]); lab_ = np.concatenate([(np.asarray(ink.lab) == 1).astype(np.uint8), ln])
        L1 = np.concatenate([L1, L2]); CUT = np.r_[CUT, C2 | mn[:, 5].astype(bool)]; LAB = L1; ids_ = np.r_[ids, NEWID + np.arange(len(ln))]; Mx = zn['M']
    n0 = len(ink.lab)
    SH, OWN = (lab_, L1) if D['Nb'] == 2 else (LAB, None)          # v6 Nb 2: pool and size classes by the donor alone; its outline is drawn WITH its neighbours, kept apart (draw_shape's min px and box limits see donor + neighbours)
    if RP is not None:
        (D['SP'] and D['P'] and D['Ap'] is None and not D['Wa'] and not D['Nb'] and not D['Ct'] and D['Nd'] is None and D['Wd'] is None and D['DT'] == 0 and X15.P_FE3 == 0) or (_ for _ in ()).throw(AssertionError('dv: Rp needs SP and P, and none of Ap / Wa / Nb / Ct / Nd / Wd / DT')); LAB = SH = RP.lab; OWN = None; ids_ = np.arange(len(LAB)); info['Rp'] = dict(RP.n, ink=RP.ink)
    if D['SP']:
        isinstance(D['SP'], dict) or (_ for _ in ()).throw(AssertionError('dv: SP must carry the training side area bins'))
        ok = usable(np.asarray(LAB), MIN) & (~CUT if D['Ct'] else True) & (True if STK is None or RP is not None else np.r_[STK, np.ones(len(LAB) - len(STK), bool)]); cum, pi = pool_weights(np.asarray(LAB), ok, D['SP']); info['pool'] = pi; BI, BS = bin_items(np.asarray(LAB), ok, D['SP'], ids_)
        (D['DT'] and (D['Nd'] is not None or D['Wd'] is not None)) and (_ for _ in ()).throw(AssertionError('dv: DT is not built for Nd / Wd'))
        if D['Wd'] is not None: D['Ct'] and D['Nb'] == 2 or (_ for _ in ()).throw(AssertionError('dv: Wd needs Ct 1 and Nb 2')); BI, BS = weigh(BI, BS, ids_, D['Wd']); info['class_shares'] = [round(float(v), 4) for v in BS]
        if D['DT']:
            BI, info['DT'] = trim_typical(BI, np.asarray(LAB), ids, float(D['DT']), sc=np.asarray(ink.sc)); info['DT_kept_md5'] = hashlib.md5(np.sort(np.concatenate([np.concatenate(g) for g in BI if len(g)])).astype(np.int64).tobytes()).hexdigest()
            info['DT_sign_ok'] = all(x['sign_ok'] is not False for x in info['DT']); info['DT_kept_dropped'] = [(x['kept'], x['dropped']) for x in info['DT']]
        info['class_components'] = [len(x) for x in BI]
    spots = Spots(s, ink) if D['P'] else None
    if spots: info['spot_windows'] = len(spots.ws)
    Mun = (lambda it: un(ink.M, it) if it < n0 else un(Mx, it - n0)) if RP is None else (lambda it: X15.supp(RP.lab[it] == 1))
    def letter(rd, it0, w0, ty0, tx0, blank0, use_spot, items=None):
        """one letter's geometry: -> (item of the outline, K on the tile, halo m on the tile, w, ty, tx, transform) or None"""
        g = draw_shape(rd, DS, SH, Mun, cum, it0, MIN, items, OWN) if shape_on(D) else None
        if shape_on(D) and g is None: return None
        if g is None:          # shapes off: the item's own outline at its own place (spot dial moves it)
            Kt = np.asarray(ink.lab[it0] == 1); ys, xs = np.nonzero(Kt); Kc = Kt[ys.min():ys.max() + 1, xs.min():xs.max() + 1]; Mt = Mun(it0)
            M3 = np.zeros((480, 480), bool); M3[160:320, 160:320] = Mt | Kt; g = (it0, Kc, M3, (160 + int(ys.min()), 160 + int(xs.min())), (1.0, 0.0, 0.0))
            if not use_spot: return it0, Kt, Mt, w0, ty0, tx0, g[4]
        it, Kc, M3, off, tr = g
        if use_spot:
            sp = spots.draw(rd, s, Kc)
            if sp is None: return None
            w, ty, tx, dy, dx = sp
        else:
            w, ty, tx = w0, ty0, tx0; hy, hx = Kc.shape
            for _ in range(60):
                dy, dx = int(rd.integers(MARGIN, 160 - MARGIN - hy + 1)), int(rd.integers(MARGIN, 160 - MARGIN - hx + 1))
                if blank0[dy:dy + hy, dx:dx + hx][Kc].all(): break
            else: return None
        K, M = place(Kc, M3, off, dy, dx); return it, K, M, w, ty, tx, tr
    def e4_of(w, ty, tx, K):
        V = s.v[w]; ok = np.asarray(s.lab[w]) == 0; p, k = X15.pk_of(K, ty, tx); e = X15.e4(V, ok, p, k) if p is not None else None; return int(np.rint(e)) if e is not None else -1
    def duo_page(r):
        """round 5 Pg: one pair from a fresh page. Every draw but the strengths' comes from the side stream; the strengths come from the pair's own stream through ink.use, as the parent's do"""
        rd = np.random.default_rng([DSEED, 6, int(D['Pg']['key']), *(int(v) for v in side_rng(r).integers(2 ** 62, size=2))]); gen = MODS['Pg']; R_ = X15.REACH_FE2; ntry = 0
        for _ in range(60):
            ID0 = page_tile(rd if not D['Pg'].get('reuse') else np.random.default_rng([DSEED, 5, batch_seed(r), int(rd.integers(D['Pg']['reuse']))]), gen, D['Pg'])
            if D['Pg'].get('pieces'):
                def one_piece():
                    while True:
                        o = draw_shape(rd, DS, SH, Mun, cum, 0, MIN, BI[int(rd.choice(len(BS), p=BS))], OWN)
                        if o is not None: return o[1]
                ID0 = page_pieces(rd, ID0, one_piece)
                if ID0 is None: continue
            for _ in range(60):
                ntry += 1; w = spots.ws[int(rd.integers(len(spots.ws)))]; H, W = s.lab[w].shape[-2:]; ty, tx = int(rd.integers(0, H - 160 + 1)), int(rd.integers(0, W - 160 + 1)); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160])
                ID, lost = page_fit(ID0, box); G = [(ID > 0) & (ID % 2 == q) for q in (1, 0)]; c = (slice(16, 144),) * 2
                if min(int(g[c].sum()) for g in G) < 2 * MIN or lost[c].sum() > .5 * (ID0[c] > 0).sum(): continue
                nl = cv2.dilate(lost.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_ + 1,) * 2)).astype(bool) if lost.any() else lost; Ka, Kb = G; Sa, Sb = X15.supp(Ka), X15.supp(Kb); ea, eb = Ka & ~Sb & ~nl, Kb & ~Sa & ~nl
                if min(int(ea[c].sum()), int(eb[c].sum())) < 2 * MIN: continue
                B = np.asarray(s.v[w][:, ty:ty + 160, tx:tx + 160]); D2 = [np.zeros(B.shape, np.float64), np.zeros(B.shape, np.float64)]; LT = []; ok_ = True
                for g in (int(v) for v in np.unique(ID[ID > 0])):
                    K = ID == g; q, f, _, _ = ink.use(r, False, X15.CM_FE2); mq = un(ink.M, q); k = k_of(_E_of(f, mq), mq, X15) * (ink.iqr[s.w[w]] / ink.iqr[ink.w[q]]); sg = e4_of(w, ty, tx, K)
                    if sg < 0: ok_ = False; break
                    p = draw_paint(rd, D, X15); m = X15.supp(K); p.update(ci=p['ci'] + g, crop=p['ci']) if 'ci' in p else None; O = fe3_dv(B, k, m, sg, K, p, X15); v = 0 if g % 2 else 1; D2[v] += O; T_ = bare_dv(B, k, sg, K, p, X15); T_ is None or np.add(D2[1 - v], T_, out=D2[1 - v]); LT.append((g, int(K.sum()), int(q), float(k), sg, p))
                if not ok_: continue
                Da, Db = D2; qq = lambda D_: np.clip(np.rint(B.astype(np.float64) + D_), 0, 255).astype(np.uint8); ua, ub = qq(Da), qq(Db); y, x, n_ = ty + 16, tx + 16, n
                l = np.full((160, 160), 255, np.uint8); l[ea] = 1; l[eb] = 0; l = l[16:16 + n_, 16:16 + n_]; V = np.array(s.v[w][:, y:y + n_, x:x + n_]); big = [max((t for t in LT if t[0] % 2 == q), key=lambda t: t[1]) for q in (1, 0)]
                if X15.LOG is not None:
                    X15.LOG.append(dict(B=B, Ea=Da, Eb=Db, En=np.zeros(B.shape), ma=Sa, mb=Sb, Ka=Ka, Kb=Kb, Sa=Sa, Sb=Sb, ea=ea, eb=eb, box=box, s=big[0][4], sb=big[1][4], NB=[], ua=ua, ub=ub, w=s.w[w], i=big[0][2], key=(big[1][2], 0, 0), tyx=(ty, tx), ID=ID, ID0=ID0, lost=lost, letters=LT, tries=ntry,
                                       dv=dict(ia=big[0][2], jb=big[1][2], tra=(1., 0., 0.), trb=(1., 0., 0.), pa=big[0][5], pb=big[1][5], ka=big[0][3], kb=big[1][3], host_moved=True, kpos=None, cls=None)))
                g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                def put(u): v = V.copy(); v[:] = u[:, 16:16 + n_, 16:16 + n_]; return g(v)
                l1, l2 = l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8)
                if D['Bg']: bg = (bare_far(s.lab[w], ty, tx) & ~Sa & ~Sb)[16:16 + n_, 16:16 + n_] & (l == 255); nb_ = int(D['Pg'].get('bgn', 0)); [l_.__setitem__(np.unravel_index((lambda q: q[rd.permutation(len(q))[:nb_]] if nb_ else q)(np.flatnonzero(bg)), l_.shape), 0) for l_ in (l1, l2)]          # round 6 bgn: at most so many of these extra blank px a crop
                return put(ua), put(ub), l1, l2, g(V), (s.w[w], int(ink.I[big[0][2]][0]))
        raise AssertionError('no page pair found')
    def duo_whole(r):
        """round 6: one pair laid out like two real crops. Two tiles of one page on the SAME papyrus: view 1 holds all letters of tile 1, view 2 all of tile 2. In each view its own strokes are ink and papyrus known to be bare
        (bare_far: the teacher's map says bare, 24 px or more from any marked ink, as far as paint stays) outside its own paint's reach is blank. Strengths come from the pair's own stream, all else from a side stream.
        cap / capb: at most so many labelled ink / blank px a crop, drawn at random, the rest ignored; mkver6.py sets them so that the MEANS equal the parent's. Up to half of capb are bare twins of ink px labelled in the other view.
        bare2: view 2 is the same papyrus with nothing painted. At most cap ink px are labelled in view 1. As many blank px are labelled: a share b1 on plain papyrus in view 1 itself (so that crop holds both kinds), the rest in view 2, exactly at ink px of view 1. xb more blank px a view, if any, lie on plain papyrus."""
        # empty scan (a px that is 0 in half the layers or more) is never labelled, neither ink nor blank
        one = bool(D['Pg'].get('bare2')); rd = np.random.default_rng([DSEED, 7, int(D['Pg']['key']), *(int(v) for v in side_rng(r).integers(2 ** 62, size=2))]); gen = MODS['Pg']; R_ = X15.REACH_FE2; c = (slice(16, 144),) * 2; ntry = 0; el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_ + 1,) * 2)
        for _ in range(60):
            I0 = whole_tiles(rd, gen, D['Pg']); I0 = [I0[0], np.zeros_like(I0[1])] if one else I0
            for _ in range(60):
                ntry += 1; w = spots.ws[int(rd.integers(len(spots.ws)))]; H, W = s.lab[w].shape[-2:]; ty, tx = int(rd.integers(0, H - 160 + 1)), int(rd.integers(0, W - 160 + 1)); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); F = [page_fit(q, box) for q in I0]
                if any(l_[c].sum() > .5 * (q[c] > 0).sum() for q, (_, l_) in zip(I0, F)): continue
                K2 = [i_ > 0 for i_, _ in F]
                if min(int(k_[c].sum()) for k_ in K2[:1 if one else 2]) < 2 * MIN: continue
                B = np.asarray(s.v[w][:, ty:ty + 160, tx:tx + 160]); full = (B == 0).mean(0) < .5; S2 = [X15.supp(k_) if k_.any() else np.zeros_like(k_) for k_ in K2]; bf = bare_far(s.lab[w], ty, tx, 24) & full; E2 = [k_ & ~cv2.dilate(l_.astype(np.uint8), el).astype(bool) if l_.any() else k_ for k_, (_, l_) in zip(K2, F)]; E2 = [q & full for q in E2]; Z2 = [bf & ~S_ for S_ in S2]; T2 = [Z2[1 - v] & E2[v] for v in (0, 1)]          # T2: this view's ink px that are blank in the other
                if min(int(q[c].sum()) for q in ([E2[0], Z2[0], Z2[1], T2[0]] if one else E2 + Z2 + T2)) < 2 * MIN: continue
                D2 = [np.zeros(B.shape, np.float64), np.zeros(B.shape, np.float64)]; LT = []; ok_ = True
                for v in (0, 1):
                    for g in (int(a) for a in np.unique(F[v][0][K2[v]])):
                        K = F[v][0] == g; q, f, _, _ = ink.use(r, False, X15.CM_FE2); mq = un(ink.M, q); k = k_of(_E_of(f, mq), mq, X15) * (ink.iqr[s.w[w]] / ink.iqr[ink.w[q]]); sg = e4_of(w, ty, tx, K)
                        if sg < 0: ok_ = False; break
                        p = draw_paint(rd, D, X15); p.update(ci=p['ci'] + g + 100000 * v, crop=p['ci']) if 'ci' in p else None; D2[v] += fe3_dv(B, k, X15.supp(K), sg, K, p, X15); T_ = bare_dv(B, k, sg, K, p, X15); T_ is None or np.add(D2[1 - v], T_, out=D2[1 - v]); LT.append((2 * g + v, int(K.sum()), int(q), float(k), sg, p))
                    if not ok_: break
                if not ok_: continue
                qq = lambda D_: np.clip(np.rint(B.astype(np.float64) + D_), 0, 255).astype(np.uint8); U2 = [qq(d) for d in D2]; cap, capb, xb = (int(D['Pg'].get(q, 0)) for q in ('cap', 'capb', 'xb')); L2 = [np.full(128 * 128, 255, np.uint8), np.full(128 * 128, 255, np.uint8)]; fl = lambda m: m[c].ravel()
                take = lambda m, k_: (lambda q: q[rd.permutation(len(q))[:k_]] if len(q) > k_ else q)(np.flatnonzero(m)); some = lambda m, k_: take(m, k_ or 1 << 30)          # k_ px of m at random, or all of them; some: 0 = no cap
                if one:
                    q = some(fl(T2[0]), cap); L2[0][q] = 1; a = take(fl(Z2[0]), int(float(D['Pg'].get('b1', 0)) * len(q))); L2[0][a] = 0; L2[1][q[rd.permutation(len(q))[len(a):]]] = 0
                    for v in (0, 1): L2[v][take(fl(Z2[v]) & (L2[v] == 255), xb)] = 0
                else:
                    for v in (0, 1): L2[v][some(fl(E2[v]), cap)] = 1
                    for v in (0, 1):
                        free = fl(Z2[v]) & (L2[v] == 255)
                        if capb: a = take(free & (L2[1 - v] == 1), capb // 2); q = np.r_[a, take(free & (L2[1 - v] != 1), max(capb - len(a), 1))]
                        else: q = np.flatnonzero(free)
                        L2[v][q] = 0
                L2 = [q.reshape(128, 128) for q in L2]
                big = [max((t for t in LT if t[0] % 2 == v), key=lambda t: t[1]) for v in ((0,) if one else (0, 1))]; big = big if len(big) == 2 else [big[0], big[0][:4] + (-1,) + big[0][5:]]          # bare2: view 2 has no letter, its sign is -1, so the painter lab's crops_loop.py leaves it out
                if X15.LOG is not None:
                    X15.LOG.append(dict(B=B, Ea=D2[0], Eb=D2[1], En=np.zeros(B.shape), ma=S2[0], mb=S2[1], Ka=K2[0], Kb=K2[1], Sa=S2[0], Sb=S2[1], ea=T2[0], eb=T2[1], box=box, s=big[0][4], sb=big[1][4], NB=[], ua=U2[0], ub=U2[1], w=s.w[w], i=big[0][2], key=(big[1][2], 0, 0), tyx=(ty, tx), ID=F[0][0], ID0=I0[0], ID1=F[1][0], lost=F[0][1], letters=LT, tries=ntry,
                                       dv=dict(ia=big[0][2], jb=big[1][2], tra=(1., 0., 0.), trb=(1., 0., 0.), pa=big[0][5], pb=big[1][5], ka=big[0][3], kb=big[1][3], host_moved=True, kpos=None, cls=None)))
                g = lambda v: (np.asarray(v)[(slice(None),) + c].astype(np.float32) - s.st[w][0]) / s.st[w][1]
                return g(U2[0]), g(U2[1]), L2[0], L2[1], g(B), (s.w[w], int(ink.I[big[0][2]][0]))
        raise AssertionError('no whole pair found')
    def duo_dv(r):
        """duo_fe2's lines (train3arms15 ebc6a6be L282-327) with the dial hooks; dials off = duo_fe2 exactly"""
        on = not info['off']; rd = side_rng(r) if on else None; PB = on and shape_on(D) and bool(D['SP']); ca = cb = None
        for it_ in range(400):
            if PB and it_ % 20 == 0: ca, cb = (int(c) for c in rd.choice(len(BS), 2, p=BS))      # A2: BOTH letters' area classes drawn from the training side's real shares; retries stay in class (redrawn every 20 failed tries)
            i, e, _, _ = ink.use(r, False, X15.CM_FE2); h = ink.I[i]; w = s.ix[ink.w[i]]; ty, tx = int(h[7]), int(h[8]); t = ink.lab[i]; ma = un(ink.M, i); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); blank = np.where(t == 255, box == 0, t == 0) | (t == 1)
            Ka = np.asarray(t == 1)
            if Ka.sum() < 2 * MIN: continue
            ka = None; pa = pb = None; ia = i; tra = None
            if on:
                ka = k_of(_E_of(e, ma), ma, X15); w_i = w
                if shape_on(D) or D['P']:
                    g = letter(rd, i, w, ty, tx, (box == 0) if shape_on(D) else blank, bool(D['P']), BI[ca] if PB else None)
                    if g is None: continue
                    ia, Ka, ma, w, ty, tx, tra = g; box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); blank = (box == 0) | Ka
                    if w != w_i: ka = ka * (ink.iqr[s.w[w]] / ink.iqr[s.w[w_i]])
                pa = draw_paint(rd, D, X15)
            Sa = X15.supp(Ka) if not on or pa['g'] == 1.0 else (w_dv(Ka, pa['g'], X15) > 0); HI = hostink(box) if (on and D['P']) else None
            for _ in range(40):
                j, f, _, _ = ink.use(r, False, X15.CM_FE2)
                if ids[j] == ids[i] or ink.sc[j] != ink.sc[i]: continue
                if on and shape_on(D):
                    gb = draw_shape(rd, DS, SH, Mun, cum, j, MIN, BI[cb] if PB else None, OWN)
                    if gb is None: continue
                    jb, Kc, M3, offb, trb = gb; Kb0 = np.zeros((160, 160), bool); Kb0[MARGIN:MARGIN + Kc.shape[0], MARGIN:MARGIN + Kc.shape[1]] = Kc; _, mb0 = place(Kc, M3, offb, MARGIN, MARGIN)
                else: jb, trb = j, None; Kb0 = np.asarray(ink.lab[j] == 1); mb0 = None
                nb0 = int(Kb0.sum())
                if nb0 < 2 * MIN: continue
                if not (on and shape_on(D)) and X15.FIT is None and r.random() >= X15.FIT_W[int(np.searchsorted(X15.FIT_E, nb0, 'right'))]: continue
                ys_, xs_ = np.nonzero(Kb0); hy, hx = int(ys_.max() - ys_.min()), int(xs_.max() - xs_.min())
                if hy + 1 > 160 - 2 * X15.REACH_FE2 or hx + 1 > 160 - 2 * X15.REACH_FE2: continue
                pb = draw_paint(rd, D, X15) if on else None
                ok_ = False
                if on and shape_on(D) and pa['g'] == 1.0 and pb['g'] == 1.0:
                    # FAST (no output change): every reject below is a bare 'continue' that draws nothing, so the accept decision may be taken in any order. T[Y, X] = |Kb ∩ ~blank| + |Kb ∩ Sa| for Kb's box at
                    # (Y, X), from one cv2.matchTemplate per partner shape; (Sb & Ka).any() == (Kb & Sa).any() for g = 1 (both mean: some Ka-Kb pixel pair closer than 11 px, exact L2). An accepted position
                    # is re-checked with the original tests, so T can only skip positions the original rejects.
                    y0_, x0_ = int(ys_.min()), int(xs_.min()); Kc0 = Kb0[y0_:y0_ + hy + 1, x0_:x0_ + hx + 1].astype(np.float32)
                    T = cv2.matchTemplate((~blank).astype(np.float32), Kc0, cv2.TM_CCORR) + cv2.matchTemplate(Sa.astype(np.float32), Kc0, cv2.TM_CCORR)
                    for t_ in range(300):
                        Y, X = int(r.integers(X15.REACH_FE2, 160 - X15.REACH_FE2 - hy)), int(r.integers(X15.REACH_FE2, 160 - X15.REACH_FE2 - hx)); dy, dx = Y - y0_, X - x0_
                        if T[Y, X] > .5: continue
                        if D['P'] and not clear_box(HI, Y, Y + hy + 1, X, X + hx + 1): continue
                        Kb = moved(Kb0, dy, dx, False)
                        if Kb.sum() != nb0 or (Kb & ~blank).any(): continue
                        Sb = X15.supp(Kb)
                        if not (Sa & Kb).any() and not (Sb & Ka).any(): ok_ = True; break
                else:
                  for t_ in range(300):
                    dy, dx = int(r.integers(X15.REACH_FE2, 160 - X15.REACH_FE2 - hy)) - int(ys_.min()), int(r.integers(X15.REACH_FE2, 160 - X15.REACH_FE2 - hx)) - int(xs_.min()); Kb = moved(Kb0, dy, dx, False)
                    if Kb.sum() != nb0 or (Kb & ~blank).any(): continue
                    if on and D['P'] and not clear_box(HI, int(ys_.min()) + dy, int(ys_.max()) + dy + 1, int(xs_.min()) + dx, int(xs_.max()) + dx + 1): continue
                    Sb = X15.supp(Kb) if not on or pb['g'] == 1.0 else (w_dv(Kb, pb['g'], X15) > 0)
                    if not (Sa & Kb).any() and not (Sb & Ka).any(): ok_ = True; break
                if not ok_: continue
                mj = un(ink.M, j); mb0 = mj if mb0 is None else mb0; mb = place(Kc, M3, offb, MARGIN + dy, MARGIN + dx)[1] if (on and shape_on(D)) else moved(mb0, dy, dx, False); ea, eb = Ka & ~Sb, Kb & ~Sa & blank
                lab = np.full(s.lab[w].shape, 255, np.uint8); q = lab[ty:ty + 160, tx:tx + 160]; q[ea] = 1; q[eb] = 0; pick = np.flatnonzero(ea if r.random() < .5 else eb); a = np.array(divmod(int(pick[r.integers(len(pick))]), 160)) + (ty, tx)
                for _ in range(30):
                    c = a - r.integers(-s.reach, n + s.reach, 2)
                    if (c < 0).any() or (c > px.HW - n).any(): continue
                    l = lab[c[0]:c[0] + n, c[1]:c[1] + n]
                    if (l == 1).sum() >= MIN and (l == 0).sum() >= MIN: break
                else: continue
                y, x = int(c[0]), int(c[1]); V = np.array(s.v[w][:, y:y + n, x:x + n]); B = np.asarray(s.v[w][:, ty:ty + 160, tx:tx + 160]); kpos = None
                if not on:
                    E = np.zeros((px.NL, 160, 160), np.float32); E[:, mb0] = np.asarray(f) * (ink.iqr[ink.w[i]] / ink.iqr[ink.w[j]])
                    (sa_, _), (sb_, _) = X15.s4_of(s, w, ty, tx, i, (j, dy, dx)); Ea = np.zeros(B.shape, np.float64); Ea[:, ma] = e
                    Da, Db = X15.fe2x(B, Ea, ma, sa_, Ka), X15.fe2x(B, moved(E, dy, dx, 0), mb, sb_, Kb)
                else:
                    if shape_on(D):          # partner, shapes on ((281f) 3 (2)): Round 2's k line over item j's own halo moved to a Round-2-style partner position, drawn from the pair's OWN generator (geometry draws untouched)
                        Kj = np.asarray(ink.lab[j] == 1); yj, xj = np.nonzero(Kj); R_ = X15.REACH_FE2; hyj, hxj = int(yj.max() - yj.min()), int(xj.max() - xj.min()); rk = side_rng(rd)
                        kpos = (int(rk.integers(R_, 160 - R_ - hyj)) - int(yj.min()), int(rk.integers(R_, 160 - R_ - hxj)) - int(xj.min())) if (160 - R_ - hyj > R_ and 160 - R_ - hxj > R_) else (0, 0)
                        E32 = np.zeros((px.NL, 160, 160), np.float32); E32[:, mj] = np.asarray(f) * (ink.iqr[s.w[w]] / ink.iqr[ink.w[j]]); kb = k_of(moved(E32, kpos[0], kpos[1], 0), moved(mj, kpos[0], kpos[1], False), X15)
                    else:          # partner, shapes off: Round 2's line exactly ((a') 14:4x): float32 E x iqr ratio, moved by (dy, dx), k over the MOVED halo (cropped at the tile edge as Round 2's is)
                        E32 = np.zeros((px.NL, 160, 160), np.float32); E32[:, mb0] = np.asarray(f) * (ink.iqr[s.w[w]] / ink.iqr[ink.w[j]]); kb = k_of(moved(E32, dy, dx, 0), mb, X15)
                    sa_, sb_ = e4_of(w, ty, tx, Ka), e4_of(w, ty, tx, Kb)
                    if RP is None: Da, Db = fe3_dv(B, ka, ma, sa_, Ka, pa, X15), fe3_dv(B, kb, mb, sb_, Kb, pb, X15)
                    if RP is not None:          # round 4, the ladder; Da / Db stay the change against the true host tile B
                        g_ = RP.pair(B, box, w, (ia, jb), (Ka, Kb), s.st)
                        if g_ is None or sa_ < 0 or sb_ < 0: continue
                        (A1, A0, wa), (B1, B0, wb) = g_; Bf = B.astype(np.float64); B2 = paste(B, A0, B0, wa, wb)
                        if RP.ink == 'real': Da, Db = paste(B, A1, B0, wa, wb) - Bf, paste(B, A0, B1, wa, wb) - Bf
                        elif RP.ink == 'prof': Da, Db = (B2 - Bf + prof_paint(B2, R, K_, X15) for R, K_ in ((paste(B, A1, B0, wa, wb), Ka), (paste(B, A0, B1, wa, wb), Kb)))
                        else: Da, Db = B2 - Bf + fe3_dv(B2, ka, ma, sa_, Ka, pa, X15), B2 - Bf + fe3_dv(B2, kb, mb, sb_, Kb, pb, X15)
                Dn = np.zeros(B.shape, np.float64); NB = []
                for KX, KY, sX in ((Ka, Kb, sa_), (Kb, Ka, sb_)):
                    g_ = s.neigh(r, KX, KY, box, B, sX, i, j) if sX >= 0 else None
                    if g_ is not None: Dn += g_[1]; NB.append((g_[0], g_[2]))
                Dn[:, Ka | Kb] = 0          # (P_FE3 = 0: no neighbours)
                qq = lambda D_: np.clip(np.rint(B.astype(np.float64) + D_), 0, 255).astype(np.uint8); ua, ub = qq(Da + Dn), qq(Db + Dn)
                if X15.LOG is not None:
                    X15.LOG.append(dict(B=B, Ea=Da, Eb=Db, En=Dn, ma=ma, mb=mb, Ka=Ka, Kb=Kb, Sa=Sa, Sb=Sb, ea=ea, eb=eb, box=box, s=sa_, sb=sb_, NB=NB, ua=ua, ub=ub, w=s.w[w], i=i, key=(j, dy, dx), tyx=(ty, tx),
                                       dv=dict(ia=int(ia), jb=int(jb), tra=tra, trb=trb, pa=pa, pb=pb, ka=ka, kb=(kb if on else None), host_moved=bool(on and D['P']), kpos=kpos, **({} if RP is None else dict(donor=(RP.L[ia], RP.L[jb]))), cls=((ca, cb) if PB else None))))
                if log is not None: log.append(dict(i=int(i), j=int(j), ia=int(ia), jb=int(jb), w=s.w[w], ty=ty, tx=tx, tra=tra, trb=trb))
                y0, x0, y1, x1 = max(y, ty), max(x, tx), min(y + n, ty + 160), min(x + n, tx + 160); g = lambda v: (v.astype(np.float32) - s.st[w][0]) / s.st[w][1]
                def put(u): v = V.copy(); v[:, y0 - y:y1 - y, x0 - x:x1 - x] = u[:, y0 - ty:y1 - ty, x0 - tx:x1 - tx]; return g(v)
                l1, l2 = l.copy(), np.where(l == 255, 255, 1 - np.minimum(l, 1)).astype(np.uint8)
                if D['Bg']: bg = np.zeros(s.lab[w].shape, bool); bg[ty:ty + 160, tx:tx + 160] = bare_far(s.lab[w], ty, tx) & ~Sa & ~Sb; bg = bg[y:y + n, x:x + n] & (l == 255); l1[bg] = 0; l2[bg] = 0
                return put(ua), put(ub), l1, l2, g(V), (s.w[w], int(h[0]))
        raise AssertionError('no DV pair found')
    pool.duo = duo_dv if D['Pg'] is None else duo_whole if D['Pg'].get('whole') else duo_page; pool.dv_info = info; return info
def _E_of(e, m):
    """the item's change on the 160 tile's halo, as duo_fe2 builds Ea (Ea[:, ma] = e) -> a (17, 160, 160) array"""
    E = np.zeros((e.shape[0], 160, 160), np.float64); E[:, m] = e; return E
