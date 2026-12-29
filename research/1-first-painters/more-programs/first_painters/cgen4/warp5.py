"""cgen v5-warp: varied letter shapes for planting (DESIGN_V5.md 'Planting bank', the judge the test rulesd). Masks and teacher fields only: no CT voxel, no ink reader, no font. Filed before the gate (gate_warp5.py) runs; the bank must use this file unchanged.
Source letters: the TRAINING windows of both v5 folds (MANIFEST_V5.json, part 'train'; inner windows, DEV, TEST and reserve segments are not in it, the last is asserted here again). One letter = one ink component (cg5's rule: t >= 128, closing 3)
  of >= 400 px, not cut by the window edge, not touching a masked 128-px strip, longest side <= 320 px. Bin = cg5.strat(median t over its ink).
One warp = at most one join, then one geometric warp, stroke width and T along the stroke, all in ONE cubic resampling of the teacher field (so nothing is blurred twice):
  rotation +-4 deg, shear +-6 deg, size x .88-1.20 (uniform in the log), elastic 2 px sd at sigma 24; stroke width x .85-1.15 per letter and x .90-1.10 along the stroke; T -15 to +5 grey along the stroke. 'Along the stroke' = a smooth random field
  (Gaussian, full width at half height 60 px) read at the nearest point of the stroke's centre line and spread evenly over its range.
  Edge slope is kept: near the edge the old profile is read at the new letter's own depth in px, so a bigger or wider letter has the same soft edge; the T offset starts only above 160 and is full from 210.
Join: with probability .25 one end of the letter is replaced by an end of ANOTHER real letter of the same bin, scroll and surface component (so that a letter and its donor can never be on two sides of a fold). Both are cut where the stroke is locally narrowest
  (and not wider than the letter's median), each part has >= 25 % of its letter; widths at the cut differ by <= 10 %, directions by <= 15 deg; T is blended over 12 px. No fitting cut, or an overlap of the two parts: no join.
Strength bin, mechanical: T along the stroke = for each point of the centre line the median T of the ink px nearest to it. The bin of the median of these values must be the same before and after, and so must cg5's own bin (median T over all ink px).
Whole letter: still one component that holds >= 98 % of the ink, the same number of holes (>= 10 px), >= 400 px.
Redraws: shape up to 10 times if the letter breaks; T offset up to 20 times per shape if the bin changes. After that the letter is given up (None), never planted and never counted.
k = 3 (positive control of the gate): every range above x 3 (in the log for factors), join tolerances x 3, the SAME random numbers, the SAME rules for bin, breakage and redraws. So the control can be found only by its shape, never because letters are broken or changed strength."""
import json, os, sys, zlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2; from scipy import ndimage as ndi; from scipy.special import ndtr; import cg5
S = os.path.dirname(os.path.dirname(H)); PACK = f'{S}/data/cgen5/pack'; MAN = 'd5f670278f7ac87e060b37027d1c19a0'; LIST_070 = 'LABS/READERWORK/ds/LIST_b0c.json'
SEED = 20261215; R = dict(rot=4., shear=6., scale=(.88, 1.20), el_sd=2., el_sigma=24., width=(.85, 1.15), along=(.90, 1.10), along_fwhm=60., T=(-15., 5.)); P_JOIN = .25; J_WIDTH, J_DIR, J_BLEND = .10, 15., 12.; MIN_PX, MAX_SIDE, PAD = 400, 320, 24; SHAPES, TDRAWS = 10, 20
assert (R['rot'], R['shear'], list(R['scale']), R['el_sd'], R['el_sigma']) == tuple(cg5.WARP[q] for q in ('rot', 'shear', 'scale', 'el_sd', 'el_sigma')), 'ranges differ from the ones v5 was trained with'
# ---------------------------------------------------------------- shape tools
def thin(m):
    """Zhang-Suen centre line, one px wide"""
    I = np.pad(m, 1).astype(np.uint8)
    while True:
        n0 = I.sum()
        for s in (0, 1):
            p = [np.roll(I, d, (0, 1)) for d in ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]; B = sum(q.astype(int) for q in p); A = sum(((p[i] == 0) & (p[(i + 1) % 8] == 1)).astype(int) for i in range(8)); a, b, c, d = p[0], p[2], p[4], p[6]
            I[(I == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((a * b * c == 0) & (b * c * d == 0) if s == 0 else (a * b * d == 0) & (a * c * d == 0))] = 0
        if I.sum() == n0: return I[1:-1, 1:-1].astype(bool)
def comps(T): ink = T >= 128; return ndi.label(ndi.binary_closing(np.pad(ink, 4), iterations=3)[4:-4, 4:-4] & ink)
def holes(m): l, n = ndi.label(~np.pad(m, 1)); return int((np.bincount(l.ravel())[1:] >= 10).sum()) - 1
def stroke_T(T, K, sk=None):
    """T along the stroke: per centre-line point, the median T of the ink px nearest to it"""
    sk = thin(K) if sk is None else sk; iy, ix = ndi.distance_transform_edt(~sk, return_distances=False, return_indices=True); id_ = np.full(K.shape, -1); id_[sk] = np.arange(sk.sum()); g = id_[iy, ix][K]; return ndi.median(T[K].astype(float), g, np.unique(g))
def bins(T, K, sk=None): return cg5.strat(float(np.median(stroke_T(T, K, sk)))), cg5.strat(float(np.median(T[K])))
def bad_shape(T, nh):
    l, n = comps(T)
    if n == 0: return 'empty', None
    c = np.bincount(l.ravel())[1:]; K = l == 1 + int(c.argmax())
    if c.max() < .98 * (T >= 128).sum(): return 'broken', K
    if K.sum() < MIN_PX: return 'small', K
    return ('holes' if holes(K) != nh else None), K
# ---------------------------------------------------------------- source letters
def letters(pack=PACK, fold=None):
    """-> list of dict(name, win, unit, scroll, st, T, K): T = teacher field of this letter alone, padded by PAD"""
    assert cg5.md5f(f'{pack}/MANIFEST_V5.json') == MAN and cg5.md5f(LIST_070) == '1da6cdbcf57055debbbb2dcf4c488542'; res = {s for v in json.load(open(LIST_070))['reserved'].values() for s in v}; J = json.load(open(f'{pack}/MANIFEST_V5.json')); inner = {w for q in J['inner'].values() for w in q['windows']}; out = []
    for f in ((0, 1) if fold is None else (fold,)):
        P = cg5.Pack(pack, f, 'train'); assert not set(P.names) & inner and not set(P.segs) & res
        for i, w in enumerate(P.w):
            lab = P.lab[i]; near = None; t = P.t[i]
            for ci in np.flatnonzero(P.comps[:, 0] == i):
                _, c, ya, yb, xa, xb, n, med = P.comps[ci]; c, ya, yb, xa, xb = map(int, (c, ya, yb, xa, xb))
                if n < MIN_PX or min(ya, xa) <= 4 or max(yb, xb) >= P.H - 4 or max(yb - ya, xb - xa) > MAX_SIDE or P.strip[i][ya:yb, xa:xb].any(): continue
                if near is None: d, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True); near = np.where(d <= 16, lab[iy, ix], 0)
                a, b = max(0, ya - PAD), max(0, xa - PAD); sl = (slice(a, min(P.H, yb + PAD)), slice(b, min(P.H, xb + PAD))); K = lab[sl] == c
                if holes(K) < 0: continue
                out.append(dict(name=f"{w['win']}_c{c}", win=w['win'], fold=f, unit=w['comp'], scroll=w['sample'], src=w['src'], st=cg5.strat(med), T=np.where(near[sl] == c, t[sl], 0).astype(np.uint8), K=K))
    return out
# ---------------------------------------------------------------- joins
def cuts(L):
    """places where the stroke can be cut: centre-line points with two neighbours, >= 10 px from every end and crossing, locally narrowest, not wider than the median; the cut leaves exactly two parts of >= 25 %. -> [(y, x, width, (dy, dx), mask of the part on the + side)]"""
    K = L['K']; sk = thin(K); D = ndi.distance_transform_edt(K); nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1; nodes = sk & (nb != 2); ys, xs = np.nonzero(sk)
    if not len(ys): return []
    far = ndi.distance_transform_edt(~nodes) if nodes.any() else np.full(K.shape, 99.); w = np.where(sk, 2 * D, np.inf); low = sk & (w <= ndi.minimum_filter(w, 21) + .01) & (far >= 10) & (w <= np.median(2 * D[sk])); o = []
    for y, x in zip(*np.nonzero(low)):
        if any((y - q[0]) ** 2 + (x - q[1]) ** 2 < 400 for q in o): continue
        near = np.hypot(ys - y, xs - x) <= 10; c = np.cov(np.c_[ys[near], xs[near]].T); d = np.linalg.eigh(c)[1][:, 1]; gy, gx = np.mgrid[:K.shape[0], :K.shape[1]]; s, q = (gy - y) * d[0] + (gx - x) * d[1], (gx - x) * d[0] - (gy - y) * d[1]; W = w[y, x]
        rest = K & ~((np.abs(s) <= 1) & (np.abs(q) <= .5 * W + 4)); l, n = ndi.label(rest); cnt = np.bincount(l.ravel(), minlength=n + 1)[1:]
        if (cnt >= 30).sum() != 2 or np.sort(cnt)[-2] < .25 * K.sum(): continue
        a, b = np.argsort(cnt)[-2:] + 1; f = (np.abs(q) <= .5 * W) & K; sa = s[f & (l == a) & (np.abs(s) < 6)]
        if not len(sa): continue
        o.append((int(y), int(x), float(W), (float(d[0]), float(d[1])), l == (a if sa.mean() > 0 else b), l == (b if sa.mean() > 0 else a)))
    return o
def join(A, pool, rng, k=1):
    """-> T of the new letter, record; or None. A keeps the part on one side of one of its cuts, a donor of the same bin, scroll and component gives the other"""
    ca = A.get('cuts') or []
    if not ca: return None
    y, x, W, d, plus, minus = ca[rng.integers(len(ca))]; flip = rng.random() < .5; keep, lose, u = (plus, minus, (-d[0], -d[1])) if flip else (minus, plus, d); opt = []      # u points from the kept part to the removed one
    for j, B in enumerate(pool):
        if B['name'] == A['name'] or (B['unit'], B['scroll'], B['st']) != (A['unit'], A['scroll'], A['st']): continue
        for q in B.get('cuts') or []:
            for sg, use, drop in ((1, q[4], q[5]), (-1, q[5], q[4])):
                if abs(np.log(q[2] / W)) <= np.log(1 + J_WIDTH) * k and np.degrees(np.arccos(np.clip(sg * (q[3][0] * u[0] + q[3][1] * u[1]), -1, 1))) <= J_DIR * k: opt.append((j, q, use, drop))
    if not opt: return None
    j, q, use, drop = opt[rng.integers(len(opt))]; B = pool[j]; h, w = B['T'].shape; oy, ox = y - q[0], x - q[1]; a, b = min(0, oy), min(0, ox); F = (max(A['T'].shape[0], oy + h) - a, max(A['T'].shape[1], ox + w) - b); pa, pb = (-a, -b), (oy - a, ox - b)
    def put(z, p): o = np.zeros(F, z.dtype); o[p[0]:p[0] + z.shape[0], p[1]:p[1] + z.shape[1]] = z; return o
    far = lambda m: ndi.distance_transform_edt(~m); wa = np.clip(.5 + (far(put(lose, pa)) - far(put(keep, pa))) / J_BLEND, 0, 1); wb = np.clip(.5 + (far(put(drop, pb)) - far(put(use, pb))) / J_BLEND, 0, 1); TA, TB = put(A['T'], pa).astype(float), put(B['T'], pb).astype(float); gy, gx = np.mgrid[:F[0], :F[1]]; away = np.hypot(gy - y + a, gx - x + b) > max(W, J_BLEND) + 4
    if ((wa * TA >= 64) & (wb * TB >= 64) & away).any(): return None                             # the two parts touch or overlap away from the cut
    s = wa + wb; T = np.where(s > 1, (wa * TA + wb * TB) / np.maximum(s, 1), wa * TA + wb * TB); T = np.clip(np.round(T), 0, 255).astype(np.uint8); l, n = comps(T)
    if n == 0: return None
    K = l == 1 + int(np.bincount(l.ravel())[1:].argmax()); hk = bad_shape(T, holes(K))
    if hk[0] or max(np.ptp(np.nonzero(K.any(1))[0]), np.ptp(np.nonzero(K.any(0))[0])) > MAX_SIDE or bins(T, K) != bins(A['T'], A['K']): return None
    return dict(T=T, K=K), dict(donor=B['name'], width_ratio=round(q[2] / W, 3))
# ---------------------------------------------------------------- the warp
def spread(shape, sigma, rng): p = int(3 * sigma) + 2; g = cv2.GaussianBlur(rng.standard_normal((shape[0] + 2 * p, shape[1] + 2 * p)).astype(np.float32), (0, 0), sigma)[p:-p, p:-p] * 2 * np.sqrt(np.pi) * sigma; return ndtr(g)
def geometry(q, rng, k):
    """-> function that resamples q['T'] (T without offset), the source coordinates, and the record"""
    T, K = q['T'].astype(np.float64), q['K']; lg = lambda r, u: float(np.exp(k * (np.log(r[0]) + (np.log(r[1]) - np.log(r[0])) * u))); rot, sh = (k * R[n] * rng.uniform(-1, 1) for n in ('rot', 'shear')); sc, wl = lg(R['scale'], rng.random()), lg(R['width'], rng.random())
    sk = thin(K); sd = np.where(K, ndi.distance_transform_edt(K) - .5, .5 - ndi.distance_transform_edt(~K)); iy, ix = ndi.distance_transform_edt(~sk, return_distances=False, return_indices=True); hw = np.maximum(sd[iy, ix] + .5, 1.); hw = np.maximum(ndi.gaussian_filter(hw, 4), sd); phi = ndi.gaussian_filter(sd, 1.)
    ny, nx = np.gradient(phi); nn = np.hypot(ny, nx) + 1e-6; ny, nx = ny / nn, nx / nn; al = np.exp(k * (np.log(R['along'][0]) + np.log(R['along'][1] / R['along'][0]) * spread(T.shape, R['along_fwhm'] / 2.3548, rng)[iy, ix])); s = ndi.gaussian_filter(wl * al, 4)
    psi = sc * (phi + hw * (s - 1)); top = np.maximum(sc * hw * s, .5); half = .5 * np.minimum(top, hw); deep = np.where(top <= hw, half + (psi - half) * (hw - half) / np.maximum(top - half, 1e-3), np.minimum(psi, hw)); tgt = np.where(psi <= half, psi, deep); dy, dx = (ndi.gaussian_filter(q_ * (tgt - phi), 1.5) for q_ in (ny, nx)) if k else (0 * phi, 0 * phi)      # move along the normal from the own depth to the depth to read at
    a, b = np.radians(rot), np.tan(np.radians(sh)); M = sc * np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ np.array([[1, 0], [b, 1]]); Mi = np.linalg.inv(M); ys, xs = np.nonzero(K); c = np.array([(ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2]); cor = np.array([[y, x] for y in (ys.min(), ys.max()) for x in (xs.min(), xs.max())]) - c; m = np.abs(cor @ M.T).max(0)
    pad = 20 + 4 * k * R['el_sd'] + float(np.max(np.where(K, sc * hw * np.maximum(s - 1, 0), 0))); N = [int(np.ceil(2 * (v + pad))) for v in m]; N = [n + ((n - 1 - int(round(2 * v))) % 2) for n, v in zip(N, c)]; g = np.mgrid[:N[0], :N[1]].astype(float); g = g - (np.array(N)[:, None, None] - 1) / 2; e = []
    for _ in range(2): p = int(3 * R['el_sigma']) + 2; e.append(cv2.GaussianBlur(rng.standard_normal((N[0] + 2 * p, N[1] + 2 * p)).astype(np.float32), (0, 0), R['el_sigma'])[p:-p, p:-p] * 2 * np.sqrt(np.pi) * R['el_sigma'] * R['el_sd'] * k)
    Y, X = (Mi[i, 0] * (g[0] - e[0]) + Mi[i, 1] * (g[1] - e[1]) + c[i] for i in (0, 1)); at = lambda z, o=1, mode='nearest': ndi.map_coordinates(z, [Y, X], order=o, mode=mode); inside = at((sd > -14).astype(float)) > 0; yy, xx = Y + at(dy), X + at(dx); V = ndi.map_coordinates(T, [yy, xx], order=3, mode='constant'); V = np.where(inside & (at(psi) > -13), np.clip(V, 0, 255), 0)
    return V, (at(iy.astype(float), 0), at(ix.astype(float), 0)), dict(rot=round(rot, 2), shear=round(sh, 2), scale=round(sc, 3), width=round(wl, 3))
def offset(V, src, shape, rng, k):
    f = spread(shape, R['along_fwhm'] / 2.3548, rng); iy, ix = (np.clip(q, 0, n - 1).astype(int) for q, n in zip(src, shape)); o = k * (R['T'][0] + (R['T'][1] - R['T'][0]) * f[iy, ix]); V = V + o * np.clip((V - 160) / 50, 0, 1); return np.where(V >= 64, np.clip(np.round(V), 0, 255), 0).astype(np.uint8)
def warp(L, pool, k=1, seed=SEED, why=None):
    """one seeded warp of one real letter -> dict(T, K, st, rec), or None if no valid draw was found. pool = letters that may give a joined end (only same bin, scroll and component are used)"""
    why = {} if why is None else why; key = [seed, zlib.crc32(L['name'].encode())]; rng = np.random.default_rng(key + [0]); want = bins(L['T'], L['K']); q, jr = L, None
    if rng.random() < P_JOIN:
        z = join(L, pool, rng, k)
        if z: q, jr = z
    nh = holes(q['K'])
    for g in range(SHAPES):
        V, src, rec = geometry(q, np.random.default_rng(key + [1, g]), k); T0 = np.where(V >= 64, np.round(V), 0).astype(np.uint8); b, K = bad_shape(T0, nh)
        if b: why[b] = why.get(b, 0) + 1; continue
        sk = thin(K)
        for t in range(TDRAWS):
            T = offset(V, src, q['T'].shape, np.random.default_rng(key + [2, g, t]), k); b2, K2 = bad_shape(T, nh)
            if b2 is None and bins(T, K2, sk if np.array_equal(K, K2) else None) == want: return dict(name=L['name'], unit=L['unit'], st=L['st'], T=T, K=K2, rec=dict(rec, join=jr, shape_draw=g, T_draw=t))
            why['bin'] = why.get('bin', 0) + 1
    why['given up'] = why.get('given up', 0) + 1; return None
