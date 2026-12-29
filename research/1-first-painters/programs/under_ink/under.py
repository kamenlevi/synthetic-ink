"""lab under (PF0_UNDER.md): the papyrus UNDER and AROUND real ink, four reader-free CT measurements on TR2's fold-0 training letters (TR2_LETTERS_iiall a6533644), FAINT deciding.
Every line: l = value(letter) - mean over NEAR sites of value(NEAR); placebo p = value(N1) - mean value(N2, N3); tratio.est (read_mix weighting, places resampled, 4000, seed 59), 99 %.
 (1) DENSITY under the ink: log mean CT over the CORE at r-6..r.                    band +-3 %
 (2) SURFACE: half-level crossing of each site's own smoothed profile (layers; + = outward = RAISE).   band +-.25 layer
 (3) ANISOTROPY: A = log(l1/l2) of the FINE-band structure tensor over the CORE, summed over r-3..r+4.   band +-.05
 (4) LOCATION ((148): ring 8-20 px; 2-8 px beside as the halo / wicking band): the letter's RING (8-20 px, ok_ring) vs the same ring at NEAR: log mean CT and A (FINE) at r-3..r-1, each at 99.5 %.   bands +-3 %, +-.05
Commands: dry (made-up volumes only) | plumb (real letters: crops, cuts, layers, ring px counts; no CT statistic) | run (the one reading).
CPU: nice 17, <= 4 threads; no launch-time taskpolicy -b."""
import argparse, json, os, sys, time, hashlib
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v_, '4')      # the checker (e)
os.nice(max(0, 17 - os.nice(0)))
HERE = os.path.dirname(os.path.abspath(__file__)); LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio']
import tratio as TR
E, T, np, cv2, cg5, YC = TR.E, TR.T, TR.np, TR.cv2, TR.cg5, TR.YC
from scipy import ndimage as ndi
cv2.setNumThreads(1)
PRE = 'LABS/checks/work/deliver_v8/preregs'
PF0S = {f'{HERE}/PF0_UNDER.md': '7490cde3bfede0467bbf1226dd0d68cb', f'{HERE}/PF0_UNDER_AMEND1.md': 'c6923a2879f87fba9d04169296e62493'}      # the checker (b)
R_PF0, R_PF0_MD5 = f'{PRE}/FILED_UNDER_EXT.md', 'b5e50292382b3f4c8f24e5ebdf2a2869'      # the test rules on PF0_UNDER: part 4's deciding ring is 8-20 px; 2-8 px beside
LETTERS, LET_MD5 = f'{LB}/tratio2/out/TR2_LETTERS_iiall.npz', 'a6533644f33631cff3d3e67eaf320ef9'
TR_MD5 = 'decf15d2e252ca119fc9e47b863fa342'
CHECKED, OUT = f'{HERE}/CHECKED_EXT2_UNDER.txt', f'{HERE}/out'
S12, S33 = 1.2, float(E.S25)                                       # FINE = x - G1.2 x (tplant.fine); MIDDLE = G1.2 x - G3.30 x
MINPX, SATMAX, NB = 20, .01, 4000
BD, BS, BA = (np.log(.97), np.log(1.03)), (-.25, .25), (-.05, .05)      # bands (lower, upper): density / ring brightness (log .97 / log 1.03, as the PF0), surface (layers), anisotropy (A)
EB = 10                                                           # the checker (c): ring px within 10 px of the window border (a clipped crop edge; 3 sigma of G3.3) are dropped
L1, L3, L4 = np.arange(-6, 1), np.arange(-3, 5), np.arange(-3, 0)   # deciding layers (offsets from r), parts 1, 3, 4
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def pins():
    md5f(TR.__file__) == TR_MD5 or stop('tratio.py is not decf15d2'); md5f(LETTERS) == LET_MD5 or stop('TR2_LETTERS_iiall is not a6533644')
# ---------------------------------------------------------------- the measure, per site (shared by dry and run)
def tensor(B, R):
    """structure tensor per layer: means over px R of (gx^2, gy^2, gx gy), central differences on the band image B (L, h, w) -> (L, 3)"""
    gx = np.zeros_like(B); gy = np.zeros_like(B); gx[:, :, 1:-1] = .5 * (B[:, :, 2:] - B[:, :, :-2]); gy[:, 1:-1, :] = .5 * (B[:, 2:, :] - B[:, :-2, :])
    gx, gy = gx[:, R].astype(np.float64), gy[:, R].astype(np.float64); return np.stack([(gx * gx).mean(1), (gy * gy).mean(1), (gx * gy).mean(1)], 1)
def bands(X):
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), S12) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), S33) for x in X]); return X - g1, g1 - g2
def stroke_tensor(k):
    """the outline's own structure tensor (G2-blurred mask on the unclipped canvas), summed: its theta is the stroke edges' gradient direction"""
    Kf = TR.masks(k)['K'].astype(np.float32); B = cv2.GaussianBlur(Kf, (0, 0), 2.)[None]; return tensor(B, np.ones(Kf.shape, bool))[0] * Kf.size
_RM = {}
def rings_full(k, m=28):
    """(148): the deciding ring 8-20 px and the beside band 2-8 px outside the outline, on the UNCLIPPED canvas (tratio.masks' canvas)"""
    key = (k.shape, k.tobytes())
    if key not in _RM:
        Kf = TR.masks(k, m)['K']; dout = cv2.distanceTransform((~Kf).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); _RM.clear(); _RM[key] = (~Kf & (dout > 8) & (dout <= 20), ~Kf & (dout > 2) & (dout <= 8))
    return _RM[key]
_C7 = {}
def core7(k, m=28):
    """beside only: the outline eroded 7 px on the unclipped canvas (the FINE band's reach from the ink's edge is about 4-5 px)"""
    key = (k.shape, k.tobytes())
    if key not in _C7:
        Kf = TR.masks(k, m)['K']; din = cv2.distanceTransform(np.pad(Kf, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; _C7.clear(); _C7[key] = din > 7
    return _C7[key]
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3))        # letter-NEAR pairs (l), then N1-N2, N1-N3 (placebo)
def measure_letter(V, k, sites, okr, m=28):
    """sites = [own, NEAR..., D or None]. Per site: core mean CT (17,), shares at 255 or 0 (17,), core tensors FINE / MIDDLE (2, 17, 3); None for a cut site.
    Rings (letter and NEAR sites): each site's ring = the ring shape translated, inside the window, on ok_ring, and (NEAR) off the letter's own 2-20 px ring.
    Each PAIR is measured on the px common to both sites' rings (canvas offsets), so both sides of a pair have the same shape and px count:
    per pair and ring (8-20, 2-8): px, mean CT per layer (2, 17), tensors (2, 2, 17, 3), shares at 255 / 0 (2, 17)."""
    H = V.shape[1]; out, canv = [], []; Kf = TR.masks(k, m)['K']; shp = Kf.shape; R8f, R2f = rings_full(k, m); LRING = None
    for i, p in enumerate(sites):
        if p is None: out.append(None); canv.append(None); continue
        (y0, y1, x0, x1), RG, cut = TR.regions(k, p, H)
        if cut: out.append(None); canv.append(None); continue
        raw = np.asarray(V[:, y0:y1, x0:x1]); X = raw.astype(np.float32); C = RG['CORE']
        if C.sum() < MINPX: out.append(None); canv.append(None); continue
        F, M = bands(X); out.append(dict(m=X[:, C].astype(np.float64).mean(1), sat=((raw[:, C] == 255) | (raw[:, C] == 0)).mean(1), J=np.stack([tensor(F, C), tensor(M, C)])))
        oy7, ox7 = p[0] - m, p[1] - m; C7 = core7(k, m)[y0 - oy7:y1 - oy7, x0 - ox7:x1 - ox7]
        if C7.sum() >= MINPX: out[-1]['J7'] = tensor(F, C7)
        if i == len(sites) - 1: canv.append(None); continue                                       # D: no ring
        oy, ox = p[0] - m, p[1] - m; sl = (slice(y0 - oy, y1 - oy), slice(x0 - ox, x1 - ox)); valid = np.zeros(shp, bool)
        ib = np.zeros((y1 - y0, x1 - x0), bool); ib[max(0, EB - y0):max(0, H - EB - y0), max(0, EB - x0):max(0, H - EB - x0)] = True      # the checker (c): off the window border
        valid[sl] = okr[y0:y1, x0:x1] & ib
        if i == 0: LRING = np.zeros(V.shape[1:], bool); LRING[y0:y1, x0:x1] = ((R8f | R2f) & valid)[sl]
        elif LRING is not None: valid[sl] &= ~LRING[y0:y1, x0:x1]
        pad = lambda A: (lambda Z_: (Z_.__setitem__((slice(None),) + sl, A), Z_)[1])(np.zeros((17,) + shp, A.dtype))
        canv.append((pad(X), pad(F), pad(M), pad(raw), R8f & valid, R2f & valid))
    prs = {}
    for pi, (a, b) in enumerate(PAIRS):
        if b >= len(canv) - 1 or canv[a] is None or canv[b] is None: continue
        d = {}
        for ri in (0, 1):
            C = canv[a][4 + ri] & canv[b][4 + ri]; d[f'n{ri}'] = int(C.sum())
            if C.sum() < MINPX: continue
            d[f'b{ri}'] = np.stack([canv[s][0][:, C].astype(np.float64).mean(1) for s in (a, b)]); d[f'J{ri}'] = np.stack([np.stack([tensor(canv[s][1], C), tensor(canv[s][2], C)]) for s in (a, b)])
            d[f's{ri}'] = np.stack([((canv[s][3][:, C] == 255) | (canv[s][3][:, C] == 0)).mean(1) for s in (a, b)])
        prs[pi] = d
    return out, prs
def alloc(n):
    return dict(M=np.full((n, 5, 17), np.nan), SAT=np.full((n, 5, 17), np.nan), J=np.full((n, 5, 2, 17, 3), np.nan), PN=np.zeros((n, 5, 2), int), PB=np.full((n, 5, 2, 2, 17), np.nan),
                PJ=np.full((n, 5, 2, 2, 2, 17, 3), np.nan), J7=np.full((n, 5, 17, 3), np.nan), PS=np.full((n, 5, 2, 2, 17), np.nan), SK=np.full((n, 3), np.nan), r=np.zeros(n, int), s=np.full(n, np.nan), meas=np.zeros(n, bool))
def store(Z, q, res, nnear, sk, s):
    """core slots: 0 letter, 1..nnear NEAR (cut ones dropped, order kept), 4 D. Ring pairs: PAIRS order; [pair, ring (0: 8-20, 1: 2-8), side of the pair, ...]"""
    out, prs = res; Z['r'][q] = int(round(s)); Z['s'][q] = s; Z['SK'][q] = sk; Z['meas'][q] = True
    for i, o in enumerate(out):
        if o is None: continue
        j = 4 if i == nnear + 1 else i; Z['M'][q, j] = o['m']; Z['SAT'][q, j] = o['sat']; Z['J'][q, j] = o['J']
        if 'J7' in o: Z['J7'][q, j] = o['J7']
    for pi, d in prs.items():
        for ri in (0, 1):
            Z['PN'][q, pi, ri] = d.get(f'n{ri}', 0)
            if f'b{ri}' in d: Z['PB'][q, pi, ri] = d[f'b{ri}']; Z['PJ'][q, pi, ri] = d[f'J{ri}']; Z['PS'][q, pi, ri] = d[f's{ri}']
# ---------------------------------------------------------------- derived values
def aniso(J):
    """A = log(l1 / l2) and theta (gradient direction) of tensors (..., 3)"""
    a, b, c = J[..., 0], J[..., 1], J[..., 2]; tr = a + b; d = np.sqrt((a - b) ** 2 + 4 * c ** 2)
    with np.errstate(all='ignore'): return np.log((tr + d) / np.maximum(tr - d, 1e-300)), .5 * np.arctan2(2 * c, a - b)
def layer_idx(r, offs):
    """(n, len(offs)) layer indices and whether all lie in 0..16"""
    z = r[:, None] + offs[None]; return np.clip(z, 0, 16), ((z >= 0) & (z <= 16)).all(1)
def pick(A, z):
    """A (n, S, 17) -> (n, S, len(z_q)) at each letter's own layers z (n, k)"""
    return np.take_along_axis(A, np.broadcast_to(z[:, None, :], A.shape[:2] + z.shape[1:]), 2)
def ellp(S):
    """S (n, 4) per-site values (slots 0 letter, 1-3 NEAR) -> l, p"""
    with np.errstate(all='ignore'): return S[:, 0] - np.nanmean(S[:, 1:4], 1), S[:, 1] - np.nanmean(S[:, 2:4], 1)
def crossing(prof, r):
    """half-level crossing (PF0 2): smoothed sigma 1; own peak over [r-4, r], own trough over [r+1, r+6] (clipped); first fall below the midpoint outward from the peak, linear"""
    if not np.all(np.isfinite(prof)): return np.nan
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); a = np.arange(max(0, r - 4), r + 1); b = np.arange(r + 1, min(16, r + 6) + 1); zp = a[np.argmax(v[a])]; zt = b[np.argmin(v[b])]
    P, Tl = v[zp], v[zt]; half = .5 * (P + Tl)
    if not P > Tl: return np.nan
    for z in range(zp, zt):
        if v[z] >= half > v[z + 1]: return z + (v[z] - half) / (v[z] - v[z + 1])
    return np.nan
def crossing_at(prof, r, level):
    """beside: the first fall below a GIVEN level outward from the own peak"""
    if not np.all(np.isfinite(prof)) or not np.isfinite(level): return np.nan
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); a = np.arange(max(0, r - 4), r + 1); zp = a[np.argmax(v[a])]
    for z in range(zp, min(16, r + 6)):
        if v[z] >= level > v[z + 1]: return z + (v[z] - level) / (v[z] - v[z + 1])
    return np.nan
def levels(prof, r):
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); a = np.arange(max(0, r - 4), r + 1); b = np.arange(r + 1, min(16, r + 6) + 1); zp = a[np.argmax(v[a])]; zt = b[np.argmin(v[b])]
    pk = zp + (lambda u, w, x: .5 * (u - x) / (u - 2 * w + x) if 0 < zp < 16 and abs(u - 2 * w + x) > 1e-9 else 0.)(*(v[[zp - 1, zp, zp + 1]] if 0 < zp < 16 else (0, 1, 0)))
    return v[zp], v[zt], pk, zt - zp
# ---------------------------------------------------------------- statistics and words
def est(v, place, pc=(.5, 99.5)):
    o = np.isfinite(v); return TR.est(v[o][None], place[o], NB, pc) + (int(o.sum()),) if o.sum() > 1 else (np.nan, np.nan, np.nan, 0, 0)
def word(e, B, pos, neg, what):
    v, lo, hi = e[:3]; bt = f'[{B[0]:+.4g}, {B[1]:+.4g}]'
    if not np.isfinite(v): return 'NO LETTERS'
    if lo > 0 or hi < 0: return (pos if lo > 0 else neg) + (f' (within {bt})' if B[0] <= lo and hi <= B[1] else '')
    if B[0] <= lo and hi <= B[1]: return f'NO {what} SHOWN beyond {bt}'
    return 'OPEN'
def word4(eB, eA):
    """(148) Q4, the PF0's one word for part 4 from its two statistics, each at 99.5 %"""
    ex = [nm for nm, e in (('ring brightness', eB), ('ring anisotropy', eA)) if e[1] > 0 or e[2] < 0]
    if not (np.isfinite(eB[0]) and np.isfinite(eA[0])): return 'NO LETTERS'
    if ex: return 'LETTERS SIT ON DIFFERENT PAPYRUS SHOWN (' + ', '.join(ex) + ')'
    if BD[0] <= eB[1] and eB[2] <= BD[1] and BA[0] <= eA[1] and eA[2] <= BA[1]: return 'NEAR IS A FAIR HOST: NO LOCATION DIFFERENCE SHOWN beyond the bands'
    return 'OPEN'
f4 = lambda e: f'{e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}]'
def satflag(SAT, r, offs, slots):
    z, _ = layer_idx(r, offs); s = pick(SAT[:, slots], z).mean(2); return np.nanmax(s, 1) > SATMAX
def site_vals(Z):
    """per-site deciding values, (n, 4) each, nan where the layers are not all inside"""
    r = Z['r']; out = {}
    z1, in1 = layer_idx(r, L1); m1 = pick(Z['M'][:, :4], z1).mean(2); out['D'] = np.where(in1[:, None], np.log(m1), np.nan)
    inS = (r - 2 >= 0) & (r + 3 <= 16); out['S'] = np.array([[crossing(Z['M'][q, i], r[q]) if inS[q] else np.nan for i in range(4)] for q in range(len(r))])
    z3, in3 = layer_idx(r, L3); J3 = np.stack([np.take_along_axis(Z['J'][:, i, 0], z3[:, :, None].repeat(3, 2), 1).sum(1) for i in range(4)], 1)
    out['A'] = np.where(in3[:, None], aniso(J3)[0], np.nan)
    out['RB'] = ring_lp(Z, 0, L4, 'B'); out['RA'] = ring_lp(Z, 0, L4, 'A', 0)
    return out
def ring_pair_vals(Z, ri, offs, kind, b=0):
    """per pair (n, 5, 2): log mean CT over the pair's common ring px at layers r + offs ('B'), or A of the tensor summed over them ('A', band b); nan unless all layers inside"""
    z, inz = layer_idx(Z['r'], offs); n = len(z)
    if kind == 'B':
        v = np.take_along_axis(Z['PB'][:, :, ri], z[:, None, None, :].repeat(5, 1).repeat(2, 2), 3).mean(3); v = np.log(v)
    else:
        J = np.take_along_axis(Z['PJ'][:, :, ri, :, b], z[:, None, None, :, None].repeat(5, 1).repeat(2, 2).repeat(3, 4), 3).sum(3); v = aniso(J)[0]
    return np.where(inz[:, None, None], v, np.nan)
def ring_lp(Z, ri, offs, kind, b=0):
    """l = mean over letter-NEAR pairs of (letter - NEAR) on each pair's common px; p = mean over (N1, N2), (N1, N3) of (N1 - Nj)"""
    v = ring_pair_vals(Z, ri, offs, kind, b); d = v[..., 0] - v[..., 1]
    with np.errstate(all='ignore'): return np.nanmean(d[:, :3], 1), np.nanmean(d[:, 3:], 1)
def ring_theta(Z, ri, offs, b=0):
    z, inz = layer_idx(Z['r'], offs); J = np.take_along_axis(Z['PJ'][:, :, ri, :, b], z[:, None, None, :, None].repeat(5, 1).repeat(2, 2).repeat(3, 4), 3).sum(3); return np.where(inz[:, None, None], aniso(J)[1], np.nan)
def stats(Z, place, grp, scroll=None, full=True, log=print):
    """all words and lines; grp: 0 FAINT (decides), 1 MIDDLE, 2 STRONG. Returns the deciding estimates and words."""
    r = Z['r']; SV = site_vals(Z); F = grp == 0; res = {}
    sat1 = satflag(Z['SAT'], r, L1, slice(0, 4)); satS = satflag(Z['SAT'], r, np.arange(-4, 7), slice(0, 4)); sat3 = satflag(Z['SAT'], r, L3, slice(0, 4)); z4_, _ = layer_idx(r, L4); sat4 = np.nanmax(np.take_along_axis(Z['PS'][:, :, 0], z4_[:, None, None, :].repeat(5, 1).repeat(2, 2), 3).mean(3).reshape(len(r), -1), 1) > SATMAX
    PARTS = (('1 DENSITY UNDER THE INK', 'D', BD, 'DENSER UNDER INK SHOWN', 'LIGHTER UNDER INK SHOWN', 'DENSITY DIFFERENCE', sat1, (.5, 99.5)),
             ('2 SURFACE SHAPE (layers, + = outward)', 'S', BS, 'RAISE SHOWN', 'DENT SHOWN', 'SURFACE OFFSET', satS, (.5, 99.5)),
             ('3 ANISOTROPY (FINE, r-3..r+4)', 'A', BA, 'MORE DIRECTIONAL SHOWN', 'LESS DIRECTIONAL SHOWN', 'ANISOTROPY DIFFERENCE', sat3, (.5, 99.5)),
             ('4a RING BRIGHTNESS (8-20 px, r-3..r-1; a statistic of the one part 4 word)', 'RB', BD, 'RING BRIGHTER', 'RING DARKER', 'LOCATION DIFFERENCE', sat4, (.25, 99.75)),
             ('4b RING ANISOTROPY (8-20 px, FINE, r-3..r-1; a statistic of the one part 4 word)', 'RA', BA, 'RING MORE DIRECTIONAL', 'RING LESS DIRECTIONAL', 'LOCATION DIFFERENCE', sat4, (.25, 99.75)))
    for nm, key, B, pos, neg, what, sat, pc in PARTS:
        l, p = SV[key] if isinstance(SV[key], tuple) else ellp(SV[key])       # rings: (l, p) over pairs already
        if key == 'S':
            ep = est(np.where(F, p, np.nan), place, pc); sdp = np.nanstd(p[F]); log(f'PART 2 PRECISION FIRST, bare vs bare (placebo N1 - mean N2, N3): per-letter sd {sdp:.3f} layer; place-level {f4(ep)} ({ep[4]} letters) -> half-width {(ep[2] - ep[1]) / 2:.3f} layer')
        e = est(np.where(F, l, np.nan), place, pc); ep = est(np.where(F, p, np.nan), place, pc); differ = ep[1] > 0 or ep[2] < 0; w0 = word(e, B, pos, neg, what); w = w0 + (' [NEAR SITES DIFFER: the judge rules]' if differ else '')
        eg = est(np.where(F & ~sat, l, np.nan), place, pc); wg = word(eg, B, pos, neg, what); sens = wg != w0      # a change of the 'within' tag counts too
        res[key] = dict(e=e, ep=ep, word=w, guard=eg, sens=sens, differ=differ)
        log(f'PART {nm}: FAINT l {f4(e)} ({e[3]} places, {e[4]} letters) -> {w}; NULL CHECK placebo {f4(ep)} -> ' + ('EXCLUDES 0' if differ else 'includes 0')
            + f'; guard without {int((F & sat & np.isfinite(l)).sum())} flagged letters: {f4(eg)} -> {wg}' + (' -> SATURATION-SENSITIVE' if sens else ' (holds)'))
        if full:
            for gn, g in (('NON-FAINT', grp > 0), ('ALL', grp >= 0)):
                e_ = est(np.where(g, l, np.nan), place, pc); log(f'    beside, no word: {gn}: l {f4(e_)} ({e_[4]} letters); placebo {f4(est(np.where(g, p, np.nan), place, pc))}')
            if scroll is not None:
                for sc in sorted(set(scroll)):
                    e_ = est(np.where(F & (scroll == sc), l, np.nan), place, pc); log(f'    beside, no word: FAINT {sc}: l {f4(e_)} ({e_[3]} places, {e_[4]} letters)')
    w4 = word4(res['RB']['e'], res['RA']['e']); d4 = res['RB']['differ'] or res['RA']['differ']; g4 = word4(res['RB']['guard'], res['RA']['guard']); s4 = g4 != w4
    w4t = w4 + (' [NEAR SITES DIFFER: the judge rules]' if d4 else ''); res['P4'] = dict(e=res['RB']['e'], ep=res['RB']['ep'], word=w4t, guard=res['RB']['guard'], sens=s4, differ=d4)
    log(f'PART 4 WORD (one word from 4a and 4b, each at 99.5 %; (148) Q4): {w4t}; guard: {g4}' + (' -> SATURATION-SENSITIVE' if s4 else ' (holds)'))
    if not full: return res
    n = len(r); Fq = np.flatnonzero(F & Z['meas'])
    # ---- part 1 beside: by layer, s-6..s-2 pooled, grey offsets, the (g, delta) fit
    lay = []
    for o_ in range(-8, 7):
        z = r + o_; ok = (z >= 0) & (z <= 16); v = np.full((n, 4), np.nan); qq = np.flatnonzero(ok); v[qq] = np.log(Z['M'][qq, :4, z[qq]]) if len(qq) else v[qq]
        l, p = ellp(v); g = np.full(n, np.nan); g[ok] = np.stack([Z['M'][q, 0, z[q]] - np.nanmean(Z['M'][q, 1:4, z[q]]) for q in np.flatnonzero(ok)])
        e = est(np.where(F, l, np.nan), place); lay.append(f's{o_:+d}: l {f4(e)} gain {np.exp(e[0]):.3f}, grey {np.nanmean(g[F]):+.2f}, placebo {est(np.where(F, p, np.nan), place)[0]:+.4f}')
    log('  beside, part 1 by layer (FAINT; 99 % per layer, uncorrected): ' + '; '.join(lay))
    z5, in5 = layer_idx(r, np.arange(-6, -1)); v5 = np.where(in5[:, None], np.log(pick(Z['M'][:, :4], z5).mean(2)), np.nan); l5, p5 = ellp(v5)
    log(f'  beside, part 1 at s-6..s-2 only (clear of any surface offset): l {f4(est(np.where(F, l5, np.nan), place))}; placebo {f4(est(np.where(F, p5, np.nan), place))}')
    G = np.full((n, 2), np.nan); GP = np.full((n, 2), np.nan)
    for q in Fq:
        zz = np.arange(r[q] - 6, r[q] + 5); zz = zz[(zz >= 0) & (zz <= 16)]
        if len(zz) < 6: continue
        def fit(a, Bs):
            Bs = [b for b in Bs if np.all(np.isfinite(b))]
            if not Bs or not np.all(np.isfinite(a)): return np.nan, np.nan
            mn = np.mean(Bs, 0); dm = np.gradient(mn); X = np.stack([mn[zz], -dm[zz], np.ones(len(zz))], 1); c = np.linalg.lstsq(X, (a - mn)[zz], rcond=None)[0]; return c[0], c[1]
        G[q] = fit(Z['M'][q, 0], list(Z['M'][q, 1:4])); GP[q] = fit(Z['M'][q, 1], list(Z['M'][q, 2:4]))
    for j, nm in enumerate(('gain g - 1', 'shift delta (layers, + outward)')):
        log(f'  beside, part 1/2 two-parameter profile fit over r-6..r+4, {nm}: {f4(est(G[:, j], place))}; placebo {f4(est(GP[:, j], place))}')
    # ---- part 2 beside: steepest change, common level, peak, width, levels
    inS = (r - 2 >= 0) & (r + 3 <= 16); ST = np.full((n, 4), np.nan); CL = np.full((n, 4), np.nan); LV = np.full((n, 4, 4), np.nan)
    for q in Fq:
        if not inS[q]: continue
        for i in range(4):
            if np.all(np.isfinite(Z['M'][q, i])): ST[q, i] = E.surface(Z['M'][q, i]); LV[q, i] = levels(Z['M'][q, i], r[q])
        lev = np.nanmean([.5 * (LV[q, i, 0] + LV[q, i, 1]) for i in range(1, 4)]); CL[q] = [crossing_at(Z['M'][q, i], r[q], lev) for i in range(4)]
    for nm, S in (('steepest change (efree.surface, the skeptic\'s form)', ST), ('crossing at NEAR\'s common half level', CL), ('peak position z_p', LV[..., 2]), ('flank width z_t - z_p', LV[..., 3]),
                  ('log peak level P', np.log(LV[..., 0])), ('log trough level T', np.log(LV[..., 1]))):
        l, p = ellp(S); log(f'  beside, part 2: {nm}: l {f4(est(l, place))}; placebo {f4(est(p, place))}')
    # ---- part 3 beside: by layer and band; fibre and stroke directions; D frame; excess tensor
    for b, bn in ((0, 'FINE'), (1, 'MIDDLE')):
        lay = []
        for o_ in L3:
            z = r + o_; ok = (z >= 0) & (z <= 16); v = np.full((n, 4), np.nan)
            for q in np.flatnonzero(ok): v[q] = aniso(Z['J'][q, :4, b, z[q]])[0]
            l, p = ellp(v); lay.append(f's{o_:+d}: {f4(est(np.where(F, l, np.nan), place))} (placebo {est(np.where(F, p, np.nan), place)[0]:+.4f})')
        log(f'  beside, part 3 by layer, {bn}: ' + '; '.join(lay))
    zF, inF = layer_idx(r, np.arange(-3, 0)); zO, inO = layer_idx(r, np.arange(1, 5)); zU, inU = layer_idx(r, np.arange(-3, 1))
    sumJ = lambda q, i, zz, b=0: Z['J'][q, i, b, zz].sum(0)
    PHI = np.full(n, np.nan); AL = np.full((n, 2, 2), np.nan); ANG = np.full(n, np.nan); FR = np.full((n, 4), np.nan); EX = np.full(n, np.nan); A3 = SV['A']
    for q in Fq:
        if not inF[q]: continue
        nn = [i for i in (1, 2, 3) if np.all(np.isfinite(Z['J'][q, i, 0]))]
        if not nn: continue
        PHI[q] = aniso(sum(sumJ(q, i, zF[q]) for i in nn))[1]; ANG[q] = np.degrees(abs(((aniso(Z['SK'][q])[1] - PHI[q]) + np.pi / 2) % np.pi - np.pi / 2))
        if len(nn) == 3:
            phi23 = aniso(sumJ(q, 2, zF[q]) + sumJ(q, 3, zF[q]))[1]
            for j, (zz, okz) in enumerate(((zO[q], inO[q]), (zU[q], inU[q]))):
                if okz: AL[q, j] = [np.cos(2 * (aniso(sumJ(q, i, zz))[1] - phi23)) for i in (0, 1)]
        if inO[q] and np.all(np.isfinite(Z['J'][q, 0, 0])):
            Jn = lambda i: (lambda J: J / (J[0] + J[1]))(sumJ(q, i, np.r_[zU[q], zO[q]]) if inU[q] else sumJ(q, i, zO[q]))
            dJ = Jn(0) - np.mean([Jn(i) for i in nn], 0); EX[q] = np.cos(2 * (aniso(dJ)[1] - PHI[q])) if np.any(dJ != 0) else np.nan
        if np.all(np.isfinite(Z['J'][q, 4, 0])) and in3_(r[q]):
            ph = aniso(sumJ(q, 4, zF[q]))[1]; nv = np.array([np.cos(ph), np.sin(ph)]); tv = np.array([-np.sin(ph), np.cos(ph)]); z3 = r[q] + L3
            for i in range(4):
                if np.all(np.isfinite(Z['J'][q, i, 0])):
                    J = sumJ(q, i, z3); Mx = np.array([[J[0], J[2]], [J[2], J[1]]]); FR[q, i] = np.log((nv @ Mx @ nv) / (tv @ Mx @ tv))
    for j, nm in enumerate(('r+1..r+4', 'r-3..r')):
        log(f'  beside, part 3 alignment with the fibres (phi from N2, N3 at r-3..r-1; mean cos 2(theta - phi), 1 = the fibres\' direction) at {nm}: letter {f4(est(AL[:, j, 0], place))}, NEAR 1 {f4(est(AL[:, j, 1], place))}, difference {f4(est(AL[:, j, 0] - AL[:, j, 1], place))}')
    a_ = ANG[np.isfinite(ANG)]
    if len(a_): log(f'  beside, part 3 stroke-to-fibre angle (deg, 0-90): median {np.median(a_):.0f}, quartiles {np.percentile(a_, 25):.0f} / {np.percentile(a_, 75):.0f}, share under 30 deg {np.mean(a_ < 30):.0%} ({len(a_)} letters)')
    lA, _ = ellp(A3)
    for lo_, hi_ in ((0, 30), (30, 60), (60, 91)):
        o = (ANG >= lo_) & (ANG < hi_); log(f'  beside, part 3 l_A for stroke-to-fibre {lo_}-{min(hi_, 90)} deg: {f4(est(np.where(o, lA, np.nan), place))}')
    l, p = ellp(FR); log(f'  beside, part 3 in the D site\'s fibre frame, F = log(across / along gradient energy), FINE r-3..r+4: l_F {f4(est(l, place))}; placebo {f4(est(p, place))}')
    z3_, in3__ = layer_idx(r, L3); A7 = np.where(in3__[:, None], aniso(np.stack([np.take_along_axis(Z['J7'][:, i], z3_[:, :, None].repeat(3, 2), 1).sum(1) for i in range(4)], 1))[0], np.nan); l7, p7 = ellp(A7)
    log(f'  beside, part 3 on the outline eroded 7 px (clear of the ink edge\'s reach in FINE; letters with >= {MINPX} px there): l_A {f4(est(np.where(F, l7, np.nan), place))} ({int(np.isfinite(l7[F]).sum())} letters); placebo {f4(est(np.where(F, p7, np.nan), place))}')
    eA = est(np.where(F, lA, np.nan), place); log(f'  beside, part 3 PAINTERS\'s form: anisotropy factor exp(l_A) {np.exp(eA[0]):.3f} [{np.exp(eA[1]):.3f}, {np.exp(eA[2]):.3f}]; the letter\'s excess tensor vs the fibres, mean cos 2(theta_excess - phi): {f4(est(EX, place))} (1 = along the fibres\' texture, -1 = across)')
    # ---- part 4 beside: middle band, the 2-8 px band ((148)), ring direction agreement, ring px
    l, p = ring_lp(Z, 0, L4, 'A', 1); log(f'  beside, part 4 ring (8-20 px) anisotropy MIDDLE: l {f4(est(np.where(F, l, np.nan), place))}; placebo {f4(est(np.where(F, p, np.nan), place))}')
    for nm, zo in (('r-3..r-1', L4), ('r+1..r+4', np.arange(1, 5))):
        (lb, pb), (la, pa) = ring_lp(Z, 1, zo, 'B'), ring_lp(Z, 1, zo, 'A', 0)
        log(f'  beside, part 4 the 2-8 px band (where halo or wicking would show; (148)) at {nm}: log brightness l {f4(est(np.where(F, lb, np.nan), place))} (placebo {f4(est(np.where(F, pb, np.nan), place))}); A FINE l {f4(est(np.where(F, la, np.nan), place))} (placebo {f4(est(np.where(F, pa, np.nan), place))})')
    th = ring_theta(Z, 0, L4); log(f'  beside, part 4 ring fibre direction agreement, cos 2(theta_a - theta_b) on the common px: letter vs N1 {f4(est(np.where(F, np.cos(2 * (th[:, 0, 0] - th[:, 0, 1])), np.nan), place))}; N1 vs N2 {f4(est(np.where(F, np.cos(2 * (th[:, 3, 0] - th[:, 3, 1])), np.nan), place))}; '
        f'common ring px (8-20) median, letter-N1 {np.median(Z["PN"][F, 0, 0]):.0f}, N1-N2 {np.median(Z["PN"][F, 3, 0]):.0f}; pairs under {MINPX} px: letter-NEAR {int((Z["PN"][F][:, :3, 0][Z["M"][F][:, 1:4, 0] == Z["M"][F][:, 1:4, 0]] < MINPX).sum())}')
    return res
in3_ = lambda r: r - 3 >= 0 and r + 4 <= 16
# ---------------------------------------------------------------- real letters
def load():
    z = np.load(LETTERS, allow_pickle=True); K = [np.unpackbits(np.asarray(p, np.uint8))[:int(np.prod(sh))].reshape(sh).astype(bool) for p, sh in zip(z['K'], z['kshape'])]; return z, K
def checks(z, P):
    set(z['scroll'].tolist()) <= {'PHerc0139', 'PHerc0814'} or stop('a letter outside 0139 / 0814')
    SP = json.load(open(E.SPLIT)); h1 = set(SP['cells']['1A']['train']) | set(SP['cells']['1B']['train']); nm = set(str(x) for x in z['name'])
    (nm & h1) and stop('a letter window is H1A / H1B'); all(P.names[int(w)] == str(n) for w, n in zip(z['w'], z['name'])) or stop('window index and name disagree')
    any('0211' in str(x) for x in set(z['place'].tolist()) | set(z['name'].tolist())) and stop('a 0211 place'); return len(nm), len(h1)
def sites_of(z, q, H, k):
    own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]; nn = len(near); near = [p for p in near if not TR.regions(k, p, H)[2]]
    D = tuple(int(v) for v in z['D'][q]) if z['D'][q][0] >= 0 else None; return own, near, nn - len(near), D
def plumb(a):
    pins(); z, K = load(); P = cg5.Pack(E.PACK, 0, 'train'); nh = checks(z, P); drop = dict(own_cut=0, near_cut=0, no_near=0, D_none_or_cut=0); RN = []; r = np.round(z['surf']).astype(int); F = z['tb'] == 0
    for w in sorted(set(z['w'].tolist())):
        V = P.sv[w]; H = V.shape[1]; okr = TR.ok_ring(P, w)
        for q in np.flatnonzero(z['w'] == w):
            k = K[q]; own, near, nc, D = sites_of(z, q, H, k); drop['near_cut'] += nc
            if TR.regions(k, own, H)[2]: drop['own_cut'] += 1; continue
            if not near: drop['no_near'] += 1; continue
            drop['D_none_or_cut'] += D is None or TR.regions(k, D, H)[2]
            (y0, y1, x0, x1), RG, _ = TR.regions(k, own, H); oy, ox = own[0] - 28, own[1] - 28; RN.append(int((rings_full(k)[0][y0 - oy:y1 - oy, x0 - ox:x1 - ox] & okr[y0:y1, x0:x1]).sum()))
    log = [f'PLUMBING (no CT statistic): {len(z["w"])} letters in {nh[0]} windows, none of H1A / H1B ({nh[1]}); drops {drop}; letter ring px median {np.median(RN):.0f}, under {MINPX}: {int((np.array(RN) < MINPX).sum())}']
    for nm, c in (('1 r-6..r', r - 6 >= 0), ('2 r-2..r+3', (r - 2 >= 0) & (r + 3 <= 16)), ('3 r-3..r+4', (r - 3 >= 0) & (r + 4 <= 16)), ('4 r-3..r-1', r - 3 >= 0)):
        log.append(f'  part {nm}: FAINT letters with the layers inside {int((c & F).sum())} ({len(set(z["place"][c & F]))} places); ALL {int(c.sum())}')
    print('\n'.join(log), f'\n  peak {YC.foot()}', flush=True)
def run(a):
    me = md5f(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_UNDER.txt does not name this code {me}')
    R_PF0 and os.path.exists(R_PF0) and md5f(R_PF0) == R_PF0_MD5 or stop('no test rules on PF0_UNDER pinned'); all(md5f(f) == m_ for f, m_ in PF0S.items()) or stop('PF0_UNDER or AMEND1 not at its pinned md5')
    (os.path.exists(f'{OUT}/UNDER.npz') or os.path.exists(f'{OUT}/UNDER_STARTED.txt')) and stop('a run has started before: one reading only')
    os.makedirs(OUT, exist_ok=True); open(f'{OUT}/UNDER_STARTED.txt', 'w').write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} run started, code {me}\n'); print(f'RUN STARTED {time.strftime("%H:%M:%S")} (marker out/UNDER_STARTED.txt), code {me}', flush=True)
    pins(); z, K = load(); P = cg5.Pack(E.PACK, 0, 'train'); nh = checks(z, P); n = len(K); Z = alloc(n); t0 = time.time(); drop = dict(own_cut=0, near_cut=0, no_near=0, no_core=0, D_none_or_cut=0)
    for w in sorted(set(z['w'].tolist())):
        V = P.sv[w]; H = V.shape[1]; okr = TR.ok_ring(P, w)
        for q in np.flatnonzero(z['w'] == w):
            k = K[q]; own, near, nc, D = sites_of(z, q, H, k); drop['near_cut'] += nc
            if TR.regions(k, own, H)[2]: drop['own_cut'] += 1; continue
            if not near: drop['no_near'] += 1; continue
            res = measure_letter(V, k, [own] + near + [D], okr)
            if res[0][0] is None: drop['no_core'] += 1; continue
            drop['D_none_or_cut'] += res[0][-1] is None; store(Z, q, res, len(near), stroke_tensor(k), float(z['surf'][q]))
    os.makedirs(OUT, exist_ok=True); np.savez(f'{OUT}/UNDER.npz', **Z, meta=json.dumps(dict(code=me, drop=drop)))
    print(f'UNDER (PF0_UNDER {md5f(f"{HERE}/PF0_UNDER.md")}, filed {R_PF0_MD5}; no reader): {Z["meas"].sum()} of {n} letters measured in {nh[0]} windows, none of H1A / H1B; FAINT {int((Z["meas"] & (z["tb"] == 0)).sum())}; '
          f'left out {drop}; {time.time() - t0:.0f} s', flush=True)
    res = stats(Z, z['place'], z['tb'], z['scroll']); print(f'  peak {YC.foot()}. The CT only: a word says what real ink and its papyrus are against nearby bare papyrus, not what the readers use.', flush=True)
    json.dump({k: dict(e=list(v['e']), ep=list(v['ep']), word=v['word'], guard=list(v['guard']), sens=v['sens']) for k, v in res.items()}, open(f'{OUT}/UNDER_WORDS.json', 'w'), indent=1, default=float)
# ---------------------------------------------------------------- dry run: made-up volumes only
PROF = np.array([80.6, 86.3, 91.2, 98.1, 105.3, 110.4, 111.6, 107.1, 96.8, 84.5, 74.7, 69.2, 67.3, 68.2, 70.9, 74.3, 78.5])   # bare D-site mean profile, s = 8
def synth(rng, plant, Hs=256, q=0, pf=1.):
    """one made-up letter: volume (17, Hs, Hs) uint8, a bar outline at a random angle, letter box at (98, 98), NEAR at three corners, D at the fourth; okr = not within 4 px of the letter"""
    ang = rng.uniform(0, np.pi); fib = rng.normal(0, .3); yy, xx = np.mgrid[:60, :60] - 29.5; u = xx * np.cos(ang) + yy * np.sin(ang); v = -xx * np.sin(ang) + yy * np.cos(ang); k = (np.abs(u) < 24) & (np.abs(v) < 7)
    def tex(sa, sb, th):
        """fibre-like texture, stationary everywhere: 3D noise (sigma 1 across layers), each layer filtered in the Fourier domain by an oriented gaussian (sigma sa along th, sb across; periodic)"""
        n0 = ndi.gaussian_filter(rng.normal(0, 1, (17, Hs, Hs)), (1., 0, 0)); ky, kx = np.fft.fftfreq(Hs)[:, None], np.fft.rfftfreq(Hs)[None, :]
        al, ac = kx * np.cos(th) + ky * np.sin(th), -kx * np.sin(th) + ky * np.cos(th); Hf = np.exp(-2 * np.pi ** 2 * (sa ** 2 * al ** 2 + sb ** 2 * ac ** 2))
        out = np.fft.irfft2(np.fft.rfft2(n0) * Hf, s=(Hs, Hs)).astype(np.float32); return out / out.std()
    T1 = tex(5., .9, fib); T2 = rng.normal(0, 1, (17, Hs, Hs)).astype(np.float32); T2 = np.stack([cv2.GaussianBlur(x, (0, 0), .8) for x in T2]); T2 /= T2.std()
    gain = rng.normal(1, .05); V = gain * PROF[:, None, None] * (1 + .12 * T1 + .06 * T2)
    own = (98, 98); KW = np.zeros((Hs, Hs), bool); KW[98:158, 98:158] = k; s = 8.
    if plant in ('DENT', 'RAISE'):                                                                     # the profile envelope moved by -/+ .5 layer inside the outline; the texture untouched
        d = -.5 if plant == 'DENT' else .5; Ps = np.interp(np.arange(17) - d, np.arange(17), PROF); V[:, KW] = gain * Ps[:, None] * (1 + .12 * T1[:, KW] + .06 * T2[:, KW])
    elif plant == 'DENSITY': V[2:9, KW] *= 1.05
    elif plant == 'ANISO':
        T3 = tex(5., .9, fib); V[5:13, KW] += .08 * PROF[5:13, None] * T3[5:13][:, KW]
    elif plant == 'LEAK': V[9:13, KW] *= 1.09
    elif plant == 'RING':
        dk = cv2.distanceTransform((~KW).astype(np.uint8), cv2.DIST_L2, 5); RZ = (dk > 0) & (dk <= 22); V[5:8][:, RZ] *= 1.05
    elif plant == 'RINGANISO':                                                                          # the checker (d): fibre-aligned texture added in the ring, zero mean
        dk = cv2.distanceTransform((~KW).astype(np.uint8), cv2.DIST_L2, 5); RZ = (dk > 6) & (dk <= 22); T3 = tex(5., .9, fib); V[5:8][:, RZ] += .10 * PROF[5:8, None] * T3[5:8][:, RZ]
    elif plant == 'SAT' and q % 3 == 0:                                                                 # the checker (d): 10 % of the letter's outline voxels at 255, r-6..r, on a third of the letters
        Vs = V[2:9]; msk = rng.random(Vs.shape) < .10; msk &= KW[None]; Vs[msk] = 255.
    elif plant == 'NEARDIFF': KN = np.zeros((Hs, Hs), bool); KN[8:68, 8:68] = k; V[2:9, KN] *= 1.05       # the checker (d): NEAR 1 denser -> the placebo must flag NEAR SITES DIFFER
    elif plant == 'WIDE': V[2:9, KW] *= pf                                                              # the checker (d): a per-place density factor, mean 1, sd .08 -> OPEN
    V = np.clip(np.rint(V), 0, 255).astype(np.uint8); okr = ~cv2.dilate(KW.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)
    return V, k, own, [(8, 8), (8, 188), (188, 8)], (188, 188), okr, s
def dry(a):
    pins(); t0 = time.time(); print(f'DRY (made-up volumes only), code {md5f(os.path.abspath(__file__))}', flush=True)
    # unit checks
    J = np.array([3., 1., .5]); ev = np.linalg.eigvalsh(np.array([[3., .5], [.5, 1.]])); print(f'  aniso vs eigvalsh: {aniso(J)[0]:.6f} vs {np.log(ev[1] / ev[0]):.6f}; theta {np.degrees(aniso(J)[1]):.2f} deg')
    abs(aniso(J)[0] - np.log(ev[1] / ev[0])) < 1e-9 or stop('aniso wrong')
    from scipy.special import erf
    errs = [abs(crossing(100 - 40 * .5 * (1 + erf((np.arange(17) - c0) / 1.5)), 8) - c0) for c0 in np.linspace(7.2, 9.8, 14)]; print(f'  crossing on erf steps at 7.2..9.8: largest error {max(errs):.3f} layer'); max(errs) < .05 or stop('crossing biased')
    rng = np.random.default_rng(11); NP, NL = 30, 10; place = np.repeat(np.arange(NP), NL).astype(str); grp = np.zeros(NP * NL, int); out = {}
    for plant in ('NULL', 'DENT', 'RAISE', 'DENSITY', 'ANISO', 'LEAK', 'RING', 'RINGANISO', 'SAT', 'NEARDIFF', 'WIDE'):
        Z = alloc(NP * NL); PF = rng.normal(1, .08, NP)
        for q in range(NP * NL):
            V, k, own, near, D, okr, s = synth(rng, plant, q=q, pf=PF[q // NL]); res = measure_letter(V, k, [own] + near + [D], okr); res[0][0] is None and stop('made-up letter not measured'); store(Z, q, res, 3, stroke_tensor(k), s)
        L = []; out[plant] = stats(Z, place, grp, full=True, log=L.append); print(f'  --- made-up {plant} ({NP} places x {NL} letters; {time.time() - t0:.0f} s)\n' + '\n'.join('    ' + x for x in L), flush=True)
    W = {p: {k_: v['word'] for k_, v in r_.items()} for p, r_ in out.items()}; V_ = {p: {k_: v['e'][0] for k_, v in r_.items()} for p, r_ in out.items()}
    shown = lambda w: w.startswith(('DENSER', 'LIGHTER', 'RAISE', 'DENT', 'MORE', 'LESS', 'RING ', 'LETTERS SIT'))
    print('  MATRIX plant x part (S = a SHOWN word, . = none; P4 = the one part 4 word): parts D S A RB RA P4'); [print(f'    {p:9s} ' + ' '.join('S' if shown(W[p][k_]) else '.' for k_ in ('D', 'S', 'A', 'RB', 'RA', 'P4'))) for p in W]
    TARGET = dict(NULL=(), DENT=('S',), RAISE=('S',), DENSITY=('D',), ANISO=('A',), RING=('RB', 'P4'), LEAK=(), RINGANISO=('RA', 'P4'), SAT=('D',), NEARDIFF=('D',), WIDE=('D',))
    nr = [p for p in W if not p.startswith('RING')]; v4 = [V_[p]['RA'] for p in nr]; print(f'  4b l under the {len(nr)} plants that leave the ring alone: ' + ', '.join(f'{x:+.4f}' for x in v4) + f'; mean {np.mean(v4):+.4f}, positive {sum(x > 0 for x in v4)} of {len(v4)}')
    LEAKOK = dict(DENSITY=('S',), LEAK=('S',), DENT=('D',), RAISE=('D',), NEARDIFF=('S',))      # SAT: allowed where its guard flips (below)       # (DENT / RAISE -> D: a moved envelope changes r-6..r, as PF0 2 said)                                                            # measured leaks, disclosed: a density step ending at r and an ink-layer brightness move the crossing
    off = {p: [k_ for k_ in ('D', 'S', 'A', 'RB', 'RA') if shown(W[p][k_]) and k_ not in TARGET[p] and k_ not in LEAKOK.get(p, ()) and not (p == 'SAT' and out[p][k_]['sens'])] for p in W}; print(f'  off-target SHOWN beyond the disclosed leaks: {off}')
    ok = dict(NULL_no_shown=not any(shown(w) for w in W['NULL'].values()), no_off_target=not any(off.values()),
              DENT=W['DENT']['S'].startswith('DENT SHOWN') and -.65 < V_['DENT']['S'] < -.35, RAISE=W['RAISE']['S'].startswith('RAISE SHOWN') and .35 < V_['RAISE']['S'] < .65,
              DENSITY=W['DENSITY']['D'].startswith('DENSER') and abs(V_['DENSITY']['D'] - np.log(1.05)) < .01, ANISO=W['ANISO']['A'].startswith('MORE DIRECTIONAL'),
              RING=W['RING']['RB'].startswith('RING BRIGHTER') and abs(V_['RING']['RB'] - np.log(1.05)) < .01 and W['RING']['P4'].startswith('LETTERS SIT'),
              NULL_P4_FAIR_HOST=W['NULL']['P4'].startswith('NEAR IS A FAIR HOST'), RINGANISO=W['RINGANISO']['RA'].startswith('RING MORE') and W['RINGANISO']['P4'].startswith('LETTERS SIT'),
              SAT_GUARD=bool(out['SAT']['D']['sens']), NEARDIFF_TAG='NEAR SITES DIFFER' in W['NEARDIFF']['D'], WIDE_OPEN=W['WIDE']['D'] == 'OPEN',
              NULL_no_tag=not any(v['differ'] for v in out['NULL'].values()))
    print(f'  CHECKS: {ok}; peak {YC.foot()}', flush=True); all(ok.values()) or stop('a made-up check failed')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['dry', 'plumb', 'run']); a = p.parse_args(); dict(dry=dry, plumb=plumb, run=run)[a.cmd](a)
