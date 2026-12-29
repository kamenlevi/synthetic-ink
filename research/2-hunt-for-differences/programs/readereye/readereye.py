"""lab readereye: look INSIDE the frozen real-ink readers (T3__RP__1A/1B) at real TR2 (i) letters versus the SAME letter masks painted with our synthetic inks
on the same bare papyrus (PF0_READEREYE.md; task NOTES_READEREYE f43f52b7). Report-only; CPU only; no word gates anything.
Letters / hosts: lab hug's checked items (hug/out/HUG_ITEMS.npz 0d97b37a: TR2 (i) letters, NEAR 1 = the host p), letter K, surface s.
Versions at the host p (window coordinates; all rendered clip(rint) to 8 bit):
  BARE    the host untouched (reference)
  MOVED   real: the letter's own voxels (all 17 layers) on K dilated 8 px (K8) pasted at p (positive control; carries real edge spill)
  PLACM   placebo: the voxels of K8 at NEAR 2 (bare papyrus) pasted at p (the null for MOVED: a papyrus swap of the same footprint)
  FS, FM  the painter lab's own train3arms8.fs / .fm (imported, md5-pinned) with m = K (binary), s_ = round(s), dose k = 1 (the mean letter, E[0][m] = KREF_H)
  MX      the painter lab's MX on K if the painter lab supplies a CPU route (see MXMODE); otherwise not run (printed)
  OWN     the letter at its own site, untouched (beside: activations only, own ring)
Inside the readers (forward hooks; the scorer's own path yard_cause.map_W via tplant.score_regions, mode W, window statistics from lab hug's caches):
  2-D units: stem output g (16 ch), body e0..e3, d0..d2 (each Sequential's output), the logit. Per unit and version: mean over CORE (K), EDGE (outside K, 0-2 px),
  SPILL (2-8 px), RING (8-20 px), at the unit's own resolution (area-weighted masks). 3-D stem: conv blocks 1 / 2 (after IN with the window's stats and leaky ReLU) and the
  depth attention, per channel and layer s-3..s+6, same regions, on a K box + 24 px crop.
  Score: tplant.score_regions on K (the HUG harness's number) per version.
Attribution: integrated gradients from BARE to the version (straight path, 4 midpoint steps), target = mean over K of the sigmoid map, on the K box + 72 px crop (efree.grad_at's
  crop rule). Cells = layer (s-3..s+6, other) x band (FINE x - G1.2 x, MIDDLE G1.2 x - G3.31 x, COARSE G3.31 x: the pinned T_W bands, applied to the version's change) x region
  (CORE / EDGE / SPILL / RING / FAR); each cell = sum over its voxels of the path-mean gradient times the band part of the change (cells sum to the IG total; completeness printed).
Descriptors (reader-free, per letter and version, at the host): per-layer log brightness CORE / RING (s-3..s+6), FINE / MIDDLE log rms CORE / RING at s+1..s+2, EDGE and SPILL
  log brightness / RING at s+1..s+3, stroke width (2 x mean inside distance at K's ridge), ink extent, peak depth (parabolic argmax of the CORE excess over s-3..s+6).
Attribution (replaces the IG sketch; PF0 section 4): part insertion, forward only, see parts().
Commands: check (reader-free paint checks) | smoke (timing only) | run (RE_READERS, RE_LETTERS, RE_TAG, RE_IG_READERS; writes out/<TAG>__<reader>.npz). The reading: lines_readereye.py."""
import argparse, json, os, sys, time
TH = os.environ.get('RE_THREADS', '3')
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = TH
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); NX = 'LABS/first_painters/code/proxy4/next'
sys.path[:0] = [f'{LB}/hug', f'{LB}/surface', f'{LB}/mr2', f'{LB}/mr', f'{LB}/plant3', f'{LB}/tratio2', f'{LB}/tratio', f'{LB}/tplant', f'{LB}/efree']
import hug as H
M2, P3, T, TR, E, np, cv2, YC, cg5, FI, SU, PH = H.M2, H.P3, H.T, H.TR, H.E, H.np, H.cv2, H.YC, H.cg5, H.FI, H.SU, H.PH
OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_READEREYE.txt'
A8_PATH, A8_MD5 = f'{NX}/train3arms8.py', '86498d196a2d9889dc2c54204fdcf5eb'      # pinned in PF0 at filing (md5 of the painter lab's file as read)
HS_PATH, HS_MD5 = f'{NX}/hugsub.py', '7acb6529e65789735dc8b01675e9420c'
ITEMS, ITEMS_MD5 = f'{LB}/hug/out/HUG_ITEMS.npz', '0d97b37a13c9eda8cf3316651b245101'
DIL, EDGE_PX, SPILL_PX, RING_PX, CROP3, IG_STEPS, SEED = 0, 2, 8, 20, 24, 4, 2111          # A2: DIL 0 = K-only paste (JUDGE's MOVED); was 8
REG = ('CORE', 'EDGE', 'SPILL', 'RING'); REG5 = REG + ('FAR',); RELZ = np.arange(-3, 7); BANDS = ('FINE', 'MIDDLE', 'COARSE')
ARMS = ['MOVED', 'PLACM', 'FS', 'FM', 'FE']; MXMODE = os.environ.get('RE_MX', '')          # '' -> MX not run
VERS = ['BARE'] + ARMS + (['MX'] if MXMODE else []) + ['OWN']; IGV = [v for v in VERS if v not in ('BARE', 'OWN')]
UNITS2 = [('g', 16), ('e0', 24), ('e1', 48), ('e2', 72), ('e3', 96), ('d0', 72), ('d1', 48), ('d2', 24), ('o', 1)]
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def md5(p): return E.md5f(p)
_A8 = []
def a8():
    if not _A8:
        for p_, m_ in ((A8_PATH, A8_MD5), (HS_PATH, HS_MD5)): m_ is None or md5(p_) == m_ or stop(f'{os.path.basename(p_)} is not {m_}')
        sys.path.insert(0, NX); import train3arms8 as A; _A8.append(A)
    return _A8[0]
# ---------------------------------------------------------------- letters, order, sites
def load():
    md5(ITEMS) == ITEMS_MD5 or stop('HUG_ITEMS is not 0d97b37a'); zi = np.load(ITEMS); z, K, ix, place, half = H.letters()
    np.array_equal(zi['ix'], ix) or stop('letters differ from HUG_ITEMS'); T.STRICT[0] = False; return z, K, zi, place, half          # placement asserts raise Placement (as hug's Plants sets)
def order(zi, place):
    """place-balanced order of the usable hosts: a [SEED]-seeded shuffle within each place, then round robin over the places (sorted)"""
    r = np.random.default_rng(SEED); use = np.flatnonzero(zi['use']); byp = {p: list(r.permutation(use[place[use] == p])) for p in sorted(set(place[use]))}; o = []
    while any(byp.values()):
        for p in sorted(byp):
            if byp[p]: o.append(int(byp[p].pop(0)))
    return np.array(o)
def near2(V, z, K, q, p1):
    """the second NEAR site of the letter that is not cut and passes TPLANT's placement (as hug.site for NEAR 1), else None"""
    H_ = V.shape[1]; k = K[q]; nc = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]; nc = [p for p in nc if not TR.regions(k, p, H_)[2] and p != tuple(p1)]
    for p in nc:
        try: T.in_tile(p, k, H_); return p
        except T.Placement: continue
    return None
def dil(k, r):
    """K dilated by r px on a padded frame -> (mask, offset of the frame's corner relative to K's corner)"""
    kp = np.pad(k, r); d = cv2.distanceTransform((~kp).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); return d <= r, -r
def paste(V, src, dst, k, r=DIL):
    """the voxels of K dilated r px at src, pasted at dst (window coordinates, both inside the window, else None)"""
    Hh = V.shape[1]; m, o = dil(k, r); yy, xx = np.nonzero(m); ys, xs = yy + src[0] + o, xx + src[1] + o; yd, xd = yy + dst[0] + o, xx + dst[1] + o
    if min(ys.min(), xs.min(), yd.min(), xd.min()) < 0 or max(ys.max(), xs.max(), yd.max(), xd.max()) >= Hh: return None
    return yd, xd, np.asarray(V[:, ys, xs]).astype(np.uint8)
MDIL = 8          # the paint mask m for FS / FM: K dilated 8 px (L2), DECLARED (training's m is the ink item's own halo, median 3.2 x K, flat level to 8+ px past K: the painter lab 20:46 / 20:49)
def mask_m(Kc): return cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= MDIL
def paint_fs_fm(V, p, k, s):
    """the painter lab's train3arms8.fs / .fm on the canvas at p with m = K dilated 8 px, s_ = round(s), k = 1 (E[0][m] = KREF_H / |m| per px summed: mean over m of the layer sum = KREF_H): -> {FS: edit, FM: edit} rendered on m"""
    A = a8(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]); m = mask_m(Kc)
    if m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any(): return dict(FS=None, FM=None)          # A3: m meets the canvas (window) edge -> no paint arm on this host (counted), was a STOP
    Ef = np.zeros(B.shape, np.float64); Ef[0][m] = A.KREF_H; out = {}
    for nm, f in (('FS', A.fs), ('FM', A.fm)):
        D = np.asarray(f(B, Ef, m, int(round(s))), np.float32); np.any(D[:, ~m]) and stop(f'{nm} painted outside m'); ii, jj, val, *_ = P3.render(B.astype(np.float32), D, m); out[nm] = (y0 + ii, x0 + jj, val)
    return out
FE_XS, FE_YS, M_FM = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .500, .389, .269, 0), .47      # the judge the test rulesfa35 section 1, pinned
def paint_fe(V, p, k, s, fm_edit=None):
    """FE in the painter lab's (B') form (the painter lab 20:46 / 20:49; the judge has not ruled A / B / B' when filed): sd = dout - din from K (cv2 precise L2), w = the judge's (185) profile,
    per FM-painted layer z: D_FE[z] = a_z w(sd) ((1 - .47) + .47 B[z] / mean_w B[z]) on w > 0, a_z = FM's mean added per voxel over m on layer z (pre-8-bit). Level inside K deep = FM's; total about .45 of FM's"""
    A = a8(); Hh = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, Hh); B = np.asarray(V[:, y0:y1, x0:x1]).astype(np.float64); m = mask_m(Kc); Ef = np.zeros(B.shape, np.float64); Ef[0][m] = A.KREF_H
    Dm = np.asarray(A.fm(B, Ef, m, int(round(s))), np.float64); din = cv2.distanceTransform(np.pad(Kc, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    dout = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); wv = np.interp(dout - din, FE_XS, FE_YS); sup = wv > 0
    if sup[0].any() or sup[-1].any() or sup[:, 0].any() or sup[:, -1].any() or m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any(): return None          # A3: as FS / FM
    D = np.zeros_like(B)
    for zl in np.nonzero(np.abs(Dm).reshape(17, -1).max(1) > 0)[0]:
        mw = float((wv[sup] * B[zl][sup]).sum() / wv[sup].sum()); a_z = float(Dm[zl][m].mean()); D[zl][sup] = (a_z * wv * ((1 - M_FM) + M_FM * B[zl] / mw))[sup]
    ii, jj, val, *_ = P3.render(B.astype(np.float32), D.astype(np.float32), sup); return (y0 + ii, x0 + jj, val)
def paint_mx(V, p, k, s):
    stop('MX route not supplied')          # filled only if the painter lab supplies a CPU MX-on-K route (PF0 section 3)
# ---------------------------------------------------------------- regions
def regions_box(Kb):
    """full-resolution region masks from K placed on a frame: CORE = K, EDGE 0 < d <= 2, SPILL 2 < d <= 8, RING 8 < d <= 20, FAR d > 20 (d = L2 distance outside K)"""
    d = cv2.distanceTransform((~Kb).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dict(CORE=Kb, EDGE=~Kb & (d <= EDGE_PX), SPILL=(d > EDGE_PX) & (d <= SPILL_PX), RING=(d > SPILL_PX) & (d <= RING_PX), FAR=d > RING_PX)
def wmeans(A, R, regs=REG):
    """A (C, h, w) at a reduced resolution; R full-res masks (Hf, Wf) -> (C, len(regs)) area-weighted means"""
    C, h, w = A.shape; out = np.full((C, len(regs)), np.nan)
    for j, r in enumerate(regs):
        m = cv2.resize(R[r].astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) if R[r].shape != (h, w) else R[r].astype(np.float32); sw = m.sum()
        if sw > 0: out[:, j] = (A.reshape(C, -1) @ m.reshape(-1)) / sw
    return out
# ---------------------------------------------------------------- inside the reader
class Hooks:
    def __init__(self, m):
        self.a = {}; self.h = [m.body.register_forward_pre_hook(lambda mod, inp: self.a.__setitem__('g', inp[0].detach()))]
        for i, b in enumerate(m.body.e): self.h.append(b.register_forward_hook(lambda mod, inp, out, i=i: self.a.__setitem__(f'e{i}', out.detach())))
        for i, b in enumerate(m.body.d): self.h.append(b.register_forward_hook(lambda mod, inp, out, i=i: self.a.__setitem__(f'd{i}', out.detach())))
        self.h.append(m.body.o.register_forward_hook(lambda mod, inp, out: self.a.__setitem__('o', out.detach())))
def acts2(px, m, hk, V, st, S, G, sb, at_site, k, e):
    """the scorer's own pass (tplant.score_regions on K, mode W) with the hooks on: -> (score on K, (401, 4) unit x region means)"""
    Hh = V.shape[1]; tile = T.tile_at(dict(at=at_site), k, Hh); hk.a.clear(); sc = T.score_regions(px, m, V, st, S, G, sb, tile, e, H.regions_at(at_site, k, Hh))[0]
    by0, by1, bx0, bx1, _ = YC.box(tile); Kb = np.zeros((by1 - by0, bx1 - bx0), bool); ky, kx = np.nonzero(k); Kb[ky + at_site[0] - by0, kx + at_site[1] - bx0] = True; R = regions_box(Kb)
    return sc, np.concatenate([wmeans(hk.a[u][0].float().numpy(), R) for u, _ in UNITS2])
def edited(V, box, e):
    y0, y1, x0, x1 = box; X = np.array(V[:, y0:y1, x0:x1], np.float32)
    if e is not None:
        wy, wx, val = e; mm = (wy >= y0) & (wy < y1) & (wx >= x0) & (wx < x1); X[:, wy[mm] - y0, wx[mm] - x0] = val[:, mm]
    return X
def acts3(m, torch, V, st, S, site_, k, s, e):
    """3-D stem: blocks 1 / 2 (IN with the window's stats S, leaky ReLU) and the depth attention on a K box + 24 px crop -> (8 + 8 + 1, 10 layers s-3..s+6, 4 regions)"""
    import torch.nn.functional as F
    Hh = V.shape[1]; y0, x0 = max(0, site_[0] - CROP3), max(0, site_[1] - CROP3); y1, x1 = min(Hh, site_[0] + k.shape[0] + CROP3), min(Hh, site_[1] + k.shape[1] + CROP3)
    Kb = np.zeros((y1 - y0, x1 - x0), bool); ky, kx = np.nonzero(k); Kb[ky + site_[0] - y0, kx + site_[1] - x0] = True; R = regions_box(Kb); f = m.stem.features
    with torch.no_grad():
        x = FI.prep(edited(V, (y0, y1, x0, x1), e), st); h1 = F.leaky_relu(FI._in(f[0](x), *S[0], f[1]), .01); h2 = F.leaky_relu(FI._in(f[3](h1), *S[1], f[4]), .01)
        wt = torch.softmax(m.stem.attention_logits(h2).float(), 2)
    out = np.full((17, len(RELZ), len(REG)), np.nan); r0 = int(round(s))
    for j, dz in enumerate(RELZ):
        zl = r0 + dz
        if 0 <= zl < 17: out[:, j] = np.concatenate([wmeans(t[0, :, zl].float().numpy(), R) for t in (h1, h2, wt)])
    return out
SDB = (-1e9, -4, -2, 0, 2, 5, 8, 11); SDN = ['sd<=-4', '-4..-2', '-2..0', '0..2', '2..5', '5..8', '8..11']; LAYF = np.arange(-3, 9)
PNAMES = ['FULL'] + [f'L s{d:+d}' for d in LAYF] + ['B FINE', 'B MIDDLE', 'B COARSE'] + [f'R {n}' for n in SDN]; MG = 48
def stem_g(m, torch, x, S):
    import torch.nn.functional as F
    f = m.stem.features; h = F.leaky_relu(FI._in(f[3](F.leaky_relu(FI._in(f[0](x), *S[0], f[1]), .01)), *S[1], f[4]), .01); wt = torch.softmax(m.stem.attention_logits(h).float(), 2); return torch.cat([(h * wt).sum(2), h.amax(2)], 1)
def parts(m, torch, V, st, S, site_, k, s, evs):
    """part insertion (forward only): on the K box + 48 px crop (sides x 32, inside the window), f = mean over K of sigmoid(body(stem)), mode W statistics S.
    For each arm: f(BARE + part of the change) - f(BARE) for the parts PNAMES: the whole change; each layer s-3..s+8; each band of the change (FINE x - G1.2 x, MIDDLE G1.2 - G3.31, COARSE G3.31);
    each sd bin (sd = dout - din from K). The stem (local, +-2 px) is recomputed only around the part's support (bbox + 4 px, inner + 2 px kept), as yard_cause.map_W. -> (arms, parts)"""
    Hh = V.shape[1]; sy = -(-(k.shape[0] + 2 * MG) // 32) * 32; sx = -(-(k.shape[1] + 2 * MG) // 32) * 32; (sy <= Hh and sx <= Hh) or stop('crop larger than the window')
    y0 = int(np.clip(site_[0] - (sy - k.shape[0]) // 2, 0, Hh - sy)); x0 = int(np.clip(site_[1] - (sx - k.shape[1]) // 2, 0, Hh - sx)); y1, x1 = y0 + sy, x0 + sx
    Kb = np.zeros((sy, sx), bool); ky, kx = np.nonzero(k); Kb[ky + site_[0] - y0, kx + site_[1] - x0] = True; Kt = torch.from_numpy(Kb)
    din = cv2.distanceTransform(np.pad(Kb, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; sd = cv2.distanceTransform((~Kb).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) - din
    X0 = edited(V, (y0, y1, x0, x1), None); r0 = int(round(s)); nrm = lambda X: ((torch.from_numpy(np.ascontiguousarray(X, np.float32)) - st[0]) / st[1])[None, None]
    out = np.full((len(evs), len(PNAMES)), np.nan)
    with torch.no_grad():
        g0 = stem_g(m, torch, nrm(X0), S); f0 = float(torch.sigmoid(m.body(g0))[0][Kt].mean()); G_ = []
        for e in evs:
            if e is None: G_.append(None); continue
            Dl = edited(V, (y0, y1, x0, x1), e) - X0; b1 = np.stack([cv2.GaussianBlur(x, (0, 0), 1.2) for x in Dl]); b2 = np.stack([cv2.GaussianBlur(x, (0, 0), 3.31) for x in Dl])
            P_ = [Dl] + [Dl * (np.arange(17) == r0 + d)[:, None, None] for d in LAYF] + [Dl - b1, b1 - b2, b2] + [Dl * ((sd > lo) & (sd <= hi))[None] for lo, hi in zip(SDB[:-1], SDB[1:])]
            gl = []
            for Dp in P_:
                nz = np.abs(Dp).max(0) > 1e-4
                if not nz.any(): gl.append(g0); continue
                yy, xx = np.nonzero(nz); a0, a1, c0, c1 = max(0, yy.min() - 4), min(sy, yy.max() + 5), max(0, xx.min() - 4), min(sx, xx.max() + 5)
                o = stem_g(m, torch, nrm((X0 + Dp)[:, a0:a1, c0:c1]), S); g = g0.clone(); ia, ib = (0 if a0 == 0 else 2), (a1 - a0 if a1 == sy else a1 - a0 - 2); ja, jb = (0 if c0 == 0 else 2), (c1 - c0 if c1 == sx else c1 - c0 - 2)
                g[..., a0 + ia:a0 + ib, c0 + ja:c0 + jb] = o[..., ia:ib, ja:jb]; gl.append(g)
            G_.append(gl)
        for j, gl in enumerate(G_):
            if gl is None: continue
            for b in range(0, len(gl), 8):
                fb = torch.sigmoid(m.body(torch.cat(gl[b:b + 8], 0)))[:, Kt].mean(1).numpy(); out[j, b:b + len(fb)] = fb - f0
    return out
# ---------------------------------------------------------------- reader-free descriptors
def descr(X, Kb, s):
    """X (17, h, w) float, Kb K on the same frame -> 18 descriptors (names DNAMES)"""
    R = regions_box(Kb); r0 = int(round(s)); zs = [r0 + d for d in RELZ]; lm = lambda zl, rg: float(X[zl][R[rg]].mean()) if 0 <= zl < 17 else np.nan
    bright = [np.log(lm(zl, 'CORE') / lm(zl, 'RING')) if 0 <= zl < 17 else np.nan for zl in zs]
    b1 = np.stack([cv2.GaussianBlur(x, (0, 0), 1.2) for x in X]); b2 = np.stack([cv2.GaussianBlur(x, (0, 0), 3.31) for x in X]); fi, mi = X - b1, b1 - b2
    lr = lambda B_, rg: np.mean([np.sqrt((B_[zl][R[rg]] ** 2).mean()) for zl in (r0 + 1, r0 + 2) if 0 <= zl < 17])
    fine, mid = np.log(lr(fi, 'CORE') / lr(fi, 'RING')), np.log(lr(mi, 'CORE') / lr(mi, 'RING'))
    ink = [zl for zl in (r0 + 1, r0 + 2, r0 + 3) if 0 <= zl < 17]; ed = lambda rg: float(np.mean([np.log(lm(zl, rg) / lm(zl, 'RING')) for zl in ink]))
    din = cv2.distanceTransform(np.pad(Kb, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]; ridge = Kb & (din >= cv2.dilate(din, np.ones((3, 3), np.uint8)) - 1e-6)
    width = float(2 * din[ridge].mean()) if ridge.any() else np.nan
    bv = np.array(bright); jj = int(np.nanargmax(bv)) if np.isfinite(bv).any() else 0
    pk = float(RELZ[jj] + (.5 * (bv[jj - 1] - bv[jj + 1]) / (bv[jj - 1] - 2 * bv[jj] + bv[jj + 1]) if 0 < jj < len(bv) - 1 and np.isfinite(bv[jj - 1:jj + 2]).all() and abs(bv[jj - 1] - 2 * bv[jj] + bv[jj + 1]) > 1e-9 else 0.))
    exc = np.mean([X[zl] for zl in ink], 0); rm = exc[R['RING']].mean(); ce = exc[R['CORE']].mean() - rm; near = R['CORE'] | R['EDGE'] | R['SPILL']
    extent = float(((exc - rm) > .5 * ce)[near].sum() / max(Kb.sum(), 1)) if ce > 0 else np.nan
    return np.array(bright + [fine, mid, ed('EDGE'), ed('SPILL'), width, extent, pk, float(np.nanmax(bv))])
DNAMES = [f'BRIGHT s{d:+d}' for d in RELZ] + ['FINE s+1..2', 'MIDDLE s+1..2', 'EDGE 0-2 s+1..3', 'SPILL 2-8 s+1..3', 'WIDTH', 'EXTENT', 'PEAK DEPTH', 'PEAK HEIGHT']
def descr_at(V, site_, k, s, e):
    Hh = V.shape[1]; M_ = RING_PX + 4; y0, x0 = max(0, site_[0] - M_), max(0, site_[1] - M_); y1, x1 = min(Hh, site_[0] + k.shape[0] + M_), min(Hh, site_[1] + k.shape[1] + M_)
    Kb = np.zeros((y1 - y0, x1 - x0), bool); ky, kx = np.nonzero(k); Kb[ky + site_[0] - y0, kx + site_[1] - x0] = True; return descr(edited(V, (y0, y1, x0, x1), e), Kb, s)
# ---------------------------------------------------------------- one reader
def per_reader(px, torch, P, m, nm, z, K, zi, todo, do_ig, tm=None):
    n = len(zi['ix']); nv = len(VERS); nu2 = sum(c for _, c in UNITS2)
    SC = np.full((nv, n), np.nan); A2 = np.full((nv, n, nu2, len(REG)), np.nan, np.float32); A3 = np.full((nv, n, 17, len(RELZ), len(REG)), np.nan, np.float32)
    PA = np.full((len(IGV), n, len(PNAMES)), np.nan); DS = np.full((nv, n, len(DNAMES)), np.nan); hk = Hooks(m); ix = zi['ix']
    for w in sorted(set(int(z['w'][ix[i]]) for i in todo)):
        V, st, S, G, sb = H.wstate(px, torch, P, m, nm, w, PH.cache_file)
        for i in [i for i in todo if int(z['w'][ix[i]]) == w]:
            t0 = time.time(); q = ix[i]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i]); p2 = near2(V, z, K, q, p)
            ev = dict(BARE=None, MOVED=paste(V, own, p, k), PLACM=paste(V, p2, p, k) if p2 is not None else None) | paint_fs_fm(V, p, k, s); ev['FE'] = paint_fe(V, p, k, s)
            if 'MX' in VERS: ev['MX'] = paint_mx(V, p, k, s)
            for j, v in enumerate(VERS):
                if v == 'OWN':
                    if not zi['rok'][i]: continue
                    SC[j, i], A2[j, i] = acts2(px, m, hk, V, st, S, G, sb, own, k, None); A3[j, i] = acts3(m, torch, V, st, S, own, k, s, None); DS[j, i] = descr_at(V, own, k, s, None); continue
                if v != 'BARE' and ev[v] is None: continue
                SC[j, i], A2[j, i] = acts2(px, m, hk, V, st, S, G, sb, p, k, ev[v]); A3[j, i] = acts3(m, torch, V, st, S, p, k, s, ev[v]); DS[j, i] = descr_at(V, p, k, s, ev[v])
            if do_ig: PA[:, i] = parts(m, torch, V, st, S, p, k, s, [ev[v] for v in IGV])
            tm is not None and tm.append(time.time() - t0)
        del G
    return dict(SC=SC, A2=A2, A3=A3, PA=PA, DS=DS)
def setup(rd):
    px, torch, P, nms, load_ = H.setup(rd); torch.set_num_threads(int(TH)); return px, torch, P, nms, load_
def readers_env(): return [n for n in H.ALL8 if n.split('__')[-1][1:] in os.environ['RE_READERS'].split(',')]
def smoke(a):
    """timing only on N hosts with reader s131 (no score or activation printed)"""
    H.pins(); z, K, zi, place, half = load(); o = order(zi, place); n = int(os.environ.get('RE_SMOKE', '4')); px, torch, P, nms, load_ = setup([H.CELLS[0][0]]); m = load_(nms[0]); tm = []
    t = time.time(); R = per_reader(px, torch, P, m, nms[0], z, K, zi, o[:n], True, tm)
    fin = {k_: int(np.isfinite(v).sum()) for k_, v in R.items()}
    print(f'smoke: {n} hosts, versions {VERS}; seconds per host (with IG) {np.round(tm, 1).tolist()}; total {time.time() - t:.0f} s incl. window prep; finite counts {fin}; peak {YC.foot()}', flush=True)
def check(a):
    """reader-free paint checks on the first N hosts of the order (no reader, no score): FS / FM / FE per-layer added totals (before 8 bit), FE support and outside-K share, PLACM / MOVED availability"""
    H.pins(); z, K, zi, place, half = load(); o = order(zi, place); n = int(os.environ.get('RE_CHECK', '40')); P = cg5.Pack(E.PACK, 0, 'train'); A = a8(); worst, out_k, nopl, nomv, lay, lvl, lfe, nedge = 0., [], 0, 0, set(), [], [], 0
    for i in o[:n]:
        q = zi['ix'][i]; V = P.sv[int(z['w'][q])]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i]); p2 = near2(V, z, K, q, p)
        nopl += p2 is None; nomv += paste(V, own, p, k) is None; (y0, y1, x0, x1), Kc, Wq = T.canvas(p, k, V.shape[1]); B = np.asarray(V[:, y0:y1, x0:x1]).astype(np.float64); m_ = mask_m(Kc); Ef = np.zeros(B.shape); Ef[0][m_] = A.KREF_H
        if paint_fs_fm(V, p, k, s)['FS'] is None or paint_fe(V, p, k, s) is None: nedge += 1; continue
        Ds, Dm = A.fs(B, Ef, m_, int(round(s))), A.fm(B, Ef, m_, int(round(s))); lvl.append([float(np.log((B[zl][Kc] + Dm[zl][Kc]).mean() / B[zl][Kc].mean())) for zl in (int(round(s)) + 1, int(round(s)) + 2)]); lay |= {int(zl) - int(round(s)) for zl in np.nonzero(np.abs(Ds).reshape(17, -1).max(1) > 0)[0]}
        worst = max(worst, float(np.abs(Ds.reshape(17, -1).sum(1) - Dm.reshape(17, -1).sum(1)).max()))
        e = paint_fe(V, p, k, s); wy, wx, val = e; ch = (val.astype(float) - np.asarray(V[:, wy, wx], float)).sum(0); inK = Kc[wy - y0, wx - x0]; out_k.append(float(ch[~inK].sum() / max(ch.sum(), 1e-9))); add = np.zeros(B.shape); add[:, wy - y0, wx - x0] = val - np.asarray(V[:, wy, wx], float)
        lfe.append([float(np.log((B[zl][Kc] + add[zl][Kc]).mean() / B[zl][Kc].mean())) for zl in (int(round(s)) + 1, int(round(s)) + 2)])
    print(f'CHECK on {n} hosts: FS painted layers (rel. round(s)) {sorted(lay)}; |FS - FM| per-layer total, largest {worst:.2e}; FE share of added grey outside K: mean {np.mean(out_k):.3f} (min {np.min(out_k):.3f}, max {np.max(out_k):.3f}); '
          f'FM log level on K at s+1 / s+2 (pre-8-bit) {np.mean(lvl, 0).round(3).tolist()}, FE (rendered) {np.mean(lfe, 0).round(3).tolist()}; no NEAR 2 (PLACM missing) {nopl}; MOVED paste refused {nomv}; paint arms skipped (m or FE support meets the canvas edge) {nedge}; peak {YC.foot()}', flush=True)
def checked():
    me = md5(os.path.abspath(__file__)); os.path.exists(CHECKED) and me in open(CHECKED).read() or stop(f'CHECKED_EXT2_READEREYE.txt does not name this code {me}'); return me
def run(a):
    me = checked(); H.pins(); z, K, zi, place, half = load(); o = order(zi, place); tag = os.environ.get('RE_TAG', 'RE'); nl = int(os.environ.get('RE_LETTERS', '0')) or len(o); todo = o[:nl]
    igr = set(os.environ.get('RE_IG_READERS', '').split(',')); px, torch, P, nms, load_ = setup(readers_env()); PH.windows(P); T2_ = H.T2; T2_.no_h1([P.names[int(z['w'][zi['ix'][i]])] for i in todo]); os.makedirs(OUT, exist_ok=True)          # bar (1): no window in 1A / 1B training, LIST_ea1, V2 TEST, reserve
    print(f'readereye {me}: tag {tag}, {len(todo)} hosts, readers {nms}, IG on {sorted(igr)}, versions {VERS}', flush=True)
    for nm in nms:
        f = f'{OUT}/{tag}__{nm}.npz'
        if os.path.exists(f): print('done already', nm, flush=True); continue
        t = time.time(); R = per_reader(px, torch, P, load_(nm), nm, z, K, zi, todo, nm.split('__')[-1][1:] in igr)
        np.savez(f + '.tmp.npz', **R, todo=todo, vers=np.array(VERS), igv=np.array(IGV), meta=json.dumps(dict(reader=nm, code=me, items=ITEMS_MD5, sec=time.time() - t, foot=YC.foot(), dn=DNAMES, pn=PNAMES)))
        os.replace(f + '.tmp.npz', f); print(f'SAVED {nm}: {time.time() - t:.0f} s, peak {YC.foot()} (nothing printed)', flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['check', 'smoke', 'run']); a = p.parse_args(); dict(check=check, smoke=smoke, run=run)[a.cmd](a)
