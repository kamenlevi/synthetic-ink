"""lab purity feat4.py = feat.py v3 + addendum A2 statistics (H20 horizontal band |dy| <= 20; HO40 / HO20 bands laid along the window's own line direction).
v3 arrays are computed by the same code and must stay identical. Original v3 docstring:
lab purity feat.py (PREREG.md): per-letter and per-placement statistics for ONE cell's training half.

Per letter u (the painter lab's frozen-scorer units) and per placement of u's own outline in the same window:
  L = distance (px) to the nearest mid/strong letter pixel other than u's own; S = CT residual mean (pack layers 6-12) over the outline;
  R = argus3 k0 map mean over the outline (report-only, NaN without a map). 40 'loose' placements (papyrus, >= 7 px from teacher >= 128)
  and 40 'blank' placements (teacher <= 64, >= 8 px from teacher >= 64), seeded by (window, unit id, kind)."""
import os, sys, json, zlib, hashlib, pickle, time, argparse
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '2')
import numpy as np, cv2
cv2.setNumThreads(int(os.environ['OMP_NUM_THREADS']))
FS = 'LABS/first_painters/data'
REAL = dict(pack=f'{FS}/cgen5/pack', split=f'{FS}/proxy4/grounds/full255/SPLIT3.json', units=f'{FS}/proxy4/grounds/full255/units3_f{{}}.pkl', maps=f'{FS}/real_maps_pm')
MD5 = {'MANIFEST_V5.json': 'd5f670278f7ac87e060b37027d1c19a0', 'STORES.json': 'c6613df7b9be73e4a0276c49d6ffdb81', 'sv_0.npy': '88f04908eaaa14323f741f89f38104bd', 'sv_1.npy': 'c33b30d1e2faead62525b17417930e0e',
       't_0.npy': '81cf1217a8b43b5f8cea85fc4681fe73', 't_1.npy': 'a466e999e79466abee78cc5701eda880', 'pap_0.npy': '4c183adac125e1f172a1d28a92cfa95c', 'pap_1.npy': '26d420bd073e6b6ad71e210952caa1d4',
       'SPLIT3.json': '9a50c243ad3e181ed336c78768dbcb63', 'units3_f0.pkl': '1b803e8536d7252e978987b040d5c9da', 'units3_f1.pkl': '76974e4e36f05be6dfaf18cc4b4542b8', 'MD5LIST.json': '06916448b9d7ea9a2aa0b11dd716d79d'}
BAND = (40, 400)   # addendum A1: same-line box |dy| <= 40, |dx| <= 400
CAN = 1600; NAMES = ('L', 'S', 'R', 'H', 'HO40', 'HO20', 'H20')   # addendum A2
TH = np.deg2rad(np.arange(0, 180, 5)); LAGS = np.arange(100, 301, 10)
CELLS_OK = ('0B', '1A', '1B'); SCROLLS = ('PHerc0139', 'PHerc0814'); CUTS = (208.0, 226.0); HW = 1024; MARGIN = 72; K = 40; LAY = slice(6, 13); BIG = 4096.0
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def strips(q):
    """a3data.strips: the 128-px strips listed in the window's 'mask' are not papyrus"""
    m = np.zeros((HW, HW), bool)
    for s in q['mask']: m[slice(None, 128) if 'N' in s else slice(-128, None) if 'S' in s else slice(None), slice(None, 128) if 'W' in s else slice(-128, None) if 'E' in s else slice(None)] = True
    return m
def dist_to(mask):
    """L2 distance of every pixel to the nearest True pixel of mask (BIG if none)"""
    if not mask.any(): return np.full(mask.shape, BIG, np.float32)
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def shift(p, dy, dx):
    """unitscore.shift"""
    q = np.full_like(p, np.nan); H, W = p.shape
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    q[yd, xd] = p[ys, xs]; return q
def theta_of(ms):
    """A2: direction (rad, from +x toward +y) of slowest decay of the mask's autocorrelation at lags 100-300 px over 36 directions (explore_orient.py); 0 if < 2000 px"""
    if ms.sum() < 2000: return 0.0
    f = np.fft.rfft2(ms - ms.mean(), s=(2 * HW, 2 * HW)); ac = np.fft.irfft2(np.abs(f) ** 2); ac /= ac[0, 0]
    prof = [ac[np.rint(LAGS * np.sin(t)).astype(int) % (2 * HW), np.rint(LAGS * np.cos(t)).astype(int) % (2 * HW)].mean() for t in TH]
    return float(TH[int(np.argmax(prof))])
def rot_maps(theta):
    """A2: canvas (row v, col u) samples the window at centre + u (cos, sin) + v (-sin, cos): the line direction becomes the canvas x axis"""
    c, s = np.cos(theta), np.sin(theta); u, v = np.meshgrid(np.arange(CAN) - CAN / 2, np.arange(CAN) - CAN / 2)
    return (HW / 2 + u * c - v * s).astype(np.float32), (HW / 2 + u * s + v * c).astype(np.float32)
def to_canvas(yy, xx, theta):
    c, s = np.cos(theta), np.sin(theta); dx, dy = xx - HW / 2, yy - HW / 2
    return np.rint(-dx * s + dy * c + CAN / 2).astype(int), np.rint(dx * c + dy * s + CAN / 2).astype(int)
def nc_background(img, w):
    """normalised convolution of img over weights w: sigma 12; sigma 48 / 96 (at 1/4 resolution) where support is low; NaN where none"""
    img = img.astype(np.float32); w = w.astype(np.float32); bl = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    n12, d12 = bl(img * w, 12), bl(w, 12)
    small = lambda a: cv2.resize(a, (HW // 4, HW // 4), interpolation=cv2.INTER_AREA); big = lambda a: cv2.resize(a, (HW, HW), interpolation=cv2.INTER_LINEAR)
    iw, ww = small(img * w), small(w)
    n48, d48 = big(bl(iw, 12)), big(bl(ww, 12)); n96, d96 = big(bl(iw, 24)), big(bl(ww, 24))
    with np.errstate(all='ignore'):
        B = np.where(d12 >= .05, n12 / d12, np.where(d48 >= .02, n48 / d48, np.where(d96 >= .005, n96 / d96, np.nan)))
    return B.astype(np.float32)
def place(rng, ry, rx, allowed, k, sub, tries=6000, batch=512):
    """up to k top-left offsets (oy, ox) where every outline pixel lands on allowed; outline = (ry, rx) relative to its bbox"""
    h, w = int(ry.max()) + 1, int(rx.max()) + 1; out = []; n = 0
    if h >= HW or w >= HW: return np.zeros((0, 2), int)
    while len(out) < k and n < tries:
        oy = rng.integers(0, HW - h + 1, batch); ox = rng.integers(0, HW - w + 1, batch); n += batch
        ok = allowed[oy[:, None] + ry[sub][None], ox[:, None] + rx[sub][None]].all(1)
        for j in np.flatnonzero(ok):
            if allowed[oy[j] + ry, ox[j] + rx].all(): out.append((oy[j], ox[j]))
            if len(out) == k: break
    return np.array(out, int).reshape(-1, 2)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cell'); ap.add_argument('out'); ap.add_argument('--limit', type=int, default=0)
    for k, v in REAL.items(): ap.add_argument('--' + k, default=v)
    ap.add_argument('--nocheck', action='store_true'); ap.add_argument('--outline', default='interior', choices=['interior', 'ridge']); ap.add_argument('--cells_ok', default=','.join(CELLS_OK)); a = ap.parse_args()
    assert a.cell in a.cells_ok.split(','), 'REFUSED: not a training cell of the design (0B, 1A, 1B)'
    T0 = time.time(); fold = int(a.cell[0]); upath = a.units.format(fold)
    files = {f'{a.pack}/{n}': n for n in ('MANIFEST_V5.json', 'STORES.json', f'sv_{fold}.npy', f't_{fold}.npy', f'pap_{fold}.npy')}; files[a.split] = 'SPLIT3.json'; files[upath] = os.path.basename(upath); files[f'{a.maps}/MD5LIST.json'] = 'MD5LIST.json'
    got = {}
    for p, n in files.items():
        if not os.path.exists(p): got[n] = None; continue
        if not a.nocheck: m = md5f(p); assert m == MD5[n], f'REFUSED: {p} md5 {m} != {MD5[n]}'; got[n] = m
    for p in files: assert 'LIST_ea1' not in p and 'sel' not in os.path.basename(p).lower() and '_i' not in os.path.basename(p), 'REFUSED: LIST_ea1 / inner file'
    M = json.load(open(f'{a.pack}/MANIFEST_V5.json')); Q = {q['win']: q for q in M['windows']}; ST = json.load(open(f'{a.pack}/STORES.json'))['stores']; SP = json.load(open(a.split))
    wins = [w for w in SP['cells'][a.cell]['train'] if Q[w]['sample'] in SCROLLS]
    for w in wins: assert Q[w]['fold'] == fold and Q[w]['part'] == 'train' and ST[w][0] == str(fold), f'{w}: not a fold-{fold} train window of store {fold}'
    if a.limit: wins = wins[:a.limit]
    # pickle = the painter lab's own units file, md5-pinned above (MD5[units3_f*]) before this load; not an outside source
    U = pickle.load(open(upath, "rb")); assert set(U) == {q['win'] for q in M['windows'] if q['fold'] == fold and q['part'] == 'train'}, 'units: another window list'
    sv = np.load(f'{a.pack}/sv_{fold}.npy', mmap_mode='r'); tt = np.load(f'{a.pack}/t_{fold}.npy', mmap_mode='r'); pp = np.load(f'{a.pack}/pap_{fold}.npy', mmap_mode='r')
    ML = json.load(open(f'{a.maps}/MD5LIST.json'))['map_md5'] if os.path.exists(f'{a.maps}/MD5LIST.json') else {}
    comps = sorted({SP['comp'][w] for w in wins}); CI = {c: i for i, c in enumerate(comps)}
    R = {k: [] for k in ('win', 'scroll', 'comp', 'uid', 'tmed', 'bin', 'npx', 'nint', 'cy', 'cx', 'nl', 'nb') + NAMES}; P = {k: [] for k in [nm + kd for nm in NAMES for kd in ('l', 'b')]}; WI = []
    nan = np.full(K, np.nan, np.float32)
    for wi, w in enumerate(wins):
        t1 = time.time(); g, i = ST[w]; i = int(i); o = U[w]
        if o is None or o['n'] == 0: WI.append(dict(win=w, units=0, map=False)); continue
        t = np.asarray(tt[i]); pap = np.unpackbits(np.asarray(pp[i]), axis=-1).astype(bool) & ~strips(Q[w])
        inner = np.zeros((HW, HW), bool); inner[MARGIN:HW - MARGIN, MARGIN:HW - MARGIN] = True; M0 = pap & inner
        ii, iu, n = o['ii'].astype(np.int64), o['iu'].astype(np.int64), int(o['n']); tmed = np.asarray(o['tmed'], float); uid = np.asarray(o['uid'], np.int64)
        assert (t.ravel()[ii] >= 128).all() and M0.ravel()[ii].all(), f'{w}: units are not teacher >= 128 inside papyrus'
        d64 = dist_to(t >= 64); d128 = dist_to(t >= 128); near8 = d64 < 8
        blank = (t <= 64) & ~near8 & M0; loose = M0 & (d128 > 6)
        assert not loose.ravel()[ii].any()
        b = (tmed >= CUTS[0]).astype(int) + (tmed >= CUTS[1]).astype(int)
        ms = np.zeros(HW * HW, bool); ms[ii[b[iu] >= 1]] = True; ms = ms.reshape(HW, HW); DT = dist_to(ms)
        box = lambda m_: cv2.boxFilter(m_.astype(np.float32), -1, (2 * BAND[1] + 1, 2 * BAND[0] + 1), normalize=False, borderType=cv2.BORDER_CONSTANT); HM = box(ms)
        boxw = lambda m_, hh: cv2.boxFilter(m_.astype(np.float32), -1, (2 * BAND[1] + 1, 2 * hh + 1), normalize=False, borderType=cv2.BORDER_CONSTANT)
        theta = theta_of(ms.astype(float)); mpx, mpy = rot_maps(theta); rot = lambda m_: cv2.remap(m_.astype(np.uint8), mpx, mpy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        msr = rot(ms); HMO40, HMO20, HM20 = boxw(msr, 40), boxw(msr, 20), boxw(ms, 20)
        svm = np.asarray(sv[i, LAY], np.float32).mean(0); bgw = (t <= 64) & ~near8 & pap; Rm = svm - nc_background(svm, bgw)
        A = None
        if w in ML and os.path.exists(f'{a.maps}/{w}/p1_k+0.npy'):
            mp = f'{a.maps}/{w}/p1_k+0.npy'; assert a.nocheck or md5f(mp) == ML[w], f'{w}: map md5'
            A = shift(cv2.GaussianBlur(np.load(mp).astype(np.float32), (0, 0), 1.5), -8, -8)
        WI.append(dict(win=w, units=n, map=A is not None, blank_px=int(blank.sum()), loose_px=int(loose.sum()), ms_px=int(ms.sum()), theta_deg=round(float(np.rad2deg(theta)), 1)))
        order = np.argsort(iu, kind='stable'); ii, iu = ii[order], iu[order]; starts = np.searchsorted(iu, np.arange(n + 1))
        ri_, ru_ = o['ri'].astype(np.int64), o['ru'].astype(np.int64); assert (t.ravel()[ri_] >= 128).all() and M0.ravel()[ri_].all(); ordr = np.argsort(ru_, kind='stable'); ri_, ru_ = ri_[ordr], ru_[ordr]; rst = np.searchsorted(ru_, np.arange(n + 1))
        for u in range(n):
            pin = ii[starts[u]:starts[u + 1]]; yi, xi = pin // HW, pin % HW
            px_ = ri_[rst[u]:rst[u + 1]] if a.outline == 'ridge' else pin; ys, xs = px_ // HW, px_ % HW   # ridge = the stroke skeleton (unitscore ridge px); interior = the whole outline
            if b[u] >= 1:
                mx = ms.copy(); mx[yi, xi] = False; D = dist_to(mx); own = np.zeros((HW, HW), bool); own[yi, xi] = True; HX = HM - box(own)
                ownr = rot(own); XO40, XO20, X20 = HMO40 - boxw(ownr, 40), HMO20 - boxw(ownr, 20), HM20 - boxw(own, 20)
            else: D = DT; HX = HM; XO40, XO20, X20 = HMO40, HMO20, HM20
            def stat(yy, xx):
                rr, cc = to_canvas(yy, xx, theta)
                return (float(D[yy, xx].min()), float(np.nanmean(Rm[yy, xx])) if np.isfinite(Rm[yy, xx]).mean() >= .9 else np.nan, float(A[yy, xx].mean()) if A is not None and np.isfinite(A[yy, xx]).all() else np.nan, float(HX[yy, xx].mean()),
                        float(XO40[rr, cc].mean()), float(XO20[rr, cc].mean()), float(X20[yy, xx].mean()))
            L, S, Rv, Hv, HO4, HO2, H2 = stat(ys, xs)
            ry, rx = ys - ys.min(), xs - xs.min(); rs = np.random.default_rng([zlib.crc32(w.encode()), int(uid[u]) % (2 ** 32), 7]); sub = rs.choice(len(ry), min(32, len(ry)), replace=False)
            out = {}
            for kind, allowed in (('l', loose), ('b', blank)):
                rng = np.random.default_rng([zlib.crc32(w.encode()), int(uid[u]) % (2 ** 32), 0 if kind == 'l' else 1]); off = place(rng, ry, rx, allowed, K, sub)
                v = [stat(oy + ry, ox + rx) for oy, ox in off]; arr = np.array(v, np.float32).reshape(-1, len(NAMES))
                for j, nm in enumerate(NAMES): z = nan.copy(); z[:len(arr)] = arr[:, j]; out[nm + kind] = z
                out['n' + kind] = len(arr)
            row = dict(win=wi, scroll=SCROLLS.index(Q[w]['sample']), comp=CI[SP['comp'][w]], uid=int(uid[u]), tmed=float(tmed[u]), bin=int(b[u]), npx=len(px_), nint=len(pin), cy=float(ys.mean()), cx=float(xs.mean()), L=L, S=S, R=Rv, H=Hv, HO40=HO4, HO20=HO2, H20=H2, nl=out['nl'], nb=out['nb'])
            for k_ in R: R[k_].append(row[k_])
            for k_ in P: P[k_].append(out[k_])
        print(f'{w} units {n} map {A is not None} {time.time() - t1:.1f}s', flush=True)
    Z = {k: np.array(v) for k, v in R.items()}; Z.update({k: np.array(v, np.float32).reshape(-1, K) for k, v in P.items()})
    meta = dict(cell=a.cell, fold=fold, wins=[x['win'] for x in WI], winfo=WI, comps=comps, scrolls=SCROLLS, input_md5=got, code_md5=md5f(os.path.abspath(__file__)), K=K, layers=[6, 12], cuts=CUTS, outline=a.outline, band=BAND, a2=dict(names=NAMES, canvas=CAN, half_length=BAND[1], half_widths=(40, 20)), seconds=round(time.time() - T0, 1), limit=a.limit)
    np.savez_compressed(a.out + '.tmp.npz', meta=json.dumps(meta), **Z); os.replace(a.out + '.tmp.npz', a.out); print('WROTE', a.out, len(Z['L']), 'letters', f'{time.time() - T0:.0f}s')
if __name__ == '__main__': main()
