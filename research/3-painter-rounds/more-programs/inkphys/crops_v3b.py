"""lab inkphys crops.py: same-code crops of REAL faint P4A letters and PAINTED letters (lab diverse's painter, side B = cell DVB4, whose hosts are P4A windows (checked per view against PLACES_P4.tsv); read-only import), for the fake-vs-real test.
Crop = 17 x 96 x 96 uint8 SV around the outline's centroid + the outline mask K (96 x 96) + the frame s (painter s4 for paint; for real: the same E4-like rule is not available, so s = -1 and
features are frame-free or use the crop's own surface map). the test rules: Paris4 side = P4A only.
  real:   P4A windows (PLACES_P4.tsv half P4A), components of closing(t >= 128) & (t >= 128) (cg5 L75), >= 100 px on papyrus, faint = median t < 208 (stratum_cuts_teacher), < 1 % empty CT,
          K inside the window with a 48 px margin. All such letters (no NEAR rule).
  paint:  dv_measure.Painter('B', DIALS)  [side A = mirror cell with P4B hosts: refused] ; pairs k in [K0, K1), i in {0, 1}, both views; rendered view = e['ua'] / e['ub'] (asserted: differs from host B only on the paint support).
bare = pixels usable as local background: real (t < 64) & papyrus; paint: > 3 px from both painted letters of the pair (diff.py also drops pixels with no surface).
other = other ink dilated 3 px (real: every other teacher component; paint: the pair's ink outside the own component); valid = inside the source tile.
"""
import os, sys, json, csv, hashlib
import numpy as np
C = 48; P4 = 'DISK/paris4_places/build/pack'; PLACES = 'LABS/p4build/PLACES_P4.tsv'
md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
def own_comp(K):
    import cv2
    nc, cc, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8)
    return cc == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))) if nc > 2 else K.astype(bool)

def crop(v, K, cy, cx):
    L, H, W = v.shape; out = np.zeros((L, 2 * C, 2 * C), np.uint8); ko = np.zeros((2 * C, 2 * C), bool)
    y0, x0 = cy - C, cx - C; sy0, sx0 = max(y0, 0), max(x0, 0); sy1, sx1 = min(y0 + 2 * C, H), min(x0 + 2 * C, W)
    out[:, sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = v[:, sy0:sy1, sx0:sx1]; ko[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = K[sy0:sy1, sx0:sx1]; return out, ko

def real(outp, strong=False):
    from scipy import ndimage as ndi
    st = json.load(open(f'{P4}/STORES.json'))['stores']; sv = np.load(f'{P4}/sv_0.npy', mmap_mode='r'); T = np.load(f'{P4}/t_0.npy', mmap_mode='r'); PP = np.load(f'{P4}/pap_0.npy', mmap_mode='r')
    wins = sorted({r['win'] for r in csv.DictReader(open(PLACES), delimiter='\t') if r['half'] == 'P4A'})
    X, Kc, meta, BR, OT, VA = [], [], [], [], [], []
    for wn in wins:
        i = st[wn][1]; v = np.asarray(sv[i]); t = np.asarray(T[i]); pap = np.unpackbits(np.asarray(PP[i]), axis=-1).astype(bool)[:, :t.shape[1]]
        ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink); vz = (v == 0).mean(0)
        for c in range(1, n + 1):
            K = (lab == c) & pap
            if K.sum() < 100: continue
            if (np.median(t[lab == c]) >= 208) != strong: continue      # faint (default) or strong (median t >= 208: measurement positive control)
            if vz[K].mean() >= .01: continue
            ys, xs = np.nonzero(K)
            if ys.min() < C or xs.min() < C or ys.max() >= t.shape[0] - C or xs.max() >= t.shape[1] - C or np.ptp(ys) > 2 * C - 8 or np.ptp(xs) > 2 * C - 8: continue
            cy, cx = int(round(ys.mean())), int(round(xs.mean())); a, k = crop(v, K, cy, cx)
            _, bb = crop(v[:1], (t < 64) & pap, cy, cx); _, oo = crop(v[:1], ndi.binary_dilation((lab > 0) & (lab != c), iterations=3), cy, cx); _, vv = crop(v[:1], np.ones(t.shape, bool), cy, cx)
            X.append(a); Kc.append(k); BR.append(bb); OT.append(oo); VA.append(vv); meta.append((wn, cy, cx, int(K.sum())))
    np.savez_compressed(outp, X=np.stack(X), K=np.stack(Kc), bare=np.stack(BR), other=np.stack(OT), valid=np.stack(VA), s=np.full(len(X), -1), win=np.array([m[0] for m in meta]), yx=np.array([m[1:3] for m in meta]), area=np.array([m[3] for m in meta]))
    print('real', len(X), 'letters from', len(wins), 'P4A windows ->', outp, md5f(outp))

def paint(dials, outp, k0, k1, side='B'):
    HALF = {r['win']: r['half'] for r in csv.DictReader(open(PLACES), delimiter='\t')}; need = {'B': 'P4A'}[side]          # the test rules: P4A only. Side B (cell DVB4) paints on P4A hosts; side A (mirror) paints on P4B hosts and is refused
    sys.path.insert(0, 'LABS/diverse_v3/v3b')
    _a = sys.argv; sys.argv = [sys.argv[0]]; import dv_measure as DM; sys.argv = _a
    P = DM.Painter(side, dials); P.set('D')
    from scipy import ndimage as ndi
    X, Kc, S, H, OFFK, BR, OT, VA = [], [], [], [], [], [], [], []; nskip = 0; nbad = 0
    for k in range(k0, k1):
        for i in (0, 1):
            e = P.pair(k, i)
            if HALF.get(str(e['w'])) != need: nskip += 1; continue          # host not a listed P4A window: never cropped
            B = np.asarray(e['B']); bare = ~ndi.binary_dilation(np.asarray(e['ea'], bool) | np.asarray(e['eb'], bool), iterations=3)
            for K, u, s_ in ((e['Ka'], e['ua'], e['s']), (e['Kb'], e['ub'], e['sb'])):
                K = np.asarray(K, bool); u = np.asarray(u)
                if not K.any() or s_ is None: continue
                ys, xs = np.nonzero(K)
                if np.ptp(ys) > 2 * C - 8 or np.ptp(xs) > 2 * C - 8: continue
                a, kk = crop(u.astype(np.uint8), K, int(round(ys.mean())), int(round(xs.mean())))
                far = ~ndi.binary_dilation(K, iterations=14); OFFK.append(float(np.abs(u.astype(np.float32) - B.astype(np.float32))[:, far].mean()) if u.shape == B.shape else -1.0)
                cy_, cx_ = int(round(ys.mean())), int(round(xs.mean())); oc = own_comp(K); _, bb = crop(u[:1].astype(np.uint8), bare, cy_, cx_); BR.append(bb)
                _, oo = crop(u[:1].astype(np.uint8), ndi.binary_dilation((np.asarray(e['ea'], bool) | np.asarray(e['eb'], bool) | K) & ~oc, iterations=3), cy_, cx_); OT.append(oo)
                _, vv = crop(u[:1].astype(np.uint8), np.ones(K.shape, bool), cy_, cx_); VA.append(vv)
                X.append(a); Kc.append(kk); S.append(int(s_)); H.append(str(e['w']))
        if k % 50 == 0: print('k', k, len(X), flush=True)
    np.savez_compressed(outp, X=np.stack(X), K=np.stack(Kc), bare=np.stack(BR), other=np.stack(OT), valid=np.stack(VA), n_skipped_not_P4A=nskip, s=np.array(S), host=np.array(H), offk=np.array(OFFK), side=side, dv_md5=md5f('LABS/diverse_v3/v3b/dv.py'), dials_md5=md5f(dials))
    print('skipped (host not P4A):', nskip, flush=True); print('paint', len(X), 'views ->', outp, md5f(outp), 'dv.py', md5f('LABS/diverse_v3/v3b/dv.py'))

if __name__ == '__main__':
    if sys.argv[1] == 'real': real(sys.argv[2])
    elif sys.argv[1] == 'realstrong': real(sys.argv[2], strong=True)
    else: paint(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else 'B')
