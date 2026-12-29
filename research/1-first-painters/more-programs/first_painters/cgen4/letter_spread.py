"""Spread of REAL teacher letters in v5's own TRAIN windows (D1 windows in folds draft FOLDS_v5_DRAFT_D1; fresh TRAIN windows of 04d3afa8 only for the label-sharpness check). No TEST, DEV, T16, proxy result or judge. CPU.
Per letter (component t >= 128, >= 400 px, not cut by the window edge): size = max bbox side; width = 2 x median distance-to-edge on the skeleton (local maxima of that distance); along = p90 / p10 of that width along the skeleton; tlev = p10 of t on the skeleton;
slant = direction of the dominant near-vertical stroke (structure tensor, |angle| <= 45 deg from vertical). Then: what a Lanczos warp does to papyrus texture, and how sharp the fresh windows' labels are."""
import sys, os, json, glob; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2, cg4; from scipy import ndimage as ndi
S = os.path.dirname(os.path.dirname(H)); J = json.load(open(f'{S}/data/cgen4/folds_v5/FOLDS_v5_DRAFT_D1_FRESH.json')); I = J['window_info']; R = []; CP = json.load(open(f'{S}/data/SURFCOMP_240.json')); tex = []; GR = {'D1': [], 'fresh': []}; rng = np.random.default_rng(1)
def sharp(t): g = np.hypot(*np.gradient(t.astype(float))); e = (t >= 96) & (t < 160); return float(np.median(g[e])) if e.sum() > 500 else None
for w, v in I.items():
    if v['src'] != 'D1': continue
    d = f'{S}/data/d1merged2/{w}'; t = np.load(f'{d}/truth.npy'); q = sharp(t); GR['D1'].append((v['sample'], q)) if q else None; ink = t >= 128; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
    for c, sl in enumerate(ndi.find_objects(lab), 1):
        if min(sl[0].start, sl[1].start) == 0 or max(sl[0].stop, sl[1].stop) == 1024: continue
        K = np.pad(lab[sl] == c, 2)
        if K.sum() < 400: continue
        D = ndi.distance_transform_edt(K); sk = K & (D >= ndi.maximum_filter(D, 3) - .01); wd = 2 * D[sk]
        if sk.sum() < 15: continue
        T = np.pad(t[sl], 2); b = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.5); gy, gx = np.gradient(b); mg = np.hypot(gx, gy); an = np.degrees(np.arctan2(gy, gx)); an = (an + 90) % 180 - 90; k = (mg > .05) & (np.abs(an) <= 45); sla = float(np.average(an[k], weights=mg[k])) if k.sum() > 30 else np.nan
        R.append((cg4.strat(float(np.median(t[sl][lab[sl] == c]))), CP[w], max(K.shape) - 4, float(np.median(wd)), float(np.percentile(wd, 90) / max(np.percentile(wd, 10), 1)), float(np.percentile(T[sk], 10)), sla))
    if len(tex) < 60:                                                                         # 160 px blank-ish crop, warp vs no warp
        x = np.load(f'{d}/sv.npy', mmap_mode='r'); y0, x0 = rng.integers(100, 760, 2)
        if (t[y0:y0 + 160, x0:x0 + 160] >= 64).mean() < .02 and np.load(f'{d}/pap.npy', mmap_mode='r')[y0 - 20:y0 + 180, x0 - 20:x0 + 180].all():
            a = np.array(x[12:16, y0 - 20:y0 + 180, x0 - 20:x0 + 180], np.float32); th = np.radians(5); M = cv2.getRotationMatrix2D((100, 100), 5, 1.08); bd = lambda z: np.array([float(((cv2.GaussianBlur(z, (0, 0), p) - cv2.GaussianBlur(z, (0, 0), q))[30:-30, 30:-30] ** 2).mean()) for p, q in ((.5, 1), (1, 2), (2, 4))]); tex.append(np.mean([[bd(cv2.warpAffine(z, M, (200, 200), flags=fl)) / bd(z) for fl in (cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4)] for z in a], 0))
pc = lambda a: ' '.join(f'{x:7.2f}' for x in np.nanpercentile(a, [5, 10, 25, 50, 75, 90, 95])); st = np.array([r[0] for r in R]); cp = np.array([r[1] for r in R]); X = np.array([r[2:] for r in R], float); print('letters', len(R), {b: int((st == b).sum()) for b in cg4.BINS}, 'components', len(set(cp))); print(f"{'':30s}p5     p10     p25     p50     p75     p90     p95")
for b in cg4.BINS + ('all',):
    k = np.ones(len(st), bool) if b == 'all' else st == b
    for j, n in enumerate(('size px', 'width px', 'along-stroke p90/p10', 't on skeleton, p10', 'slant deg')): print(f'{b:7s}{n:22s}', pc(X[k, j]))
for j, n in ((0, 'size'), (1, 'width'), (4, 'slant')):                                          # spread of component medians vs within a component
    M = {c: np.nanmedian(X[cp == c, j]) for c in set(cp) if (cp == c).sum() >= 8}; k = np.isin(cp, list(M)); md = np.array([M[c] for c in cp[k]]); rel = X[k, j] - md if j == 4 else X[k, j] / md; print(f'{n}: component medians', pc(list(M.values())), '| letter vs own component', pc(rel))
for p in sorted(glob.glob('LABS/TUNERS/data/proxy_win/fx_*/win.json')):
    n = os.path.basename(os.path.dirname(p))
    if n in I: q = sharp(np.load(os.path.dirname(p) + '/truth.npy')); GR['fresh'].append((I[n]['sample'], q)) if q else None
for s in ('PHerc0139', 'PHerc0814', 'PHerc0500P2'): print(s, 'label edge slope (grey per px at t ~ 128)', {k: (len(v := [q for a, q in GR[k] if a == s]), round(float(np.median(v)), 2) if v else None) for k in GR})
print('band power kept by a 5 deg + 8 % warp (.5-1, 1-2, 2-4 px): linear, cubic, lanczos', np.round(np.mean(tex, 0), 3).tolist(), 'crops', len(tex))
