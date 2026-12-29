"""fit_pen3.py SIDE LO HI (fit_page.py 68a551c0 with only the pen part, steps of an eighth and 80 pages; the test page). Was: fit_page.py SIDE: line pitch, letter height and pen width of dial Pg for one side, in the judge's order (00:29:51): size first, then the pen. Teacher label maps and lab fine's outline maps only: no scan, no reader, no score; even places of the side's OWN training half (A: P4B, B: P4A).
(1) PITCH: each segment's own line pitch, lab labels' way (autocorrelation of the clear ink's row profile, peak at 250-850 px), windows of this half only; segments with >= 6 windows. The page's pitch is uniform between the smallest and the largest.
(2) HEIGHT: clear ink rows folded at the segment's pitch; width of the line band at half height, as a share of the pitch. The page height share (of the pitch) whose band has that width. The range is that point -10 % to +10 % (how much scribes differ: an ASSUMPTION).
(3) PEN: fit_pen.py's rule at that size. (2) is done once more with the fitted pen, then (3) again. Interval of (2): 200 redraws of the places."""
import sys, json, hashlib, importlib.util as iu; sys.path.insert(0, 'LABS/labels/code'); from base import Kit, windows, marks; import numpy as np, cv2; from scipy import ndimage as ndi; cv2.setNumThreads(1)
side = sys.argv[1]; half = dict(A='P4B', B='P4A')[side]; H = 'LABS/loop_r5'; s_ = iu.spec_from_file_location('gen', 'LABS/script0211/code/gen.py'); gen = iu.module_from_spec(s_); s_.loader.exec_module(gen)
MD = dict(A='d0402586bef988a17f5a7a7d2d04e06f', B='24afccd40bf7e388b7552b259fba6571'); fn = f'LABS/fine/big/FM_clear{side}.npz'; hashlib.md5(open(fn, 'rb').read()).hexdigest() == MD[side] or sys.exit('md5')
K = Kit(half); R = []
for w in windows(half):
    t, p = K.get(w); lab, M = marks(t, p); ids = [m['id'] for m in M if m['clear']]
    if ids: r = np.isin(lab, ids).mean(1); (r.max() >= .05) and R.append((w['seg'], w['place'], r))
def peak(rs):
    a = []
    for r in rs: q = ndi.gaussian_filter1d(r, 12); q = q - q.mean(); n = len(q); a.append(np.array([(q[:n - l] * q[l:]).sum() / (n - l) for l in range(250, 850)]) / q.var())
    return 250 + int(np.argmax(np.mean(a, 0)))
seg = {s: [r for g, _, r in R if g == s] for s in sorted({g for g, _, _ in R})}; PT = {s: peak(v) for s, v in seg.items() if len(v) >= 6}; ALLP = peak([r for *_, r in R]); PR = [min(PT.values()), max(PT.values())]; print(f'{side} ({half}): {len(R)} windows with clear ink; pitch by segment (windows): ' + ', '.join(f'{s[-6:]} {PT.get(s, "-")} ({len(v)})' for s, v in seg.items()) + f'; all {ALLP}; RANGE {PR}', flush=True)
NB = 60
def fold(r, P): y = np.arange(len(r)); A = np.c_[np.ones(len(y)), np.cos(2 * np.pi * y / P), np.sin(2 * np.pi * y / P)]; c = np.linalg.lstsq(A, r, rcond=None)[0]; ph = np.arctan2(c[2], c[1]) / (2 * np.pi) * P; b = (((y - ph + P / 2) % P) / P * NB).astype(int).clip(0, NB - 1); return np.bincount(b, r, NB), np.bincount(b, minlength=NB)
def band(F):
    p = sum(f[0] for f in F) / np.maximum(sum(f[1] for f in F), 1); p = ndi.uniform_filter1d(p, 3, mode='wrap'); q = np.sort(p); h = (q[:NB // 6].mean() + q[-NB // 10:].mean()) / 2; x = np.linspace(0, 1, 1201); return float((np.interp(x, (np.arange(NB) + .5) / NB, p, period=1) > h).mean())
FR = [fold(r, PT.get(g, ALLP)) for g, _, r in R]; u, gi = np.unique([p for _, p, _ in R], return_inverse=True); W0 = band(FR); g = np.random.default_rng(905); WB = [band([FR[i] for j in g.integers(0, len(u), len(u)) for i in np.flatnonzero(gi == j)]) for _ in range(200)]
C = 64; BX = np.zeros((128, 128), bool); BX[32:96, 32:96] = True; DB = np.arange(0, 60.5, .5); sdist = lambda k: cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5); hist = lambda sd: np.histogram(np.clip(-sd[sd <= 0], 0, 59.9), DB)[0].astype(float); cum = lambda h: 1 - np.cumsum(h) / h.sum()
def pg(i, q, f, spread):
    r = np.random.default_rng([908, i]); P = float(r.uniform(*PR)); S = gen.scribe(r, P); v = (S['h'] / P - .45) / .2; k = q * (1 + spread * (2 * v - 1)) * P / S['h']; S['h'] *= k; S['pen'] *= k; S['gap'] += (f - 1) * S['pen'] / S['h']; S['pen'] *= f; return gen.page(r, S, 1024)[0].astype(bool), P
def height(f): QS = np.array([.30, .35, .40, .45, .50]); b = np.maximum.accumulate([band([fold(m.mean(1), P) for m, P in (pg(i, q, f, .1) for i in range(40))]) for q in QS]); inv = lambda w: float(np.interp(w, b, QS)); print(f'{side} height, pen x {f:g}: pages\' band by height share {dict(zip(QS.tolist(), np.round(b, 3).tolist()))}; real {W0:.3f} [{np.percentile(WB, 2.5):.3f}, {np.percentile(WB, 97.5):.3f}] -> height {inv(W0):.3f} [{inv(np.percentile(WB, 2.5)):.3f}, {inv(np.percentile(WB, 97.5)):.3f}] of the pitch', flush=True); return round(inv(W0), 2)
RC = cum(sum(hist(q) for q in np.load(fn)['sd']))
SPR = .1; NPG = 80
def pen(q):
    o = {}; md = {}
    for f in (1.625, 1.75, 1.875, 2., 2.125):
        h = 0.; ww = []
        for i in range(NPG):
            lab, n = ndi.label(pg(i, q, f, SPR)[0]); rr = np.random.default_rng([909, i])
            for c in range(1, n + 1):
                m = lab == c; z = np.argwhere(m[C:-C + 1, C:-C + 1]) + C
                if m.sum() < 120 or not len(z): continue
                sd = sdist(m)
                for cy, cx in z[rr.permutation(len(z))[:6]]:
                    p = sd[cy - C:cy + C, cx - C:cx + C]
                    if ((p <= 0) & BX).sum() < 200 or ((p > 2) & BX).sum() < 200: continue
                    h = h + hist(p); ww.append(2 * -p.min()); break
        o[f] = float(np.abs(cum(h) - RC).max()); md[f] = float(np.median(ww))
    f = min(o, key=o.get); print(f'{side} pen at height {q:g}: largest gap by factor ' + ', '.join(f'{k:g}: {v:.3f}' for k, v in o.items()) + f' -> {f:g}; widest place median {md[f]:.0f} px', flush=True); return f
if len(sys.argv) > 2:          # height range given (the checker 00:39, accepted by the judge 00:40): only the pen is fitted, at that range
    lo, hi = float(sys.argv[2]), float(sys.argv[3]); q2 = (lo + hi) / 2; SPR = (hi - lo) / (hi + lo); f2 = pen(q2)
else: q = height(2.); f = pen(q); q2 = height(f) if f != 2. else q; f2 = pen(q2) if q2 != q else f; lo, hi = q2 * .9, q2 * 1.1
print(json.dumps({side: dict(side=side, train_half=half, pitch=PR, height=[round(lo, 3), round(hi, 3)], pen=f2, shift_px=0)}))
