"""Made-up shapes for testing warp5.py and gate_warp5.py: 1-3 random smooth strokes with a soft teacher-like edge (11 grey per px at t = 128). Not letters, not from a font, no real mask."""
import numpy as np, cv2; from scipy import ndimage as ndi; import cg5, warp5 as W
def shape(seed, unit='u0', lean=0., name=None):
    for t in range(200):
        r = np.random.default_rng([77, seed, t]); n = 300; m = np.zeros((n, n), np.uint8); w0 = r.uniform(12, 42); th = np.pi / 2 + lean + r.normal(0, .12); p = np.array([150., 150.])
        for s in range(int(r.integers(1, 4))):
            a = th if s == 0 else r.uniform(0, np.pi); L = r.uniform(60, 150); u = np.linspace(-.5, .5, 40); c = r.normal(0, .5); xy = p + np.c_[np.cos(a + c * u) * u, np.sin(a + c * u) * u] * L; ww = w0 * np.interp(u, np.linspace(-.5, .5, 5), np.exp(r.normal(0, .18, 5)))
            for (x, y), q in zip(np.c_[xy], ww): cv2.circle(m, (int(round(x * 16)), int(round(y * 16))), int(round(q * 8)), 1, -1, cv2.LINE_8, 4)
            p = xy[int(r.integers(5, 35))]
        m = m.astype(bool); z = cv2.GaussianBlur(r.standard_normal((n, n)).astype(np.float32), (0, 0), 9) * 2 * np.sqrt(np.pi) * 9; sd = ndi.gaussian_filter(np.where(m, ndi.distance_transform_edt(m) - .5, .5 - ndi.distance_transform_edt(~m)) + .6 * z, 1.2)
        lev = r.choice([185., 221., 243.], p=[.5, .3, .2]) + r.normal(0, 4) + 6 * cv2.GaussianBlur(r.standard_normal((n, n)).astype(np.float32), (0, 0), 14) * 2 * np.sqrt(np.pi) * 14; T = np.clip(np.where(sd > -14, np.minimum(128 + 11 * sd, lev), 0), 0, 255).astype(np.uint8); l, k = W.comps(T)
        if k != 1: continue
        K = l == 1; ys, xs = np.nonzero(K); sl = (slice(max(0, ys.min() - 24), ys.max() + 25), slice(max(0, xs.min() - 24), xs.max() + 25)); T, K = T[sl], K[sl]
        if K.sum() >= 400 and max(np.ptp(ys), np.ptp(xs)) < 260: return dict(name=name or f's{seed}', unit=unit, scroll='made-up', st=cg5.strat(float(np.median(T[K]))), T=T, K=K)
def pool(n, units, seed=0):
    r = np.random.default_rng([5, seed]); ln = r.normal(0, .1, units); o = []
    for i in range(n): u = int(r.integers(units)); o.append(shape(seed * 100000 + i, f'u{u}', ln[u]))
    for q in o: q['cuts'] = W.cuts(q)
    return o
