"""lab fine meas.py: per-crop statistics of the fine band. measure(crops (a,17,H,W) uint8, K, sd, bad) -> dict of arrays per crop. Same code for real, bare and painted crops.
bad = px not to be used outside K (other letters, not papyrus). Bands are Gaussian differences; FINE = x - G2, MID = G2 - G4."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2; cv2.setNumThreads(1)
SIG = [.7, 1., 1.4, 2., 2.8, 4., 5.6, 8.]; NB = len(SIG); SDB = [-99, -6, -4, -2, 0, 2, 4, 7, 11, 16, 24]; Q = [1, 5, 10, 25, 50, 75, 90, 95, 99]; LAG = [1, 2, 3, 4, 6, 8]
def G(a, s): return cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)          # a (H,W,L)
def bands(x):
    """x (H,W,17) float32 -> FINE, MID, list of the 8 narrow bands"""
    g = [x] + [G(x, s) for s in SIG]; return x - g[4], g[4] - g[6], [g[i] - g[i + 1] for i in range(NB)]
def measure(crops, K, sd, bad):
    core = sd <= -2; core = core if core.sum() >= 40 else K; reg = [core, (sd > -2) & (sd <= 2) & ~bad, (sd > 2) & (sd <= 5) & ~bad, (sd > 5) & (sd <= 11) & ~bad]; bins = [(sd > SDB[i]) & (sd <= SDB[i + 1]) & ((sd <= 0) | ~bad) for i in range(len(SDB) - 1)]; O = {}
    put = lambda k, v: O.setdefault(k, []).append(np.asarray(v, np.float32)); W = G(core.astype(np.float32), 3.) + 1e-6; nc = core.sum()
    avg = lambda a, m: a[m].mean(0) if m.any() else np.full(a.shape[2], np.nan)
    for v in crops:
        x = np.moveaxis(v, 0, -1).astype(np.float32); f, m, bs = bands(x); ff, mm = f * f, m * m
        put('mean', [avg(x, r) for r in reg]); put('fine', [avg(ff, r) for r in reg]); put('mid', [avg(mm, r) for r in reg]); put('band', [avg(b * b, core) for b in bs])
        put('sdfine', [avg(ff, b) for b in bins]); put('sdmid', [avg(mm, b) for b in bins]); put('sdmean', [avg(x, b) for b in bins])
        c = f[core]; q = c - c.mean(0); s2 = (q * q).mean(0); put('skew', (q ** 3).mean(0) / s2 ** 1.5); put('kurt', (q ** 4).mean(0) / s2 ** 2); put('quant', np.percentile(c, Q, axis=0)); put('cov', q.T @ q / nc); cm = m[core]; cm = cm - cm.mean(0); put('covm', cm.T @ cm / nc); cx = x[core]; put('var', cx.var(0))
        gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3) / 8; put('J', [avg(gx * gx, core), avg(gy * gy, core), avg(gx * gy, core)])
        ac = []
        for L in LAG:
            for ax in (0, 1):
                a = [slice(None)] * 2; b = [slice(None)] * 2; a[ax] = slice(L, None); b[ax] = slice(None, -L); w = core[tuple(a)] & core[tuple(b)]; ac.append((x[tuple(a)][w] * 0 + f[tuple(a)][w] * f[tuple(b)][w]).mean(0) if w.sum() > 10 else np.full(17, np.nan))
        put('acf', np.array(ac).reshape(len(LAG), 2, 17)); e = G(ff * core[..., None], 3.) / W[..., None]; e = e[core]; put('patch', e.std(0) / e.mean(0))
        em = G(x * core[..., None], 3.) / W[..., None]; put('patchmean', em[core].std(0))
    return {k: np.stack(v) for k, v in O.items()}
def run(X, K, sdf, bad, idx, out, extra={}):
    R = {}
    for i in idx:
        for k, v in measure(X(i), K[i], sdf(K[i]), bad(i)).items(): R.setdefault(k, []).append(v)
    np.savez_compressed(out, **{k: np.stack(v) for k, v in R.items()}, **extra)
