"""lab ink0211 simscan.py (the test page)."""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np, cv2, glob; cv2.setNumThreads(1); from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, 'LABS/fine/code'); from meas import G, SIG, NB
F = 'LABS/fine'; H = 'LABS/ink0211'; Q = slice(3, 14)
def blur(x, a): return x if a < .05 else gaussian_filter1d(G(x, a), a, axis=-1, mode='reflect', truncate=4) if a >= .25 else x
def filt(x, a, c):
    y = blur(x, a); return y + c * (y - blur(y, 1.2))
def st(x, core):
    """band rms at layers 4..12 (8,), links FINE / MID k = 1, 2 (4,)"""
    g = [x] + [G(x, s) for s in SIG]; b = np.array([((g[i] - g[i + 1])[core][:, 4:13] ** 2).mean() for i in range(NB)]); o = []
    for y in (x - g[4], g[4] - g[6]):
        z = y[core]; z = z - z.mean(0); s = np.sqrt((z * z).mean(0)); o += [((z[:, k:] * z[:, :-k]).mean(0) / (s[k:] * s[:-k]))[2:13].mean() for k in (1, 2)]
    return b, np.array(o)
def fine(x, core): f = x - G(x, 2.); return (f[core] ** 2).mean(0), x[core].mean(0)
def target():
    z = np.load(f'{F}/out/C_S_0.npz'); m = np.load(f'{H}/out/L1_S.npz')['scroll'] == 'PHerc0139'; b = z['band'][m][:, 1:, :, 4:13].mean((0, 1, 3)); L = []
    for k_ in ('cov', 'covm'):
        c = z[k_][m][:, 1:].reshape(-1, 17, 17); d = np.sqrt(np.einsum('nii->ni', c)); r = c / (d[:, :, None] * d[:, None]); L += [np.mean([np.nanmean(r[:, l, l + k]) for l in range(2, 13)]) for k in (1, 2)]
    return b, np.array(L)
class Set:
    def __init__(s, side): M = np.load(f'{F}/big/FM_clear{side}.npz'); s.sd, s.place = M['sd'], M['place'].astype(str); s.A = np.load(f'{F}/big/F_clear{side}.npy', mmap_mode='r'); s.p = np.random.default_rng([930010, ord(side)]).permutation(len(s.sd)); s.box = np.zeros((128, 128), bool); s.box[32:96, 32:96] = True
    def core(s, i): c = (s.sd[i] <= -2) & s.box; return c if c.sum() >= 40 else (s.sd[i] <= 0) & s.box
    def x(s, i, a): return np.moveaxis(np.array(s.A[i, a]), 0, -1).astype(np.float32)
def fit(side, S, tb, tl):
    I = S.p[240:300]; X = [(S.x(i, 2), S.core(i)) for i in I]; best = []
    def miss(a, c): b, l = zip(*[st(filt(x, a, c), k) for x, k in X]); b, l = np.mean(b, 0), np.mean(l, 0); g = np.exp(np.mean(.5 * np.log(tb / b))); e = np.concatenate([.5 * np.log(b * g * g / tb) / .1, (l - tl) / .05]); return (e ** 2).mean(), g, b, l
    for a in np.arange(.4, 1.61, .2):
        for c in (0, 1, 2, 4, 6): best.append((miss(a, c)[0], a, c))
    _, a0, c0 = min(best)
    for a in a0 + np.array([-.1, 0, .1]):
        for c in np.maximum(c0 + np.array([-1, -.5, 0, .5, 1]), 0): best.append((miss(a, c)[0], a, c))
    e, a, c = min(best); m = miss(a, c); print(side, f'filter: blur {a:.2f} px, sharpening {c:.1f}, misfit {e:.2f} (1 = 10 % in a band, .05 in a link), gain to 0139 {m[1]:.2f}'); print('   bands sim', (np.sqrt(m[2]) * m[1]).round(2).tolist(), '0139', np.sqrt(tb).round(2).tolist()); print('   links sim', m[3].round(2).tolist(), '0139', tl.round(2).tolist(), flush=True); return a, c, m[1]
def main(side):
    tb, tl = target(); S = Set(side); a, c, g = fit(side, S, tb, tl); R = []; rng = np.random.default_rng(930011)
    for i in S.p[:240]:
        k = S.core(i); o = []
        for arm in (0, 1):
            x = S.x(i, arm); y = filt(x, a, c); n = filt(rng.normal(0, 1, x.shape).astype(np.float32), .6, c); f0 = np.sqrt(((y - G(y, 2.))[k] ** 2).mean()); n *= f0 / np.sqrt(((n - G(n, 2.))[k] ** 2).mean()); o.append([np.stack(fine(z, k)) for z in (x, y, y + .1 ** .5 * n, y + .2 ** .5 * n)])
        R.append(o)
    np.savez(f'{H}/out/SIM_{side}.npz', r=np.array(R), idx=S.p[:240], place=S.place[S.p[:240]], filt=np.array([a, c, g])); print(side, 'done')
def read():
    r, pl = [], []
    for s in 'AB': z = np.load(f'{H}/out/SIM_{s}.npz'); r.append(z['r']); pl.append(z['place'])
    pl = np.concatenate(pl); r = np.concatenate(r); u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng(930012); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(2000)]).astype(float)
    B = lambda v: (v.mean(), *np.quantile((W @ v) / W.sum(1), (.025, .975))); t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
    for l0, l1 in ((4, 8), (8, 13)):
        v = [.5 * np.log(r[:, 0, j, 0, l0:l1].mean(-1) / r[:, 1, j, 0, l0:l1].mean(-1)) for j in range(4)]; w = [(W @ x) / W.sum(1) for x in v]
        print(f'FINE layers {l0}-{l1-1}: as scanned {t(B(v[0]))} | through an 0211-type scan {t(B(v[1]))} | + 10 % noise {t(B(v[2]))} | + 20 % {t(B(v[3]))} | share kept {v[1].mean() / v[0].mean():.2f} [{np.quantile(w[1] / w[0], .025):.2f}, {np.quantile(w[1] / w[0], .975):.2f}]')
    print('brightness letter - bare per layer: before', (r[:, 0, 0, 1] - r[:, 1, 0, 1]).mean(0).round(1).tolist()); print('   after', (r[:, 0, 1, 1] - r[:, 1, 1, 1]).mean(0).round(1).tolist())
if __name__ == '__main__': read() if sys.argv[1] == 'read' else main(sys.argv[1])
