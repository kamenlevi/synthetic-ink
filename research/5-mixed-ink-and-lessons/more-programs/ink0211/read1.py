"""lab ink0211 read1.py: the tables of the test page from out/L1_*.npz."""
import numpy as np, sys
H = 'LABS/ink0211'; L = np.arange(17)
class Boot:
    def __init__(s, place, n=2000): u, ix = np.unique(place, return_inverse=True); g = np.random.default_rng(930001); s.W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(n)]).astype(float)
    def __call__(s, v): k = np.isfinite(v); w = s.W[:, k]; b = (w @ v[k]) / np.maximum(w.sum(1), 1); return float(v[k].mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))
t = lambda q: f'{q[0]:+6.2f} [{q[1]:+.2f}, {q[2]:+.2f}]'
def reg(m, n, bins):
    w = np.where(np.isfinite(m[:, 0, :, 0]), n, 0)[:, bins].astype(float); x = np.nan_to_num(m[:, :, bins]); s = w.sum(1); return np.where(s[:, None, None] >= 60, (x * w[:, None, :, None]).sum(2) / np.maximum(s, 1)[:, None, None], np.nan)
def fit(core, ring):
    """core(l) = off + gain * (ring(l - z) - mean) + mean ; grid over z, least squares in gain and offset"""
    best = None
    for z in np.arange(-3, 3.01, .1):
        r = np.interp(L - z, L, ring); k = slice(3, 14); A = np.stack([r[k] - ring.mean(), np.ones(11)], 1); c, *_ = np.linalg.lstsq(A, core[k] - ring.mean(), rcond=None); p = c[0] * (r - ring.mean()) + c[1] + ring.mean(); e = ((core[k] - p[k]) ** 2).mean()
        if best is None or e < best[0]: best = (e, z, c[0], c[1], core - p)
    return best
def main(tag, scroll):
    Z = np.load(f'{H}/out/L1_{tag}.npz'); s = Z['scroll'] == scroll; m, n, pl = Z['m'][s], Z['n'][s], Z['place'][s]; B = Boot(pl); core, ring = reg(m, n, range(0, 6)), reg(m, n, [9, 10, 11]); d = core - ring; pk = np.nanargmax(ring.mean(1), -1) if False else None
    print(f'\n### {scroll} {tag}: {s.sum()} patches, {len(set(pl))} places'); print('layer | core: letter - near spot (lab fine\'s way) | letter: inside - ring | bare: inside - ring | INK = difference | placebo far1 - far2')
    for l in L: print(f'{l:2d} | {t(B(core[:, 0, l] - core[:, 1, l]))} | {t(B(d[:, 0, l]))} | {t(B(d[:, 1, l]))} | {t(B(d[:, 0, l] - d[:, 1, l]))} | {t(B(d[:, 2, l] - d[:, 3, l]))}')
    ink = d[:, 0] - d[:, 1:].mean(1)
    for a, b in ((0, 3), (4, 8), (5, 7), (8, 12), (11, 14)): v = ink[:, a:b + 1].mean(1); f = (d[:, 1, a:b + 1] - d[:, 2:, a:b + 1].mean(1)).mean(1); u = sorted(set(pl)); lo = [np.nanmean(v[pl != p]) for p in u]; print(f'layers {a}-{b}: ink (three bare spots) {t(B(v))}, one place left out {min(lo):+.2f} to {max(lo):+.2f}; bare against bare {t(B(f))}; spread letter to letter: letters {np.nanstd(d[:, 0, a:b+1].mean(1)):.2f}, bare {np.nanstd(d[:, 1:, a:b+1].mean(2)):.2f}; share of letters above their own bare spots {np.nanmean(v > 0):.2f}')
    print('edge curve, letter bin - own ring, minus the same in bare (three spots) | layers 4-8 | 8-12'); E = [-99, -18, -13, -9, -6, -4, -2, 0, 2, 5, 8, 12, 16, 24, 40]
    far = reg(m, n, [11, 12])
    for b in range(14): x = m[:, :, b] - far; v = x[:, 0] - x[:, 1:].mean(1); print(f'{E[b]:4d} to {E[b+1]:3d} px | {t(B(v[:, 4:9].mean(1)))} | {t(B(v[:, 8:13].mean(1)))}')
    R = []
    for i in range(len(m)):
        q = [fit(core[i, a], ring[i, a]) if np.isfinite(core[i, a]).all() and np.isfinite(ring[i, a]).all() else (np.nan,) * 4 + (np.full(17, np.nan),) for a in range(4)]; R.append([[x[1], x[2], x[3]] for x in q])
    R = np.array(R, float)
    for j, nm in enumerate(('height shift z (layers)', 'gain of the sheet contrast', 'offset (grey)')): print(f'fit {nm}: letter {t(B(R[:, 0, j]))}, bare {t(B(R[:, 1:, j].mean(1)))}, letter - bare {t(B(R[:, 0, j] - R[:, 1:, j].mean(1)))}')
    # own sheet frame: peak of the ring profile (letter arm), found on the ring only
    p = np.array([np.argmax(np.convolve(np.pad(ring[i, a], 1, 'edge'), [.25, .5, .25], 'valid')[2:13]) + 2 if np.isfinite(ring[i, a]).all() else -1 for i in range(len(m)) for a in range(4)]).reshape(-1, 4); print('sheet peak of the ring: letter mean', p[:, 0].mean().round(2), 'bare', p[:, 1:].mean().round(2)); print('layers from the own sheet peak | ink')
    for k in range(-5, 9):
        v = np.full((len(m), 4), np.nan)
        for a in range(4): j = p[:, a] + k; g = (p[:, a] >= 0) & (j >= 0) & (j < 17); v[g, a] = d[np.flatnonzero(g), a, j[g]]
        w = v[:, 0] - np.nanmean(v[:, 1:], 1); print(f'{k:+d} | {t(B(w))} n {np.isfinite(w).sum()}')
if __name__ == '__main__': main(*sys.argv[1:3])
