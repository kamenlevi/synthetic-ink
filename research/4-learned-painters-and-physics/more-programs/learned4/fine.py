"""lab learned4 fine.py: does the paint carry the mark that real ink has? No reader. FILED BEFORE ANY OF MY NUMBERS, 22 Dec 10:5x, after lab inkspec's line of 10:44 (READ_S1.txt, unchecked): real ink has about +30 % power over its own bare papyrus in layers 8 to 13 at waves of 3 to 7 px, about half of that in layers 4 to 7, little at longer waves.
Number: power inside the outline (middle 64 x 64 px) of the waves p to q px, ink against bare, one letter = log(ink) - log(bare), mean over letters, places redrawn; shown as % more power. Waves are cut out with an FFT of the whole crop; the paint reaches 6 px beyond the outline, so no wave here sees past it by more than a px or so.

       FILE.npz    a file in paintcheck's format (host, ink, bare, sd, place): ink against bare = its twin; control: bare against host (does refilling alone change the power?)
WORD for the painter (prints, no gate): 'has the mark' if the lower end in layers 8-13, waves 3-7 lies above half of the real letters' mean; 'lacks it' if the upper end lies below half; else 'unclear'"""
import sys, os; AV = sys.argv[1:]; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np; WV = ((2, 3), (3, 7), (7, 15)); LY = ((0, 3), (4, 7), (8, 13), (14, 16)); f = np.fft.fftfreq(128); FR = np.hypot(f[:, None], np.fft.rfftfreq(128)[None]); BX = np.zeros((128, 128), bool); BX[32:96, 32:96] = 1
def power(x, k):
    """x (17, 128, 128), k = px counted -> log power (4 layer groups, 3 waves)"""
    x = x.astype(np.float32); x = x - x.mean((1, 2), keepdims=True); X = np.fft.rfft2(x); o = np.stack([[(np.fft.irfft2(X[l] * ((FR > 1 / q) & (FR <= 1 / p)), s=(128, 128))[k] ** 2).mean() for p, q in WV] for l in range(17)]); return np.log(np.stack([o[a:b + 1].mean(0) for a, b in LY]) + 1e-9)
def show(d, pl, tag):
    u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng(910700); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(2000)]).astype(float); W /= W.sum(1, keepdims=True); m = d.mean(0); lo, hi = np.quantile(np.tensordot(W, d, (1, 0)), (.025, .975), axis=0); pc = lambda v: 100 * (np.exp(v) - 1); print(f'{tag}: {len(d)} strokes, {len(u)} places, % more power')
    for i, (a, b) in enumerate(LY): print(f'   layers {a:2d}-{b:2d} | ' + ' | '.join(f'waves {p}-{q} px {pc(m[i, j]):+6.1f} [{pc(lo[i, j]):+.1f}, {pc(hi[i, j]):+.1f}]' for j, (p, q) in enumerate(WV)))
    return m[2, 1], lo[2, 1], hi[2, 1]
def main():
    if AV[0] == 'real':
        from base import Side; S = Side('B'); A = np.load(S.fn, mmap_mode='r'); J = np.flatnonzero(~S.fit); P = np.array([[power(A[i, a], (S.sd[i] <= 0) & BX) for a in (0, 2, 3)] for i in J if ((S.sd[i] <= 0) & BX).sum() >= 200]); pl = S.place[[i for i in J if ((S.sd[i] <= 0) & BX).sum() >= 200]]; r = show(P[:, 0] - P[:, 1], pl, 'REAL INK against far1'); show(P[:, 2] - P[:, 1], pl, 'control far2 against far1'); np.save(f'{L4}/out/FINE_real.npy', np.array(r)); return
    Z = np.load(AV[0]); K = [(s <= 0) & BX for s in Z['sd']]; ok = [i for i, k in enumerate(K) if k.sum() >= 200]; P = np.array([[power(Z[a][i], K[i]) for a in ('ink', 'bare', 'host')] for i in ok]); pl = Z['place'][ok]; m, lo, hi = show(P[:, 0] - P[:, 1], pl, f'{os.path.basename(AV[0])}: INK against its bare twin'); show(P[:, 1] - P[:, 2], pl, 'refilled bare against the untouched papyrus'); h = np.load(f'{L4}/out/FINE_real.npy')[0] / 2; print('WORD:', 'has the mark' if lo > h else 'lacks it' if hi < h else 'unclear', f'(half of the real letters: {100 * (np.exp(h) - 1):+.1f} %)')
def test():
    g = np.random.default_rng(0); k = BX; r = []
    for i in range(40): x = g.normal(0, 20, (17, 128, 128)); X = np.fft.rfft2(x); y = x.copy(); b = (FR > 1 / 7) & (FR <= 1 / 3); y[8:14] += (np.sqrt(1.3) - 1) * np.fft.irfft2(X[8:14] * b, s=(128, 128)); r.append(power(y, k) - power(x, k))
    m = 100 * (np.exp(np.mean(r, 0)) - 1); z = np.delete(m.ravel(), 7); ok = abs(m[2, 1] - 30) < 1.5 and np.abs(z).max() < 1.5; print('PASS' if ok else 'FAIL', f'planted +30 % in layers 8-13, waves 3-7 comes back as {m[2, 1]:+.1f} %, everything else at most {np.abs(z).max():.1f} %'); sys.exit(not ok)
if __name__ == '__main__': test() if AV[0] == 'test' else main()
