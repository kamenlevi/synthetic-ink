"""seams.py: the test page. The BARE twin of each 0139 bank on 100 random clear outlines a side, laid on Paris 4 bare spots by lab match's inkquilt.py. No reader, no letter's score.
SEAM = mean |step| between neighbouring px ACROSS block borders / the same INSIDE the blocks, layers 2 to 14, minus the same ratio on the untouched spot. Self-test first: a planted step at every border must raise SEAM, the untouched spot must give 0."""
import sys, os, json, hashlib, numpy as np, importlib.util as iu
H = os.path.dirname(os.path.abspath(__file__)); L = 'LABS/'; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); QF = f'{L}/match/code/inkquilt.py'; md(QF) == 'f840cb4969504c439b18b035940b6742' or sys.exit('inkquilt.py has changed')
s = iu.spec_from_file_location('iq', QF); Q = iu.module_from_spec(s); s.loader.exec_module(Q); XS, YS = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .5, .389, .269, 0)
def grid(sd, w, seed):
    """the painter's own first draw gives the block grid: which px pairs (y, y + 1) and (x, x + 1) lie on a border between two blocks"""
    use = (sd < 6) & (w > 0); ys, xs = np.nonzero(use); oy, ox = np.random.default_rng(seed).integers(0, 32, 2); Y = (np.arange(128) - (ys.min() - oy)) % 32; X = (np.arange(128) - (xs.min() - ox)) % 32; return Y[1:] == 0, X[1:] == 0
def ratio(V, K, by, bx):
    """across / inside, from pairs whose two px both lie well inside the outline"""
    V = V[2:15].astype(np.float64); dy, dx = np.abs(np.diff(V, axis=1)).mean(0), np.abs(np.diff(V, axis=2)).mean(0); ky, kx = K[1:] & K[:-1], K[:, 1:] & K[:, :-1]; a = np.r_[dy[by][ky[by]], dx[:, bx][kx[:, bx]]]; i = np.r_[dy[~by][ky[~by]], dx[:, ~bx][kx[:, ~bx]]]; return (a.mean() / i.mean(), len(a)) if len(a) > 20 and len(i) > 200 and i.mean() > 0 else (np.nan, 0)
def detail(V, K): import cv2; F = np.stack([v - cv2.GaussianBlur(v, (0, 0), 1.4) for v in V[8:13].astype(np.float32)]); return float(np.log(F[:, K].std()))
def main():
    B = {n: (f'{H}/BANK139{n}_32.npz', md(f'{H}/BANK139{n}_32.npz')) for n in ('', '_al')}; R = {}
    for side in 'AB':
        M = np.load(f'{L}/fine/big/FM_clear{side}.npz'); A = np.load(f'{L}/fine/big/F_clear{side}.npy', mmap_mode='r'); sd = M['sd']; I = np.sort(np.random.default_rng([620, 139]).choice(len(sd), 100, False)); o = {n: [] for n in B}; de = {n: [] for n in B}; pl = []; ink = {n: [] for n in B}
        for i in I:
            h = np.array(A[i, 1]); w = np.interp(sd[i], XS, YS); w[sd[i] >= 11] = 0; K = (sd[i] <= -2) & (h > 0).all(0); by, bx = grid(sd[i], w, int(i)); r0 = ratio(h, K, by, bx)[0]
            q = h.astype(np.float64); q += 6. * ((np.cumsum(np.r_[False, by]) % 2)[:, None] ^ (np.cumsum(np.r_[False, bx]) % 2)[None]); pl.append(ratio(q, K, by, bx)[0] - r0)
            for n, (f, m) in B.items():
                T = np.clip(np.rint(h + Q.bare(h, sd[i] <= 0, w, 8, 1., int(i), f, m)), 0, 255); P = np.clip(np.rint(h + Q.paint(h, sd[i] <= 0, w, 8, 1., int(i), f, m)), 0, 255); o[n].append(ratio(T, K, by, bx)[0] - r0); K.sum() > 200 and de[n].append(detail(T, K) - detail(h, K)); K.sum() > 200 and ink[n].append((P - T)[:, K].mean(1))
        print(side, 'self-test: a planted 6 grey step at the borders', round(float(np.nanmean(pl)), 3), 'PASS' if np.nanmean(pl) > .1 else 'FAIL')
        for n in B: v = np.array(o[n]); v = v[np.isfinite(v)]; R[side + n] = float(v.mean()); print(f'{side} BANK139{n}: SEAM {v.mean():+.3f} +- {v.std(ddof=1) / len(v) ** .5:.3f} ({len(v)} spots) | fine detail of the twin against untouched papyrus, log ratio, layers 8-12 {np.mean(de[n]):+.2f} | ink minus twin a layer', np.mean(ink[n], 0).round(1).tolist())
    a, b = [(R['A' + n] + R['B' + n]) / 2 for n in ('', '_al')]; pick = '_al' if b < a - .02 else ''; print(f'BOTH SIDES: as they lie {a:+.3f}, lined up {b:+.3f}. CHOSEN by the rule: BANK139{pick}_32.npz {B[pick][1]}')
    for n in B:          # how often one block comes back: the painter's own draws, 1 000 strokes on random clear outlines
        T = Q.bank(*B[n]); print(f'BANK139{n}: blocks', len(T['ink']), 'places', len(set(T['place'])))
if __name__ == '__main__': main()
