"""patchtab.py now|new213|half (lab inkspec, asked by lab history 14:59:51): do the marks over 60,000 px look like the letters under it? No reader.
Every joined piece of label 1 (at least 1,500 px), 4 px inside its edge, against bare papyrus (label 0) 8 to 80 px around it (at least 1,500 px there, else left out and counted):
brightness (grey) and swing of about 3 to 7 px waves (ln of spread of blur 1 - blur 2.5) by layers 0-3, 4-7, 8-10, 11-13, 14-16; widest place of the mark in px (twice the largest distance to its edge).
RULE, written before any number: CONTROL, 0139: patches must come out darker than letters in layers 8-16, as lab endless measured, else no word at all.
'PATCHES LOOK LIKE LETTERS' if patches minus letters (windows drawn 4,000 times) lies wholly within half of the letters' own spread from letter to letter in all ten numbers;
'PATCHES ARE SOMETHING ELSE' if in two numbers or more the whole interval lies beyond that half spread; all else NO WORD, and the table speaks for itself."""
import sys, numpy as np, cv2; cv2.setNumThreads(1)
if len(sys.argv) > 2: import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import labelscan as LS   # patchtab.py now|new213 read: bare papyrus only where the label map was read
SETS = dict(now=('DISK/Prizes/freegpu/pack1', 'v0', 'b0'), half=('DISK/Prizes/freegpu/pack1', 'v1', 'b1'), new213=('DISK/Prizes/atra9/new213', 'v', 'b0'))
SETS['made213d'] = ('DISK/Prizes/MILLION/made213d', 'v', 'b')
SETS['made213d_twin'] = ('DISK/Prizes/MILLION/made213d', 'v_bare', 'b')
OUT = 'LABS/inkspec/out'; G = [(0, 4), (4, 8), (8, 11), (11, 14), (14, 17)]; ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def cut(name):
    d, v, b = SETS[name]; V, B = np.load(f'{d}/{v}.npy', mmap_mode='r'), np.load(f'{d}/{b}.npy', mmap_mode='r'); R = []; left = [0, 0]
    for w in range(len(B)):
        y = np.asarray(B[w]); n, l, s, _ = cv2.connectedComponentsWithStats((y == 1).astype(np.uint8), connectivity=8); J = [j for j in range(1, n) if s[j, 4] >= 1500]
        if not J: continue
        if name != 'half' and len(sys.argv) > 2: y = np.where((y == 0) & ~LS.bykey(('pack1_' if name == 'now' else 'new213_') + str(w)), 255, y)
        A = np.asarray(V[w]).astype(np.float32); W = np.stack([cv2.GaussianBlur(a, (0, 0), 1.) - cv2.GaussianBlur(a, (0, 0), 2.5) for a in A]); full = (A > 0).all(0); bare = (y == 0) & full
        for j in J:
            x, q, ww, h, area = s[j]; a0, a1, c0, c1 = max(q - 84, 0), min(q + h + 84, 1024), max(x - 84, 0), min(x + ww + 84, 1024); m = np.pad((l[a0:a1, c0:c1] == j).astype(np.uint8), 1); dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1]; m = m[1:-1, 1:-1]
            far = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5); k = (dist > 4) & full[a0:a1, c0:c1]; o = (far > 8) & (far <= 80) & bare[a0:a1, c0:c1]; big = int(area > 60000)
            if k.sum() < 300 or o.sum() < 1500: left[big] += 1; continue
            f = lambda Q, z: np.array([Q[:, a0:a1, c0:c1][p:r][:, z].mean() for p, r in G]); g = lambda z: np.array([.5 * np.log((W[:, a0:a1, c0:c1][p:r][:, z] ** 2).mean() + 1e-6) for p, r in G]); R.append(np.concatenate([[w, area, 2 * dist.max()], f(A, k) - f(A, o), g(k) - g(o)]))
    R = np.array(R); np.save(f'{OUT}/PATCHTAB_{name}{"_read" if len(sys.argv) > 2 else ""}.npy', R); return R, left
def tell(name, R, left):
    big = R[:, 1] > 60000; w = R[:, 0].astype(int); print(f'{name}: {(~big).sum()} letters, {big.sum()} patches in {len(set(w))} windows; left out for want of bare papyrus beside them: {left[0]} letters, {left[1]} patches', flush=True)
    print('  widest place, px (10th, middle, 90th): letters', np.quantile(R[~big, 2], (.1, .5, .9)).round(), 'patches', np.quantile(R[big, 2], (.1, .5, .9)).round() if big.any() else '-')
    if not big.any(): return
    X = R[:, 3:]; sp = X[~big].std(0, ddof=1); u = np.unique(w); r = np.random.default_rng(1); S = np.zeros((len(u), 2, 11))
    for i, t in enumerate(u):
        for c in (0, 1): z = X[(w == t) & (big == c)]; S[i, c, :10] = z.sum(0); S[i, c, 10] = len(z)
    D = S[r.integers(0, len(u), (4000, len(u)))].sum(1); M = D[..., :10] / np.maximum(D[..., 10:], 1); d = M[:, 1] - M[:, 0]; d = d[D[:, 1, 10] > 0]; lo, hi = np.quantile(d, (.025, .975), axis=0); P, L = X[big].mean(0), X[~big].mean(0)
    for a, nm, f in ((0, 'brightness, grey', 1), (5, 'swing 3-7 px, %', 100)):
        for t, v in (('letters', L), ('patches', P), ('patches less letters, low end', lo), ('patches less letters, high end', hi), ('spread letter to letter', sp)): print(f'  {nm:17s} {t:31s}', ' '.join(f'{f * q:+6.1f}' for q in v[a:a + 5]))
    like = ((lo > -.5 * sp) & (hi < .5 * sp)).all(); els = ((lo > .5 * sp) | (hi < -.5 * sp)).sum(); print('  WORD:', 'PATCHES LOOK LIKE LETTERS' if like else 'PATCHES ARE SOMETHING ELSE' if els >= 2 else 'NO WORD', f'({int(((lo > -.5 * sp) & (hi < .5 * sp)).sum())} of 10 within half a spread, {els} wholly beyond it)')
if __name__ == '__main__':
    n = sys.argv[1]; tell(n, *cut(n)); print('PATCHTAB DONE', n, flush=True)
