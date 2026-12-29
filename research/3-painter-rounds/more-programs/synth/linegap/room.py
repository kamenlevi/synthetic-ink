"""labels only, quarter resolution: gap / line density of the scored faint letters against RANDOM PLACEMENT of the same outlines.
A placed outline must lie wholly inside the window, on papyrus, and touch no clear mark (a touching piece would have joined it). Letters that touch the window border are left out on both sides."""
import sys, time; sys.argv = ['x']; T1 = time.time(); src = open('LABS/synth/linegap/pitch.py').read().split("rng = np.random")[0]; exec(src)
def look2(cl, y, x0, x1):
    c = np.ones(cl.shape[1], bool); c[max(0, int(x0 - FAR) // Q):int(x1 + FAR) // Q] = False
    if c.sum() < 384 // Q: return 2
    d = prof(cl, c); L = [q for q in runs(d >= LINE) if q[1] - q[0] >= 24 // Q]; y = y / Q
    if any(a <= y < b for a, b in L): return 0
    for (_, a), (b, _) in zip(L[:-1], L[1:]):
        if a + 8 <= y < b - 8 and 64 <= (b - a) * Q <= 480 and d[min(int(y), len(d) - 1)] <= GAP: i = d[a + 8:b - 8]; return 1 if i.max() <= GAP else 3 if i.mean() <= GAP and i.max() <= .08 else 4          # 4 = a gap of version 1 that is not empty over its whole height
    return 2
rng = np.random.default_rng(887300); n = 40; u = sorted({p for p, _ in wins.values()}); I = {p: i for i, p in enumerate(u)}; C = np.zeros((len(u), 5)); A = np.zeros((len(u), 5)); cut = 0
for w, (p, l) in wins.items():
    t = np.array(TT[st[w][1]][::Q, ::Q]); lab, m = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=m + 1); ids = np.flatnonzero(ar >= 8); ids = ids[ids > 0]; med = ndi.median(t, lab, ids) if len(ids) else np.zeros(0); cl = np.isin(lab, ids[med >= 208]); near = ndi.binary_dilation(cl); H, W = np.array(cl.shape) * Q
    pap = np.unpackbits(np.array(PB[st[w][1]][::Q]), axis=-1).astype(bool)[:, :W][:, ::Q]; bad = near | ~pap; got = np.zeros(5)
    for e, z in l:
        h, ww = e['kshape']; k = np.unpackbits(np.frombuffer(bytes.fromhex(e['k']), np.uint8))[:h * ww].reshape(h, ww); yy, xx = np.nonzero(k); y0, x0 = int(e['own'][0]), int(e['own'][1]); a, b, c, d = yy.min(), yy.max(), xx.min(), xx.max()
        if y0 + a <= 0 or x0 + c <= 0 or y0 + b >= H - 1 or x0 + d >= W - 1: cut += 1; continue
        C[I[p], look2(cl, y0 + yy.mean(), x0 + c, x0 + d + 1)] += 1; s = slice(None, None, 7); Y, X = (yy - a)[s], (xx - c)[s]
        for _ in range(n):
            py, px = int(rng.integers(1, H - (b - a) - 1)), int(rng.integers(1, W - (d - c) - 1))
            if not bad[(py + Y) // Q, (px + X) // Q].any(): got[look2(cl, py + (yy - a).mean(), px, px + d - c + 1)] += 1 / n
            else: got[2] += 0
    A[I[p]] += got
def ratio(G):
    f = lambda i: (C[i][:, G].sum() / A[i][:, G].sum()) / (C[i, 0].sum() / A[i, 0].sum()); q = np.random.default_rng(5); b = [f(q.integers(0, len(u), len(u))) for _ in range(3000)]; return np.round([f(np.arange(len(u))), *np.quantile(b, [.025, .975])], 2).tolist()
print('letters touching the window border, left out', cut); print('observed line / strict gap / neither / wider gap / other gap of version 1', C.sum(0), 'placed at random and accepted, per letter', A.sum(0).round(1))
print('gap / line against random placement: gaps of version 1', ratio([1, 3, 4]), '| strict gaps', ratio([1]), '| strict and wider', ratio([1, 3])); print('seconds', round(time.time() - T1, 1))
