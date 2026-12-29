"""where.py cut | read NAME [NAME ..] | null | plant   (lab inkspec for the lead 17:17:38): where does Lector fail and RALLP_S read, and the other way round? The quick check's 57 used places, its two squares a window, stored answers only; no reader runs, no letter is read by eye.
cut : from the scan, once: plain local maps on every 4th px of each square -> out/WHERE_CUT.npz
read: A  places sorted by the gap (Lector's score less RALLP_S's three starts together), against what the place is like; within scrolls; bar = the largest correlation that chance gives over ALL listed properties at once (5,000 shuffles inside scrolls, 95 %)
      B  what each reader follows on BARE papyrus: rank correlation of its answer with each local map, window by window, averaged by place; and what real ink itself shows (ink less bare, in spreads of the window's bare px)
      C  marks: score of each joined mark against the window's bare px, by width, size, strength
null : one start of RALLP_S against the other two: nothing may pass the bar in A; in B its largest certain difference was .05, so '<-' asks for more than .06.   plant: RALLP_S with its answer lowered where the papyrus is rough: B must name roughness.
DESCRIPTION, no bar for a decision; many properties, 57 places: A finds only strong ties (about .4 and more)."""
import sys, os, json; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.dont_write_bytecode = True; sys.path.insert(0, 'LABS/bigjudge'); import numpy as np, cv2, quick as Q; from scipy.stats import rankdata; cv2.setNumThreads(1)
O_ = 'LABS/inkspec/out'; N, R_, ST = 320, 48, 4; G = [(0, 4), (4, 8), (8, 11), (11, 14), (14, 17)]; GN = ['0-3', '4-7', '8-10', '11-13', '14-16']; gb = lambda a, s: cv2.GaussianBlur(a.astype(np.float32), (0, 0), s)
F = [f'bright {g}' for g in GN] + [f'broad bright {g}' for g in GN] + [f'rough {g}' for g in GN] + [f'layers alike {g}' for g in GN] + ['sheet depth', 'sheet thickness', 'dark spots in the sheet', 'near a hole']; S3 = ('S_511', 'S_512', 'S_513')
def maps(v, st, y, x):
    """(17, 1024, 1024) -> (24, 80, 80): brightness (blur 4 and 16 px), roughness (ln energy of blur 1 less blur 2.5, over 4 px), likeness of neighbour layers in that fine pattern, depth and thickness of the bright sheet, dark spots, nearness to missing papyrus"""
    a, b = max(y - R_, 0), max(x - R_, 0); c = v[:, a:y + N + R_, b:x + N + R_]; hole = (c == 0).all(0); z = (c.astype(np.float32) - st[0]) / st[1]; z[:, hole] = 0; f = np.stack([gb(q, 1.) - gb(q, 2.5) for q in z]); e = np.stack([gb(q * q, 4.) for q in f]) + 1e-4; n = np.stack([gb(f[i] * f[i + 1], 4.) / np.sqrt(e[i] * e[i + 1]) for i in range(16)]); s = np.stack([gb(q, 6.) for q in z]); w = np.exp(2 * (s - s.max(0))); w /= w.sum(0); l = np.arange(17)[:, None, None]; d = (w * l).sum(0); M = [z[p:q].mean(0) for p, q in G]
    o = [gb(m, 4.) for m in M] + [gb(m, 16.) for m in M] + [np.log(e[p:q].mean(0)) / 2 for p, q in G] + [n[p:min(q, 16)].mean(0) for p, q in G] + [d, np.sqrt((w * (l - d) ** 2).sum(0)), gb((c[4:9].mean(0) < 45).astype(np.float32), 8.), -np.minimum(cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 5), 48.)]
    return np.stack(o)[:, y - a:y - a + N, x - b:x - b + N][:, ::ST, ::ST].astype(np.float32)
def cut():
    W, S = Q.windows(), Q.squares(); O = np.full((len(W), 2, len(F), N // ST, N // ST), np.nan, np.float32)
    for n, w in enumerate(W):
        v = Q.layers(w); [O[n].__setitem__(j, maps(v, w['stats'], y, x)) for j, (y, x) in enumerate(S[w['win']])]
        if n % 30 == 29: print(n + 1, 'windows', flush=True)
    np.savez(f'{O_}/WHERE_CUT.npz', O=O); print('CUT DONE', flush=True)
def ranks(name, W, S, k):
    """one map or the three starts together: smoothed as in the check, ranked inside the window's two squares"""
    A = [np.load(f'{Q.H}/sq/{r}.npy', mmap_mode='r') for r in ((name,) if isinstance(name, str) else name)]; out = []
    for n, w in enumerate(W):
        q = len(S[w['win']]); r = 0
        for a in A: m = np.stack([Q.smooth(np.asarray(a[n][j], np.float32)) for j in range(q)]); f = np.isfinite(m); t = np.full(m.shape, np.nan, np.float32); t[f] = rankdata(m[f]) / f.sum(); r = r + t / len(A)
        out.append(r)
    return out
def byplace(x, W):
    P = {}; [P.setdefault((w['scroll'], w['place']), []).append(x[n]) for n, w in enumerate(W)]; return list(P), np.array([np.nanmean(np.array(v), 0) for v in P.values()])
def boot(a, sc, r, n=4000):
    """mean over places and its 95 %"""
    a = a[np.isfinite(a)]; h = Q.half(a) if len(a) > 2 else np.nan; return a.mean() if len(a) else np.nan, h
def read(name, L=None, base=S3, sig=True):
    W, S = Q.windows(), Q.squares(); M = np.load(f'{O_}/WHERE_CUT.npz')['O']; T = ranks(base, W, S, None); L = ranks(name, W, S, None) if L is None else L(W, S, T, M); g = np.random.default_rng(17); rows, foll, ink_, marks = [], [], [], []; K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)); act = []
    for n, w in enumerate(W):
        q = S[w['win']]; I, B, C = (Q.cut(w, k, q) for k in ('ink', 'bare', 'clear')); far = np.stack([cv2.distanceTransform((~w['mask']('ink')).astype(np.uint8), cv2.DIST_L2, 5)[y:y + N, x:x + N] for y, x in q]); near = B & (far <= 32); m = M[n][:len(q)].transpose(1, 0, 2, 3); i4, b4 = I[:, ::ST, ::ST], B[:, ::ST, ::ST]; mu, sd = np.nanmean(m[:, b4], 1), np.nanstd(m[:, b4], 1); sd[sd < 1e-3] = np.nan
        s = lambda X, b: [Q.auc(X[n], I, b)] if b.sum() > 1000 else [np.nan]; c = (np.nanmean(m[:, i4], 1) - mu) / sd if i4.sum() > 20 else np.full(len(F), np.nan); d = cv2.distanceTransform(w['mask']('ink').astype(np.uint8), cv2.DIST_L2, 5); d = np.stack([d[y:y + N, x:x + N] for y, x in q]); sk = d[I]; wid = 4 * sk.mean()
        rows.append(s(L, B) + s(T, B) + s(L, near) + s(T, near) + s(L, B & (far > 48)) + s(T, B & (far > 48)) + list(c) + list(mu) + list(sd) + [wid, I.mean(), C.sum() / max(I.sum(), 1), w['stats'][0], w['stats'][1], w['stats'][1] / max(w['stats'][0], 1)]); ink_.append(c)
        rk = lambda a: rankdata(a) - (len(a) + 1) / 2; t = []
        for X in (L, T): u = X[n][:, ::ST, ::ST][b4]; ok = np.isfinite(u); u = rk(u[ok]); t.append([(u * (v := rk(z[b4][ok]))).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-9) for z in m])
        foll.append(t)
        for j in range(len(q)):
            nl, lab, st, _ = cv2.connectedComponentsWithStats(I[j].astype(np.uint8), connectivity=8)
            for k in range(1, nl):
                if st[k, 4] < 300: continue
                a = lab == k; a4 = a[::ST, ::ST]; cc = (m[:, j][:, a4].mean(1) - mu) / sd if a4.sum() > 5 else np.full(len(F), np.nan); full = np.zeros_like(I); full[j] = a; marks.append([n, st[k, 4], 2 * d[j][a].max(), C[j][a].mean(), Q.auc(L[n], full, B), Q.auc(T[n], full, B)] + list(cc))
    R, ink_, foll, marks = np.array(rows), np.array(ink_), np.array(foll), np.array(marks); P, A = byplace(R, W); sc = np.array([p[0] for p in P]); gap = A[:, 0] - A[:, 1]; nm = [f'ink less bare: {f}' for f in F] + [f'bare papyrus: {f}' for f in F] + [f'unrest of the bare papyrus: {f}' for f in F] + ['stroke width', 'share of ink in the squares', 'share of clear letters', 'grey of the window', 'contrast of the window', 'contrast over grey']; X = A[:, 6:]
    print(f'\n==== {name} against {"RALLP_S, three starts" if base == S3 else base}: {len(P)} places'); T0 = lambda a: '%.3f +- %.3f' % boot(a, None, g)
    for t in ('all', '0343P', '0814', '0500P2'):
        k = np.ones(len(P), bool) if t == 'all' else sc == t; print(f'  {t:7s} {k.sum():3d} places | all bare px {T0(A[k, 0])} against {T0(A[k, 1])} | bare px beside the letters {T0(A[k, 2])} against {T0(A[k, 3])} | bare px over 48 px away {T0(A[k, 4])} against {T0(A[k, 5])}')
    o = np.argsort(gap); print('  lowest and highest gaps:', ' '.join(f'{P[i][0]}:{gap[i]:+.2f}({A[i, 0]:.2f}/{A[i, 1]:.2f})' for i in list(o[:8]) + list(o[-8:]))); print('  places ahead / behind by more than .05:', int((gap > .05).sum()), int((gap < -.05).sum()))
    def inner(v): r = np.full(len(v), np.nan); [r.__setitem__(sc == s, (lambda q: (rankdata(q) - (len(q) + 1) / 2) / len(q))(v[sc == s])) for s in set(sc)]; return r
    y = inner(gap); Z = np.array([inner(np.where(np.isfinite(c), c, np.nanmedian(c))) for c in X.T]); co = lambda y: (Z * y).sum(1) / np.sqrt((Z * Z).sum(1) * (y * y).sum() + 1e-12); c0 = co(y); mx = []
    for _ in range(5000):
        p = y.copy()
        for s in set(sc): k = np.flatnonzero(sc == s); p[k] = p[g.permutation(k)]
        mx.append(np.abs(co(p)).max())
    bar = np.quantile(mx, .95); print(f'A  what goes with the gap (rank correlation inside scrolls; chance reaches {bar:.2f} over all {len(nm)} at once):'); [print(f'     {"**" if abs(c0[i]) > bar else "  "} {c0[i]:+.2f}  {nm[i]}') for i in np.argsort(-np.abs(c0))[:12]]
    print('B  what the answers follow on BARE papyrus (rank correlation, mean over places +- 95 %), and what ink really shows there (ink less bare, in spreads)'); _, f2 = byplace(foll, W); _, k2 = byplace(ink_, W); print(f'     {"":26s}{str(name)[:16]:>18s}{"RALLP_S":>16s}{"difference":>18s}{"real ink":>18s}')
    for i, f in enumerate(F): a, b, d, e = f2[:, 0, i], f2[:, 1, i], f2[:, 0, i] - f2[:, 1, i], k2[:, i]; q = [boot(t, sc, g) for t in (a, b, d, e)]; print(f'     {f:26s}' + ''.join(f'{u:+9.2f} +-{h:4.2f} ' for u, h in q) + ('  <-' if abs(q[2][0]) > 1.6 * q[2][1] and abs(q[2][0]) > .06 else ''))
    print('C  marks of 300 px and more in the squares'); D = marks[:, 4] - marks[:, 5]
    for t, col, cuts in (('widest place, px', 2, (0, 16, 24, 32, 48, 1e9)), ('size, px', 1, (0, 1000, 3000, 8000, 20000, 1e9)), ('clear share', 3, (-1, .5, 1.1))):
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            k = (marks[:, col] > lo) & (marks[:, col] <= hi)
            if k.sum() < 8: continue
            w_ = marks[k, 0].astype(int); u = np.unique(w_); bw = [np.mean([D[k][w_ == q].sum() / (w_ == q).sum() for q in g.choice(u, len(u))]) for _ in range(500)]; print(f'     {t} {lo:g} to {hi:g}: {k.sum()} marks, {marks[k, 4].mean():.3f} against {marks[k, 5].mean():.3f}, gap {D[k].mean():+.3f} [{np.quantile(bw, .025):+.3f}, {np.quantile(bw, .975):+.3f}]')
    np.savez(f'{O_}/WHERE_{name if isinstance(name, str) else "x"}.npz', A=A, X=X, sc=sc, place=np.array([p[1] for p in P]), gap=gap, marks=marks, foll=f2, ink=k2); print('READ DONE', flush=True)
def plant(W, S, T, M):
    out = []
    for n, t in enumerate(T): r = np.stack([cv2.resize(m[F.index('rough 8-10')], (N, N), interpolation=cv2.INTER_LINEAR) for m in M[n][:len(t)]]); q = t - .35 * (rankdata(r) / r.size).reshape(r.shape); out.append((rankdata(q) / q.size).reshape(q.shape).astype(np.float32))
    return out
if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'cut': cut()
    elif a == 'read': [read(n) for n in sys.argv[2:]]
    elif a == 'null': read('S_511', base=('S_512', 'S_513'))
    elif a == 'plant': read('PLANT', L=plant)
