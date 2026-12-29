"""lab learned2 lines2.py: CHECK.md, amendment B2"""
import sys; sys.path.insert(0, 'LABS/learned2/code'); from check import *; from scipy import ndimage as ndi
R = Q.donors('B'); st, _, TT, _ = stores(); pl = {r['window']: r['place'] for r in R}; k33 = np.ones(33) / 33; NM = ['clear', 'faint', 'faint 120-400 px', 'faint 400-1000 px', 'faint over 1000 px', 'faint t 128-160', 'faint t 160-184', 'faint t 184-208', 'faint, clear ink within 40 px', 'faint, no clear ink within 40 px']; S = {}; used = 0; dump = []
def runs(b): e = np.diff(np.r_[0, b.astype(int), 0]); return list(zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)))
for w, p in sorted(pl.items()):
    t = np.array(TT[st[w][1]]); mk = t >= 128; lab, n = ndi.label(mk); ar = np.bincount(lab.ravel(), minlength=n + 1); ids = np.flatnonzero(ar >= 120); ids = ids[ids > 0]; s = S.setdefault(p, np.zeros((2, 1 + len(NM))))
    if not len(ids): continue
    med = ndi.median(t, lab, ids); cen = np.array(ndi.center_of_mass(mk, lab, ids)); cl = np.isin(lab, ids[med >= 208]); dc = ndi.distance_transform_edt(~cl) if cl.any() else np.full(t.shape, 999.); mind = ndi.minimum(dc, lab, ids); hit = 0
    for a, b in ((slice(0, 448), slice(576, 1024)), (slice(576, 1024), slice(0, 448))):
        d = np.convolve(np.pad(mk[:, a].mean(1), 16, mode='edge'), k33, 'valid'); L = [q for q in runs(d >= .25) if q[1] - q[0] >= 24]; ln = np.zeros(1024, bool); gp = ln.copy()
        for q in L: ln[q[0]:q[1]] = True
        for (y0, y1), (z0, z1) in zip(L[:-1], L[1:]):
            g_ = [r for r in runs(d[y1:z0] <= .01)]
            if g_ and 64 <= z0 - y1 <= 480:
                u, v = max(g_, key=lambda r: r[1] - r[0]); 
                if v - u >= 64: gp[y1 + max(u, 32):min(y1 + v, z0 - 32)] = True
        if not gp.any(): continue
        hit = 1
        for k, m in enumerate((ln, gp)):
            s[k, 0] += (~cl[m][:, b]).sum() / 1e6
            for i, A, e, (y, x), h in zip(ids, ar[ids], med, cen, mind):
                if b.start <= x < b.stop and m[int(y)]:
                    f = e < 208; s[k, 1:] += [not f, f, f and A < 400, f and 400 <= A < 1000, f and A >= 1000, f and e < 160, f and 160 <= e < 184, f and e >= 184, f and h < 40, f and h >= 40]
    used += hit
u = [p for p in S if S[p][:, 0].all()]; Z = np.stack([S[p] for p in u]); g = np.random.default_rng(884000); f = lambda s: (s[1, 1:] / s[1, 0]) / np.maximum(s[0, 1:], .5) * s[0, 0]; v = f(Z.sum(0)); B = np.array([f(Z[g.integers(0, len(u), len(u))].sum(0)) for _ in range(4000)]); c = Z.sum(0); O = {}
print('windows with a true gap', used, 'places', len(u), 'open Mpx lines / gaps', c[:, 0].round(2))
for i, k in enumerate(NM): O[k] = [float(v[i])] + [float(np.quantile(B[:, i], q)) for q in (.025, .975)]; print(f'{k:34s} lines {int(c[0, i + 1]):4d} gaps {int(c[1, i + 1]):4d}  ratio {np.round(O[k], 3)}')
W = 'NO WORD (control)' if O['clear'][2] >= .15 else 'THE MARKS KNOW THE LINES' if O['faint'][2] < .15 else 'PAPYRUS CONFIRMED' if O['faint'][1] > .5 else 'UNSETTLED'; print(W); json.dump(dict(word=W, ratio=O, counts=c.tolist(), places=len(u)), open(f'{HERE}/out/LINES2.json', 'w'), indent=1)
