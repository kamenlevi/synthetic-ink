"""lab learned2 lines3.py: CHECK.md, amendment A2. density of faint pieces by distance to clear ink, against their density in true gaps; and the BESIDE / ALONE flag of the 200 letters"""
import sys; sys.path.insert(0, 'LABS/learned2/code'); from check import *; from scipy import ndimage as ndi
R = Q.donors('B'); st, _, TT, _ = stores(); pl = {r['window']: r['place'] for r in R}; E = [0, 20, 40, 80, 160, 2000]; S = {}; X, M, pk = letters(); dist = np.full(len(pk), np.nan)
for w, p in sorted(pl.items()):
    t = np.array(TT[st[w][1]]); mk = t >= 128; lab, n = ndi.label(mk); ar = np.bincount(lab.ravel(), minlength=n + 1); ids = np.flatnonzero(ar >= 120); ids = ids[ids > 0]; s = S.setdefault(p, np.zeros((2, 5)))
    if not len(ids): continue
    med = ndi.median(t, lab, ids); cl = np.isin(lab, ids[med >= 208]); dc = ndi.distance_transform_edt(~cl) if cl.any() else np.full(t.shape, 999.); s[0] += np.histogram(dc[~cl], np.r_[1e-6, E[1:]])[0] / 1e6; f = med < 208; s[1] += np.histogram(ndi.minimum(dc, lab, ids[f]), E)[0] if f.any() else 0
    for j in np.flatnonzero(M['win'][pk] == w):
        cy, cx = M['yx'][pk[j], 0]; k = np.zeros(t.shape, bool); k[cy - C:cy + C, cx - C:cx + C] = M['K'][pk[j]]; dist[j] = dc[k].min() if not (cl & k).any() else 0
gap = json.load(open(f'{HERE}/out/LINES2.json'))['counts']; gd = gap[1][2] / gap[1][0]; u = list(S); Z = np.stack([S[p] for p in u]); g = np.random.default_rng(885000); f = lambda s: s[1] / np.maximum(s[0], 1e-6); v = f(Z.sum(0)); B = np.array([f(Z[g.integers(0, len(u), len(u))].sum(0)) for _ in range(4000)]); print(f'faint pieces per Mpx in true gaps {gd:.1f}'); O = {}
for i in range(5): O[f'{E[i]}-{E[i + 1]}'] = q = dict(n=int(Z.sum(0)[1, i]), Mpx=float(Z.sum(0)[0, i]), dens=float(v[i]), lo=float(np.quantile(B[:, i], .025)), hi=float(np.quantile(B[:, i], .975)), tied=1 - gd / float(v[i])); print(f'{E[i]}-{E[i + 1]} px from clear ink: {q["n"]} pieces on {q["Mpx"]:.1f} Mpx = {q["dens"]:.1f} [{q["lo"]:.1f}, {q["hi"]:.1f}] per Mpx, tied share {q["tied"]:.2f}')
print('the 200 letters: dist found', int(np.isfinite(dist).sum()), 'BESIDE', int((dist <= 40).sum()), 'ALONE', int((dist > 40).sum()), 'inside clear', int((dist == 0).sum())); np.savez(f'{HERE}/out/GROUP.npz', dist=dist, pk=pk); json.dump(dict(gap=gd, by=O), open(f'{HERE}/out/LINES3.json', 'w'), indent=1)
