"""lab ink0211 film.py (exploratory, after READ_TWIN): in the 2.4 um scan, does 0139's letter brightness sit as a film on the written face, or run through the sheet?
Letter profile (inside minus ring, minus the same on bare spots) at 2.4 um steps, layers 1 to 13, is fitted by a * (bare sheet's own profile above its floor) + b * (a film: Gaussian at the written face, sd = the scan's depth blur ~ .7 layer) + c. The face = steepest fall of the patch's segment-mean bare profile. Places redrawn, and segments.
Known answers: a planted film and a planted 'whole sheet' come back as such."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np
H = 'LABS/ink0211'; Z = dict(np.load(f'{H}/out/TWIN.npz')); ok = (Z['scroll'] == 'PHerc0139') & (Z['shift'][:, :2, 0].min(1) >= .6); p = Z['prof'][ok]; dz = Z['shift'][ok][..., 1]; place = Z['place'][ok]; seg = np.array([w.split('_')[2] for w in Z['win'][ok]]); NZ = 109; ax = np.arange(1, 13.01, .25); Q = np.full(p.shape[:3] + (len(ax),), np.nan)
for i in range(len(p)):
    for a in range(4): pos = NZ / 2 + (ax + 6 - 13.5 + dz[i, a]) * 9.362 / 2.399 - .5; Q[i, a] = [np.interp(pos, np.arange(NZ), r) if np.isfinite(r).all() else np.full(len(ax), np.nan) for r in p[i, a]]
D = (Q[:, 0, 0] - Q[:, 0, 2]) - np.nanmean(Q[:, 1:, 0] - Q[:, 1:, 2], 1); B = np.nanmean(Q[:, 1:, 0], 1); good = np.isfinite(D).all(1) & np.isfinite(B).all(1); D, B, place, seg = D[good], B[good], place[good], seg[good]
S = np.unique(seg); bas = {}
for s in S:
    b = B[seg == s].mean(0); g = np.gradient(b, ax); k = (ax >= 4) & (ax <= 12); f = ax[k][g[k].argmin()]; bas[s] = (f, b - b.min())
print('segments', len(S), 'letters', len(D), '| written face at layer', {s[2:8] + s[-1]: float(bas[s][0]) for s in S})
def fit(D, w, off=0., sd=.7):
    A, y, W = [], [], []
    for i in np.flatnonzero(w): f, b = bas[seg[i]]; X = np.stack([b, 10 * np.exp(-.5 * ((ax - f - off) / sd) ** 2), np.ones(len(ax))], 1); A.append(X * w[i] ** .5); y.append(D[i] * w[i] ** .5)
    return np.linalg.lstsq(np.concatenate(A), np.concatenate(y), rcond=None)[0]
def show(D, tag, off=0., sd=.7, n=300):
    e = fit(D, np.ones(len(D)), off, sd); g = np.random.default_rng(930400); o = [tag, f'whole sheet a {100 * e[0]:+.0f} % of the sheet', f'film b {10 * e[1]:+.1f} grey at the face']
    for u in (place, seg): k, ix = np.unique(u, return_inverse=True); b = np.array([fit(D, np.bincount(g.integers(0, len(k), len(k)), minlength=len(k))[ix].astype(float), off, sd) for _ in range(n)]); q = np.quantile(b, (.025, .975), 0); o.append(f"{'places' if u is place else 'segments'}: a [{100 * q[0, 0]:+.0f}, {100 * q[1, 0]:+.0f}], b [{10 * q[0, 1]:+.1f}, {10 * q[1, 1]:+.1f}]")
    print(' | '.join(o), flush=True)
show(D, 'REAL')
for off in (-1., 1., 2.): show(D, f'REAL, film moved by {off:+.0f} layer', off, n=100)
show(D, 'REAL, film 1.2 layers thick', 0., 1.2, 100)
film = np.stack([8 * np.exp(-.5 * ((ax - bas[s][0]) / .7) ** 2) for s in seg]); sheet = np.stack([.2 * bas[s][1] for s in seg]); r = np.random.default_rng(3).choice([-1., 1.], len(D))[:, None]          # noise = real residuals with random sign, so no mean effect is left
N = (D - D.mean(0)) * r; show(N, 'nothing planted', n=100); show(N + film, 'a film of +8 planted', n=100); show(N + sheet, 'the whole sheet +20 % planted', n=100)
m = lambda lo, hi: D[:, (ax >= lo) & (ax <= hi)].mean(1); print('outer half of the sheet (layers 3-5.5):', round(float(m(3, 5.5).mean()), 1), '| inner half (5.5-8):', round(float(m(5.5, 8).mean()), 1), '| past the face (9-11):', round(float(m(9, 11).mean()), 1), 'grey')
