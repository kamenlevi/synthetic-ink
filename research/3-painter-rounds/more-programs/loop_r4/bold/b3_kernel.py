""""""
import sys, csv, json, hashlib, itertools, numpy as np, cv2; from scipy import ndimage as ndi
F = 'LABS/first_painters/'; KT = f'{F}/data/teach/paris4/kits'; R = list(csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')); hb = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 2 == 0; sys.path.insert(0, f'{F}/code/proxy4'); import a3data as A
FITTED = [(0, 1), (0, 2), (0, 3), (1, 0), (2, 0)]; Z, N = 11, 64
def stats_real(P):
    """P (n, 11, 64, 64) high-passed -> the nine correlations"""
    P = P - P.mean((2, 3), keepdims=True); v = (P ** 2).mean(); c = lambda a, b: float((a * b).mean() / v)
    h = lambda k: (c(P[..., k:], P[..., :-k]) + c(P[..., k:, :], P[..., :-k, :])) / 2; d = lambda k: (c(P[..., k:, k:], P[..., :-k, :-k]) + c(P[..., k:, :-k], P[..., :-k, k:])) / 2
    return np.array([h(1), h(2), h(3), c(P[:, 1:], P[:, :-1]), c(P[:, 2:], P[:, :-2]), d(1), d(2), h(4), (c(P[:, 1:, :, 1:], P[:, :-1, :, :-1]) + c(P[:, 1:, 1:], P[:, :-1, :-1])) / 2])
fz, fy, fx = np.meshgrid(np.fft.fftfreq(32), np.fft.fftfreq(64), np.fft.fftfreq(64), indexing='ij'); g = lambda s, z: np.exp(-2 * np.pi ** 2 * (s ** 2 * (fy ** 2 + fx ** 2) + z ** 2 * fz ** 2)); HP = 1 - g(4, 0)
def stats_k(sxy, sz, c):
    G = g(sxy, sz); H = G * (1 + c * (1 - g(2 * sxy, 2 * sz))); a = np.fft.ifftn((H * HP) ** 2).real; a /= a[0, 0, 0]
    return np.array([a[0, 0, 1], a[0, 0, 2], a[0, 0, 3], a[1, 0, 0], a[2, 0, 0], a[0, 1, 1], a[0, 2, 2], a[0, 0, 4], a[1, 0, 1]])
GR = list(itertools.product(np.arange(.3, 2.51, .1), np.arange(.2, 2.51, .1), np.arange(0, 4.01, .25))); T = np.array([stats_k(*q) for q in GR]); out = {}
for s, kit, half in (('A', 'kit_P4A', 'P4B'), ('B', 'kit_P4B', 'P4A')):
    D = A.Data(f'{KT}/{kit}', 0) if any(q['fold'] == 0 for q in json.load(open(f'{KT}/{kit}/MANIFEST_V5.json'))['windows']) else A.Data(f'{KT}/{kit}', 1); S = {True: [], False: []}; rng = np.random.default_rng(4242); nw = {True: set(), False: set()}
    for r in R:
        if r['half'] != half or not hb(r['place'] + 'V4FIT'): continue
        t, P, V = D.T(r['win']), D.P(r['win']), D.V(r['win']); ok = (t < 64) & P; ok &= ndi.distance_transform_edt(ok) >= 8; b = cv2.boxFilter((~ok).astype(np.float32), -1, (N, N), normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)[:-N, :-N]; q = np.argwhere(b < .5); f = hb(r['place'] + 'B3'); n = 0
        for j in rng.permutation(len(q))[:40]:
            y, x = q[j]; v = np.asarray(V[3:14, y:y + N, x:x + N], np.float32)
            if (v == 0).any(): continue
            S[f].append(np.stack([w - cv2.GaussianBlur(w, (0, 0), 4) for w in v])); nw[f].add(r['place']); n += 1
            if n == 6: break
    a, b = (stats_real(np.stack(S[k])) for k in (True, False)); i = int(np.argmin(((T[:, :5] - a[:5]) ** 2).sum(1))); m = T[i]; e = np.abs(m - b); ok = e[:5].mean() <= .05 and e[:5].max() <= .10 and e[5:].mean() <= .05 and e[5:].max() <= .10
    out[s] = dict(sxy=float(GR[i][0]), sz=float(GR[i][1]), c=float(GR[i][2]), fit=a.round(3).tolist(), check=b.round(3).tolist(), kernel=m.round(3).tolist(), passed=bool(ok), patches=[len(S[True]), len(S[False])], places=[len(nw[True]), len(nw[False])])
    print(s, half, 'patches fit / check', out[s]['patches'], 'places', out[s]['places'], 'kernel sxy %.1f sz %.1f c %.2f' % GR[i]); print('  order: 1, 2, 3 px; 1, 2 layers | 1 px diag, 2 px diag, 4 px, 1 px + 1 layer'); [print('  ' + k, np.round(v, 3).tolist()) for k, v in (('fit   ', a), ('check ', b), ('kernel', m), ('miss  ', e))]; print('  fitted: mean miss %.3f max %.3f; unfitted: mean %.3f max %.3f ->' % (e[:5].mean(), e[:5].max(), e[5:].mean(), e[5:].max()), 'PASS' if ok else 'FAIL', flush=True)
json.dump(out, open('B3_KERNEL.json', 'w'), indent=1)
