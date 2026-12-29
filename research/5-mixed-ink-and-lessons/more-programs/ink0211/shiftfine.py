"""lab ink0211 shiftfine.py: does 0139's ink have a fine grain after all, once the outline is moved onto it? The look table's '0139 shows none' was measured inside outlines that lie ~8 px beside the ink. lab fine's 242 clear letters (training half), outline kept, papyrus moved under it by d; fine = spread of what a 1.0 px (and 2.0 px) blur takes away, inside the outline, log ratio letter over the mean of its near bare spots at the same move, by layer band. Also brightness in grey. Named beforehand: d = (8, 8) against (0, 0); beside: (8, 0), (-8, -8). No reader, no score. Report-only."""
import sys; sys.path.insert(0, 'LABS/ink0211/code'); import r0211b as B, numpy as np, cv2; S, F = B.S, B.F; R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); z = np.load(f'{B.B0}/FM_clearS.npz'); M = 82; DS = [(0, 0), (8, 8), (8, 0), (-8, -8)]; BD = {'3-7': slice(3, 8), '8-12': slice(8, 13), '13-16': slice(13, 17)}; R, W = [], []
def hp(V, s): return np.stack([l - cv2.GaussianBlur(l, (0, 0), s) for l in V])
for i in np.flatnonzero(z['scroll'].astype(str) == 'PHerc0139'):
    w = str(z['win'][i]); sd = z['sd'][i]; k, r = sd <= 0, (sd > 6) & (sd <= 16); T, VV = np.asarray(D.T(w)), D.V(w); row = []
    for j, (y, x) in enumerate(z['yx'][i]):
        if min(y, x) < M or max(y, x) > 1024 - M: row.append(None); continue
        C = np.asarray(VV[:, y - M:y + M, x - M:x + M]).astype(np.float32); ok = (C > 0).all(0); t = T[y - 64:y + 64, x - 64:x + 64]; H = [hp(C, 1.), hp(C, 2.)]; o = []
        for a, b in DS:
            c = (slice(M - 64 - a, M + 64 - a), slice(M - 64 - b, M + 64 - b)); q = ok[c]; I, G = k & q, r & q & (t < 64); L = lambda X: X[(slice(None),) + c]
            o.append([L(C)[:, I].mean(1) - L(C)[:, G].mean(1), np.log(L(H[0])[:, I].std(1)), np.log(L(H[1])[:, I].std(1))] if I.sum() > 200 and G.sum() > 200 else [np.full(17, np.nan)] * 3)
        row.append(np.array(o))
    n = [v for v in row[1:] if v is not None]
    if row[0] is not None and n: R.append(row[0] - np.nanmean(n, 0)); W.append(w)
R, W = np.array(R), np.array(W); g = np.random.default_rng(6); sg = np.array(['_'.join(w.split('_')[:3]) for w in W]); print(len(R), 'letters,', len(set(W)), 'windows,', len(set(sg)), 'segments; letter minus its near bare spots at the same move')
def ci(v, u): U = np.unique(u); ix = [np.flatnonzero(u == q) for q in U]; b = [np.nanmean(v[np.concatenate([ix[q] for q in g.integers(0, len(U), len(U))])]) for _ in range(3000)]; return np.nanmean(v), *np.percentile(b, [2.5, 97.5])
for m, nm in enumerate(('brightness, grey', 'fine under ~1 px blur, %', 'fine under ~2 px blur, %')):
    e = (lambda v: 100 * (np.exp(v) - 1)) if m else (lambda v: v); print(nm)
    for bn, L in BD.items():
        v = [R[:, d, m][:, L].mean(1) for d in range(4)]; print(f'  layers {bn:6s}', ' | '.join(f'{DS[d]} {e(c[0]):+.1f} [{e(c[1]):+.1f}, {e(c[2]):+.1f}]' for d in range(4) for c in [ci(v[d], W)]), '| 8,8 minus as it lies', '{:+.1f} [{:+.1f}, {:+.1f}]'.format(*(e(np.array(q)) for q in ci(v[1] - v[0], W))), 'segments [{:+.1f}, {:+.1f}]'.format(*(e(np.array(q)) for q in ci(v[1] - v[0], sg)[1:])))
print('brightness by layer, grey: as it lies', np.nanmean(R[:, 0, 0], 0).round(1).tolist(), '| 8,8', np.nanmean(R[:, 1, 0], 0).round(1).tolist())
