"""lab ink0211 labelshift.py: does 0139's ink lie 8 px up and left of its label (lab firstink 05:08)? Second look with other code: lab fine's 242 clear letters (cell 0B's TRAINING half), each outline kept, the papyrus under it moved by d px. d = (dy, dx) positive = the ink lies d px UP and LEFT of the label.
Number: mean inside the outline minus mean in its ring (6-16 px outside, label < 64), layer by layer, in the window's IQR. Named beforehand by lab firstink: d = (8, 8); controls: as it lies, the three other corners, and the same outlines on their near bare spots. No reader, no score. Report-only."""
import os, sys; sys.path.insert(0, 'LABS/ink0211/code'); import r0211b as B, numpy as np; S, F = B.S, B.F; R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); z = np.load(f'{B.B0}/FM_clearS.npz'); G = list(range(-16, 17, 4)); at = {v: i for i, v in enumerate(G)}; O, WN = {0: [], 1: []}, {0: [], 1: []}; M = 82
print('fields', z.files)
for i in np.flatnonzero(z['scroll'].astype(str) == 'PHerc0139'):
    w = str(z['win'][i]); sd = z['sd'][i]; m, s = px.norm_stats(D, [w], {})[0]; k, r = sd <= 0, (sd > 6) & (sd <= 16); T, VV = np.asarray(D.T(w)), D.V(w)
    for j, (y, x) in enumerate(z['yx'][i][:2]):
        if min(y, x) < M or max(y, x) > 1024 - M: continue
        C = np.asarray(VV[:, y - M:y + M, x - M:x + M]).astype(np.float32); t = T[y - 64:y + 64, x - 64:x + 64]; o = np.full((9, 9, 17), np.nan)
        for a in G:
            for b in G:
                V = C[:, M - 64 - a:M + 64 - a, M - 64 - b:M + 64 - b]; q = (V > 0).all(0); I, R = k & q, r & q & (t < 64)
                if I.sum() >= 200 and R.sum() >= 200: o[at[a], at[b]] = (V[:, I].mean(1) - V[:, R].mean(1)) / s
        O[j].append(o); WN[j].append(w)
g = np.random.default_rng(3); sg = lambda w: '_'.join(w.split('_')[:3]); f = lambda v: [round(float(q), 3) for q in v]
def ci(v, u):
    U = np.unique(u); ix = [np.flatnonzero(u == q) for q in U]; b = [np.nanmean(v[np.concatenate([ix[q] for q in g.integers(0, len(U), len(U))])]) for _ in range(3000)]; return f'{np.nanmean(v):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]'
np.savez('LABS/ink0211/out/LABELSHIFT.npz', ink=np.array(O[0]), bare=np.array(O[1]), win=np.array(WN[0]), win_bare=np.array(WN[1]), grid=G)
for j, nm in ((0, 'CLEAR LETTERS'), (1, 'NEAR BARE SPOTS, same outlines')):
    A, u = np.array(O[j]), np.array(WN[j]); gs = np.array([sg(w) for w in u]); c = lambda a, b: A[:, at[a], at[b]]; print(f'\n{nm}: {len(A)} spots, {len(np.unique(u))} windows, {len(np.unique(gs))} segments'); 
    for d in ((0, 0), (4, 4), (8, 8), (12, 12)): print(f'  moved {d}: by layer', f(np.nanmean(c(*d), 0)))
    for ln, L in (('5-7', slice(5, 8)), ('4-8', slice(4, 9)), ('8-12', slice(8, 13))):
        v = lambda a, b: c(a, b)[:, L].mean(1); a8, a0, oth = v(8, 8), v(0, 0), (v(8, -8) + v(-8, 8) + v(-8, -8)) / 3; print(f'  layers {ln}: as it lies {ci(a0, u)} | at 8,8 {ci(a8, u)} | 8,8 minus as it lies: windows {ci(a8 - a0, u)}, segments {ci(a8 - a0, gs)} | minus the other corners {ci(a8 - oth, u)}')
        mp = np.nanmean(A[:, :, :, L].mean(3), 0); b = np.unravel_index(np.nanargmax(mp), mp.shape); print(f'     best of 81 places (chosen after the fact): ({G[b[0]]}, {G[b[1]]}) {np.nanmax(mp):+.3f}'); [print('      dy', f'{G[r]:+3d}', f(mp[r])) for r in range(9)] if ln != '4-8' else None
