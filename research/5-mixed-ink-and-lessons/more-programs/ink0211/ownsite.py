"""lab ink0211 ownsite.py: the 242 clear 0139 letters AT THEIR OWN PLACE: inside minus 6-16 px surroundings, by layer, minus the same outline on near bare spots (lab fine's), in the window's IQR; no moving, no 0211-like papyrus. Report-only"""
import os, sys; sys.path.insert(0, 'LABS/ink0211/code'); import r0211b as B, numpy as np; S, F = B.S, B.F; R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); z = np.load(f'{B.B0}/FM_clearS.npz'); O, P, G = [], [], []
for i in np.flatnonzero(z['scroll'].astype(str) == 'PHerc0139'):
    w = str(z['win'][i]); sd, bad = z['sd'][i], z['bad'][i]; m, s = px.norm_stats(D, [w], {})[0]; k, r = sd <= 0, (sd > 6) & (sd <= 16); v = []
    for j, (y, x) in enumerate(z['yx'][i]):
        if y < 64 or x < 64 or y > 960 or x > 960: v.append(None); continue
        V = np.asarray(D.V(w)[:, y - 64:y + 64, x - 64:x + 64]).astype(np.float32); t = np.asarray(D.T(w)[y - 64:y + 64, x - 64:x + 64]); q = (V > 0).all(0); b = r & q & (t < 64); v.append((V[:, k & q].mean(1) - V[:, b].mean(1)) / s if b.sum() >= 200 and (k & q).sum() >= 200 else None)
    if v[0] is not None and any(u is not None for u in v[1:]): O.append(v[0] - np.mean([u for u in v[1:] if u is not None], 0)); P.append(str(z['place'][i])); G.append(s)
O, P = np.array(O), np.array(P); K, ix = np.unique(P, return_inverse=True); g = np.random.default_rng(930960); T = np.array([np.bincount(g.integers(0, len(K), len(K)), minlength=len(K))[ix] for _ in range(4000)], float); b = T @ O / T.sum(1, keepdims=True); f = lambda v: [round(float(x), 3) for x in v]
print(len(O), 'letters', len(K), 'places | own place minus near bare spots, by layer, IQRs', f(O.mean(0)), '| lower', f(np.quantile(b, .025, 0)), '| upper', f(np.quantile(b, .975, 0)), '| one IQR = grey, median', round(float(np.median(G)), 1))
