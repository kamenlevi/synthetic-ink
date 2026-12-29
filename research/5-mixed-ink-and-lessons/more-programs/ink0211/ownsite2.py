"""lab ink0211 ownsite2.py: where does the extra brightness at layers 0-4 come from? Clear 0139 letters at their own place, no moving: (a) letter inside minus its ring, (b) near bare spots inside minus ring (same outline), (c) random crops round the letter as the trainer draws them (all ink labels in the crop, ring 6-16 px), then the same after hostx. Window IQRs. Report-only"""
import os, sys; sys.path.insert(0, 'LABS/ink0211/code'); import r0211b as B, json, numpy as np, cv2; S, F, Z = B.S, B.F, B.Z; R2, px, a2, torch = S.Q.frozen(); D = R2.A.Data(f'{F}/data/cgen5/pack', 0); z = np.load(f'{B.B0}/FM_clearS.npz'); hs = json.load(open(Z.SD))['windows']; g = np.random.default_rng(1); A, N, C, CH, TP = [], [], [], [], []; f = lambda v: [round(float(x), 3) for x in v]
cache = {}
for i in np.flatnonzero(z['scroll'].astype(str) == 'PHerc0139'):
    w = str(z['win'][i]); sd = z['sd'][i]; m, s = px.norm_stats(D, [w], {})[0]; k, r = sd <= 0, (sd > 6) & (sd <= 16); T = np.asarray(D.T(w))
    if w not in cache: cache[w] = 1; mid = hs[w][0]
    for j, (y, x) in enumerate(z['yx'][i]):
        if y < 64 or x < 64 or y > 960 or x > 960: continue
        V = np.asarray(D.V(w)[:, y - 64:y + 64, x - 64:x + 64]).astype(np.float32); t = T[y - 64:y + 64, x - 64:x + 64]; q = (V > 0).all(0); b = r & q & (t < 64)
        if b.sum() >= 200 and (k & q).sum() >= 200: (A if j == 0 else N).append((V[:, k & q].mean(1) - V[:, b].mean(1)) / s)
    y, x = (int(np.clip(v - 64 + g.integers(-56, 57), 0, 1024 - 128)) for v in z['yx'][i][0]); V = np.asarray(D.V(w)[:, y:y + 128, x:x + 128]); t = T[y:y + 128, x:x + 128]; K = t >= 128; d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); b = (d > 6) & (d <= 16) & (t < 64) & (V > 0).all(0); K &= (V > 0).all(0)
    if 250 <= K.sum() <= 8192 and b.sum() >= 300:
        c = lambda X, s_: (X[:, K].astype(np.float32).mean(1) - X[:, b].astype(np.float32).mean(1)) / s_; C.append(c(V, s)); H = Z.turned(np.pad(V, ((0, 0), (48, 48), (48, 48)), 'reflect'), hs[w][0])[:, 48:-48, 48:-48]; CH.append(c(H, hs[w][2])); TP.append(B.top(B.prof(V, b)))
for nm, v in (('(a) letter minus its ring', A), ('(b) near bare spots, same outline', N), ('(c) as the trainer draws them', C), ('(d) the same, made 0211-like', CH)): v = np.array(v); print(f'{nm:36s} n {len(v):4d}', f(v.mean(0)), '| +- at layer 0, 6:', f((v.std(0) / len(v) ** .5)[[0, 6]]))
print("donors' sheet at layer", {int(a): int(b) for a, b in zip(*np.unique(TP, return_counts=True))}); C, TP = np.array(C), np.array(TP)
for lo, hi in ((2, 4), (5, 8), (9, 11)): q = (TP >= lo) & (TP <= hi); print(f'   sheet at {lo}-{hi}:', q.sum(), f(C[q].mean(0)) if q.any() else '')
