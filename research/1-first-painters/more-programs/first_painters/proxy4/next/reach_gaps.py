""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, away_spots as AS, detail_ct as DC, train3d as T3; from collections import defaultdict
px = T3.A.frozen()[1]; SH = json.load(open(sys.argv[2])); keep = {n for n in SH['rows'] if n not in SH['dropped']}; cg5 = AS.cg5; P = cg5.Pack(sys.argv[1], 0, 'train'); R = defaultdict(list)
for w, n in enumerate(P.names):
    if n not in keep: continue
    v = np.asarray(P.sv[w])[5:12]; pap = np.asarray(P.pap[w]).astype(bool); allow = px.allow_of(P.t[w], pap); sc = P.w[w]['sample']
    for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
        d = P.pos(np.random.default_rng([8101, 0, j]), comp=j, r=cg5.R_APPLY, mode='own')
        if d is None: continue
        K = d['K'].astype(bool); sd = AS.sdist(K); at = (int(d['y0']), int(d['x0']))
        if (sd <= -3).sum() < 60: continue
        kp = float(pap[at[0]:at[0] + 160, at[1]:at[1] + 160][K].mean()); SP = dict(letter=[at], matched=AS.spots(P, w, K, sd, kp, np.random.default_rng([8102, 0, j]), 1500), near=DC.near(K, at, allow, np.random.default_rng([8103, 0, j])))
        if not SP['matched'] or not SP['near']: continue
        for k, S in SP.items():
            y, x = S[0]; q = v[:, y:y + 160, x:x + 160] == 0; o = ~pap[y:y + 160, x:x + 160]; R[sc, k].append([f(m) for m in (sd <= 10, sd <= 22) for f in (lambda m: q[:, m].mean(), lambda m: o[m].mean())])
for (s, k), r in sorted(R.items()): r = np.array(r); print(f'{s} {k:8s} {len(r):5d}: within 13 px of the core: empty {r[:, 0].mean():.4%} (1 % or more: {(r[:, 0] >= .01).sum()}), off papyrus {r[:, 1].mean():.3%} | within 25 px: empty {r[:, 2].mean():.4%} (1 % or more: {(r[:, 2] >= .01).sum()}), off papyrus {r[:, 3].mean():.3%}')
