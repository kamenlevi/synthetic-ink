""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, away_spots as AS, detail_ct as DC, train3d as T3; from collections import defaultdict
px = T3.A.frozen()[1]; SH = json.load(open(sys.argv[2])); keep = {n for n in SH['rows'] if n not in SH['dropped']}; cg5 = AS.cg5
for fold in (0, 1):
    P = cg5.Pack(sys.argv[1], fold, 'train'); R = defaultdict(list)
    for w, n in enumerate(P.names):
        v = np.asarray(P.sv[w]); lab = np.asarray(P.lab[w]); pap = np.asarray(P.pap[w]).astype(bool); z = v == 0
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            m = lab == int(P.comps[j, 1]); q = m & pap; R[P.w[w]['sample']].append((z[:, m].mean(), z[:, q].mean() if q.sum() >= 100 else np.nan, (~pap[m]).mean()))
    for s, r in R.items(): r = np.array(r, float); u = r[~np.isnan(r[:, 1])]; print(f'fold {fold} {s}: {len(r)} components; whole: >= 1 % empty {(r[:, 0] >= .01).sum()}, mean {r[:, 0].mean():.3%} | on papyrus (100 px+): {len(u)} letters, >= 1 % empty {(u[:, 1] >= .01).sum()}, mean {u[:, 1].mean():.4%}, largest {u[:, 1].max():.2%}')
    if fold: break
    U = defaultdict(list)
    for w, n in enumerate(P.names):
        if n not in keep: continue
        v = np.asarray(P.sv[w])[5:12]; pap = np.asarray(P.pap[w]).astype(bool)
        for j in map(int, np.flatnonzero(P.comps[:, 0] == w)):
            d = P.pos(np.random.default_rng([8101, 0, j]), comp=j, r=cg5.R_APPLY, mode='own')
            if d is None: continue
            K = d['K'].astype(bool); core = AS.sdist(K) <= -3; y, x = int(d['y0']), int(d['x0'])
            if core.sum() < 60: continue
            q = v[:, y:y + 160, x:x + 160][:, core]; U[P.w[w]['sample']].append(((q == 0).mean(), pap[y:y + 160, x:x + 160][K].mean()))
    for s, r in U.items(): r = np.array(r); print(f'   step 1 candidates {s}: {len(r)} letters, empty px in the core {r[:, 0].mean():.4%}, letters >= 1 % {(r[:, 0] >= .01).sum()}; papyrus share of the outline, smallest {r[:, 1].min():.3f}')
