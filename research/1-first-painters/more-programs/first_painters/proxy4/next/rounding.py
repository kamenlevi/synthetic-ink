""""""
import json, os, sys, types; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, train3d as T; A, M = T.A, T.M
pack, split, root, c = sys.argv[1:5]; n = int(sys.argv[5]); cg5, px, a2, run = A.frozen(); a = types.SimpleNamespace(pack=pack, ink=root, split=split); D, TU, W, src, ink = T.world(a, px, a2, c, 101, json.load(open(split)), True); dep = np.zeros(17)
for arm in 'WSB':
    ink.by = ink.plain_by; ink.kind = T.G.ARMS[arm]; ink.shuffle = False; R = []
    for j in range(n):
        r = np.random.default_rng([6161, j]); i, e, k, f = ink.use(r, False, px.CMIX); e = np.asarray(e); m = np.unpackbits(ink.M[i]).reshape(160, 160).astype(bool); K = np.unpackbits(ink.K[i]).reshape(160, 160).astype(bool)[m]; h = ink.I[i]; B = np.array(D.V(ink.w[i])[:, h[7]:h[7] + 160, h[8]:h[8] + 160])[:, m].astype(float); got = np.clip(np.rint(B + e), 0, 255) - B; p = e[:, K].mean(1); z = np.argsort(-np.abs(p))[:5]; R.append((int(h[0]), p[z].mean(), got[z][:, K].mean(), e[z][:, K].std(), ink.sc[i]))
    q = np.array([x[:4] for x in R]); sc = np.array([x[4] for x in R]); cut = [0, .5, 1, 2, 4, 8, 99]; print(f'{c} {arm}: uses {n}; paint at the five strongest layers inside the letter, grey values asked: middle {np.median(q[:, 1]):.2f}, 10 % {np.percentile(q[:, 1], 10):.2f}, 90 % {np.percentile(q[:, 1], 90):.2f}')
    for lo, hi in zip(cut, cut[1:]):
        g = (np.abs(q[:, 1]) >= lo) & (np.abs(q[:, 1]) < hi)
        if g.sum() >= 5: print(f'    asked {lo}-{hi}: {g.mean():.2f} of uses, asked {q[g, 1].mean():+.2f}, arrives {q[g, 2].mean():+.2f} = {q[g, 2].sum() / q[g, 1].sum():.2f} of it; spread of the paint inside a layer {q[g, 3].mean():.2f}', flush=True)
