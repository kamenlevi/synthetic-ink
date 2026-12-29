"""Exploratory numbers behind DESIGN_V5.md (TRAIN windows of pack_v1 and look 1's rows only; CPU; no v4.1 output, no argus3). Nothing here is a result.
1 LEAK: how far beyond the t >= 64 footprint the papyrus still carries the ink's depth profile. Per letter, layer-mean of x in distance bands minus the far band (36-48 px), projected on the bin's mean ink profile (ink minus far band), averaged over letters.
2 SUPPLY: share of letters that keep a legal crop, and share of random spot draws that are blank, for halo radius r. 3 LOSS: share of each loss half that sits in the low-pass (sigma 6) part of the target on blank papyrus.
4 DETECTOR: logistic regression on check.py's ring / band / level statistics, leave-one-surface-component-out, look 1. 5 the end of v4's loss curves."""
import sys, os, json, glob; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cg4, check, read_v41_clean as r; from scipy import ndimage as ndi
S = r.S; COMP = r.COMP; BD = [(0, 5), (5, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 30), (30, 36)]
for f in (0, 1):
    P = cg4.Pack(f'{S}/data/cgen4/pack_v1', f); rng = np.random.default_rng(5); RR = (8, 12, 16, 20, 24); sup = {q: [0, 0, 0] for q in RR}; D = {b: [] for b in cg4.BINS}; far = 0
    for b in cg4.BINS:
        J = P.by[b]; J = rng.permutation(J)[:260]
        for ci in J:
            i, c = int(P.comps[ci, 0]), int(P.comps[ci, 1]); ya, yb, xa, xb = map(int, P.comps[ci, 2:6]); y0, y1, x0, x1 = max(ya - 50, 0), min(yb + 50, 1024), max(xa - 50, 0), min(xb + 50, 1024)
            if (y1 - y0) * (x1 - x0) > 500 * 500: continue
            sl = (slice(y0, y1), slice(x0, x1)); K = P.lab[i][sl] == c; foot = (P.hal[i][sl] == c) | K; d = ndi.distance_transform_edt(~foot); other = cg4.dil((P.t[i][sl] >= 64) & ~foot, 8); ok = P.pap[i][sl] & ~other; x = P.sv[i][(slice(None),) + sl].astype(np.float32); fb = ok & (d > 36) & (d <= 48)
            if fb.sum() < 300 or any((ok & (d > a) & (d <= e)).sum() < 60 for a, e in BD): continue
            m0 = x[:, fb].mean(1); D[b].append((COMP[P.names[i]], x[:, K].mean(1) - m0, np.array([x[:, ok & (d > a) & (d <= e)].mean(1) - m0 for a, e in BD])))
    for b in cg4.BINS:
        if len(D[b]) < 8: print('fold', f, b, 'LEAK letters', len(D[b]), 'too few'); continue
        g = np.array([q[0] for q in D[b]]); K = np.array([q[1] for q in D[b]]); R = np.array([q[2] for q in D[b]])
        def e(j): p = K[j].mean(0); return R[j].mean(0) @ p / (p @ p)
        u = np.unique(g); by = [np.flatnonzero(g == q) for q in u]; B = np.array([e(np.concatenate([by[q] for q in rng.integers(0, len(u), len(u))])) for _ in range(1000)]); lo, hi = np.percentile(B, [2.5, 97.5], 0); v = e(np.arange(len(g)))
        print('fold', f, b, 'LEAK letters', len(g), 'G', len(u), '|', ' '.join(f'{a}-{z}px {v[k]:.2f}[{lo[k]:.2f},{hi[k]:.2f}]' for k, (a, z) in enumerate(BD)), flush=True)
    for q in RR:
        for n in range(150):
            rg = np.random.default_rng([9, n]); b = cg4.BINS[n % 3]; ci = int(rg.choice(P.by[b])); d = None
            i, c = int(P.comps[ci, 0]), int(P.comps[ci, 1]); d = P.pos(rg, comp=ci, r=q, mode='own'); sup[q][0] += d is not None; sup[q][1] += (d is not None and P.blank_for(d['M'], np.random.default_rng([8, n]), 400) is not None); sup[q][2] += 1
    print('fold', f, 'SUPPLY r: legal crop, blank spot found in 400 draws', {q: (round(a / n, 2), round(b / n, 2)) for q, (a, b, n) in sup.items()}, flush=True)
    import torch, cv2; pr = cg4.prior_fit(P, n=100); W = torch.from_numpy(pr['W']); s = [[], []]
    for k in range(60):
        d = P.neg(np.random.default_rng([6, k])); _, med, iqr, F = cg4.prep(d['x'], d['M'], d['T'], d['pap']); y = torch.from_numpy((((d['x'] - med) / iqr - F) / cg4.RS * d['M']).astype(np.float32))[None]; L = torch.from_numpy(np.moveaxis(cv2.GaussianBlur(np.moveaxis(y[0].numpy(), 0, -1), (0, 0), 6), -1, 0))[None]
        for h, (a, z) in enumerate(((L, y), (cg4.color(L, W), cg4.color(y, W)))): s[h].append(float((a ** 2).sum() / (z ** 2).sum()))
    print('fold', f, 'LOSS low-pass share of the target: plain half', round(np.mean(s[0]), 4), 'whitened half', round(np.mean(s[1]), 4), flush=True); del P
Z = {f: r.load(f'{r.L1}/ROWS_{f}.npz') for f in (0, 1)}; V = r.V; print('SC', check.SC)
def auc(a, b): from scipy.stats import rankdata; q = rankdata(np.r_[a, b]); return (q[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / len(a) / len(b)
sc = np.concatenate([Z[f]['sc'] for f in Z]); bs = np.concatenate([Z[f]['bseg'] for f in Z]); st = np.concatenate([Z[f]['st'] for f in Z])
cs = {}
for w, c in COMP.items(): cs.setdefault(w.split('_W')[0].split('_')[-1], c)
g = np.array([cs[b] for b in bs])
def fit(X, y, lam=1.0):
    w = np.zeros(X.shape[1] + 1); A = np.c_[X, np.ones(len(X))]
    for _ in range(30): p = 1 / (1 + np.exp(-A @ w)); R = np.r_[np.full(X.shape[1], lam), 1e-6]; w = w + np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + np.diag(R), A.T @ (y - p) - R * w)
    return w
pos = [i for i in range(len(check.SC)) if (sc[:, V['blank'], i] > 0).all()]; tf = lambda a: np.column_stack([np.log(a[:, i] + 1e-6) if i in pos else a[:, i] for i in range(a.shape[1])])
for v in ('blank0', 'blank0t', 'paste'):
    ok = np.isfinite(sc[:, V[v]]).all(1) & np.isfinite(sc[:, V['blank']]).all(1); A, B, G = tf(sc[ok][:, V[v]]), tf(sc[ok][:, V['blank']]), g[ok]; a = np.zeros(len(G)); b = np.zeros(len(G))
    for q in np.unique(G): tr = G != q; X = np.r_[A[tr], B[tr]]; mu, sd = X.mean(0), X.std(0) + 1e-6; w = fit((X - mu) / sd, np.r_[np.ones(tr.sum()), np.zeros(tr.sum())]); a[~tr], b[~tr] = ((A[~tr] - mu) / sd) @ w[:-1], ((B[~tr] - mu) / sd) @ w[:-1]
    for bn in cg4.BINS + ('all',):
        j = np.arange(len(G)) if bn == 'all' else np.flatnonzero(st[ok] == bn); u = np.unique(G[j]); by = [j[G[j] == q] for q in u]; rg = np.random.default_rng(1); bt = [auc(a[k], b[k]) for k in (np.concatenate([by[q] for q in rg.integers(0, len(u), len(u))]) for _ in range(500))]; print('DETECTOR', v, 'vs untouched', bn, 'n', len(j), 'G', len(u), f'AUC {auc(a[j], b[j]):.3f} [{np.percentile(bt, 2.5):.3f},{np.percentile(bt, 97.5):.3f}]')
for p in sorted(glob.glob(f'{S}/data/cgen4/cloud_out_v1/cgen4/**/train_log.jsonl', recursive=True)):
    L = [json.loads(x) for x in open(p)]; print('CURVE', p.split('/')[-2], {s: {k: round(float(np.mean([q[k] for q in L if s - 1000 < q['step'] <= s])), 4) for k in ('neg', 'pos', 't_hi')} for s in (2000, 4000, 6000, 8000, 9000, 10000)})
