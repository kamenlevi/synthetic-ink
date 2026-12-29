"""lab ink0211 grey.py: 0211's grey profile, layer by layer, against the training papyrus. grey.py measure
0211 = the px the checker's read masks v1 + v2 clear (READMASK_0211_v1 / v2; the same px lab measured for TRAITS_0211.md); all other px are set to 0 on loading; no map, no reader, no label, no picture; only layer quantiles leave this file.
What a reader sees = (value - the window's median) / its IQR over all 17 layers. For every window: 33 quantiles a layer in those units.
out/GREY_0211.npz: q0211 (windows, 17, 33), q0139 (training windows as they are), q0139H (made 0211-like by hostx, setting C)"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, hashlib, numpy as np; H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code')
AR = 'LABS/checks/work/ext2/area0211'; INEF = 'DISK/prizes_renders/SPIRAL/ink/in_ef/render'; S = 448; LV = np.r_[.002, np.linspace(.01, .99, 31), .998]
def quant(X, st=None):
    """X (17, n) -> 33 quantiles a layer, in the window's median / IQR (or in the units the trainer uses for that window)"""
    if st is None: a, m, b = np.percentile(X[:, ::7], [25, 50, 75]); st = m, max(b - a, 1)
    return ((np.quantile(X, LV, axis=1).T - st[0]) / st[1]).astype(np.float32)
def windows0211():
    import zarr
    for v in ('v1', 'v2'):
        z = np.load(f'{AR}/READMASK_0211_{v}.npz'); W = json.loads(str(z['meta']))['windows']
        for w in sorted(W):
            if w not in z.files or z[w].sum() < 2000: continue
            M, m = z[w].astype(bool), W[w]; V = np.asarray(zarr.open(f"{INEF}/{m['turn']}.zarr", mode='r')['0'][3:20, m['r0']:m['r0'] + S, m['c0']:m['c0'] + S]).copy(); V[:, ~M] = 0; yield f'{v}_{w}', m['turn'], V, M & (V > 0).all(0)
def lut(x, qh, q0):
    """x (17, ...) normalised px of a host whose layer quantiles are qh -> the same px with quantiles q0; monotone in every layer; beyond the ends: shifted"""
    o = np.empty_like(x)
    for l in range(17): a = np.maximum.accumulate(qh[l] + 1e-6 * np.arange(33)); o[l] = np.interp(x[l], a, q0[l]) + np.minimum(x[l] - a[0], 0) + np.maximum(x[l] - a[-1], 0)
    return o
def measure():
    import r0211b as B; Z = B.Z; R2, px, a2, torch = Z.S.Q.frozen(); F = Z.F; hs = json.load(open(Z.SD))['windows']; D = R2.A.Data(f'{F}/data/cgen5/pack', 0); q0, t0, q1, q2, w1 = [], [], [], [], []
    for n, t, V, M in windows0211(): q0.append(quant(V[:, M].astype(np.float32))); t0.append(t)
    for w in sorted(hs):
        V, P = np.asarray(D.V(w)), np.asarray(D.P(w)) & (np.asarray(D.T(w)) < 64); q1.append(quant(V[:, P][:, ::5].astype(np.float32))); q2.append(quant(Z.turned(V, hs[w][0])[:, P][:, ::5].astype(np.float32), hs[w][1:])); w1.append(w)
    q0, q1, q2 = map(np.array, (q0, q1, q2)); np.savez(f'{H}/out/GREY_0211.npz', q0211=q0, turn=np.array(t0), q0139=q1, q0139H=q2, win=np.array(w1), levels=LV); r = lambda v: v.round(2).tolist()
    for nm, q in (('0211', q0), ('0139 as it is', q1), ('0139 made 0211-like', q2)): print(f'{nm:20s} {len(q):3d} windows | layer medians', r(np.median(q[:, :, 16], 0)), '| middle half, width', r(np.median(q[:, :, 24] - q[:, :, 8], 0)))
    gap = lambda q: np.abs(np.median(q, 0) - np.median(q0, 0))[:, 1:-1].mean(1); print('mean distance to 0211, IQRs, by layer | as it is', r(gap(q1)), 'mean', gap(q1).mean().round(3), '| 0211-like', r(gap(q2)), 'mean', gap(q2).mean().round(3)); own = np.mean([np.abs(q0[i] - np.median(q0, 0))[:, 1:-1].mean() for i in range(len(q0))]); print('0211 windows among themselves', own.round(3))
    x = np.random.default_rng(1).normal(0, 1, (17, 5000)); qx = np.quantile(x, LV, axis=1).T; y = lut(x, qx, q0[0]); print('known answer: after the map the quantiles are the wanted ones, largest miss', np.abs(np.quantile(y, LV, axis=1).T - q0[0])[:, 1:-1].max().round(4), '| order kept', all((np.diff(y[l][np.argsort(x[l])]) >= -1e-5).all() for l in range(17)))
if __name__ == '__main__': measure()
