"""lab inkphys ownframe.py: the SAME painted letters read in two depth frames: (own) the painter's per-view surface s, i.e. where the paint was put; (efree) the efree surface of the crop's far bare papyrus (= the kind of frame lab diverse's table uses for PAINTED rows, E3).
log K / far-bare, mean over views, o -3..+6, window-cluster bootstrap. No real crops: they carry no per-letter s. P4A hosts only."""
import sys, os, json, numpy as np, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import diff as D1, inkphys_dials as IP
rng = np.random.default_rng(3); out = {}
for n, f in (('v2', 'PAINT_v2c2off_B'), ('v3', 'PAINT_v3cmb7sc_B')):
    z = np.load(f'{H}/out/crops/{f}.npz', allow_pickle=True); d = {k: z[k] for k in ('X', 'K', 'bare', 'other', 'valid', 's', 'host')}; g = d['host'].astype(str); V = {'own': [], 'efree': []}; G = []; dz = []
    for i in range(len(d['X'])):
        X = d['X'][i].astype(np.float64); K = D1.own_comp(d['K'][i]).astype(bool); far = d['valid'][i].astype(bool) & d['bare'][i].astype(bool) & ~d['other'][i].astype(bool) & ~d['K'][i].astype(bool) & (IP.signed_distance(K) >= 12)
        if far.sum() < 200: continue
        fr = X[:, far].mean(1); k = X[:, K].mean(1); e = D1.esurface(fr); s = float(d['s'][i])
        if not np.isfinite(e): continue
        L = np.log(np.maximum(k, 1) / np.maximum(fr, 1)); zz = np.arange(17.)
        for nm, c in (('own', s), ('efree', e)): V[nm].append(np.interp(c + np.arange(-3, 7), zz, L, left=np.nan, right=np.nan))
        G.append(g[i]); dz.append(e - s)
    G = np.array(G); W = np.unique(G); ix = [np.flatnonzero(G == w) for w in W]; R = dict(n=len(G), windows=len(W), efree_minus_own_p10_50_90=np.percentile(dz, [10, 50, 90]).round(2).tolist(), share_within_1_layer=float((np.abs(dz) <= 1).mean()))
    for nm in V:
        A = np.stack(V[nm]); B = np.stack([np.nanmean(A[np.concatenate([ix[j] for j in rng.integers(len(W), size=len(W))])], 0) for _ in range(400)]); R[nm] = dict(mean=np.nanmean(A, 0).round(4).tolist(), se=B.std(0).round(4).tolist())
    out[n] = R; print(n, {k: R[k] for k in R if k not in V}); [print('  ', nm, R[nm]['mean'], 'se', R[nm]['se'][4]) for nm in V]
json.dump(out, open(f'{H}/out/OWNFRAME_P4A.json', 'w'), indent=1); print(hashlib.md5(open(f'{H}/out/OWNFRAME_P4A.json', 'rb').read()).hexdigest())
