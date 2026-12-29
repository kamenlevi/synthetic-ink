"""lab inkphys kitframe.py: is the real-vs-table calibration gap a FRAME effect? log K / reference at o -3..+6 in the painter's own frame (kit surface s of the host window, the same value for real and painted in a window) vs the per-crop efree frame.
Two references: far (>= 12 px, bare) and near ring (8-28 px bare clean). Window-cluster bootstrap of the mean. Real, v2, v3, strong. Descriptive."""
import sys, os, json, numpy as np, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import cv2, diff2 as D2, diff as D1, inkphys_dials as IP
F = dict(real='REAL_P4A_c', strong='REALSTRONG_P4A_c', v2='PAINT_v2c2off_B', v3='PAINT_v3cmb7sc_B')
def load(n):
    z = np.load(f'{H}/out/crops/{F[n]}.npz', allow_pickle=True); return {k: z[k] for k in z.files}
D = {n: load(n) for n in F}
smap = {}; multi = 0
for n in ('v2', 'v3'):
    for h, s in zip(D[n]['host'].astype(str), D[n]['s']): smap.setdefault(h, []).append(float(s))
spread = [max(v) - min(v) for v in smap.values()]; S = {h: float(np.median(v)) for h, v in smap.items()}
out = dict(n_windows=len(S), s_range_within_window_max=float(max(spread)), s_values=dict(zip(*[x.tolist() for x in np.unique(list(S.values()), return_counts=True)])), rows={})
rng = np.random.default_rng(3)
for n in F:
    d = D[n]; g = d['host' if 'host' in d else 'win'].astype(str); P = {}; dz = []
    for i in range(len(d['X'])):
        if g[i] not in S: continue
        X = d['X'][i].astype(np.float64); K = D1.own_comp(d['K'][i]).astype(bool); ok = d['valid'][i].astype(bool) & d['bare'][i].astype(bool) & ~d['other'][i].astype(bool) & ~d['K'][i].astype(bool)
        sd = IP.signed_distance(K); far = ok & (sd >= 12); near = ok & (sd >= 8) & (sd <= 28)
        if far.sum() < 200: continue
        s = int(round(S[g[i]])); f = X[:, far].mean(1); k = X[:, K].mean(1)
        for ref, m in (('far', far), ('near', near)):
            if m.sum() < 100: continue
            r = X[:, m].mean(1); v = np.full(10, np.nan)
            for q, o in enumerate(range(-3, 7)):
                if 0 <= s + o < 17 and k[s + o] > 1 and r[s + o] > 1: v[q] = np.log(k[s + o] / r[s + o])
            P.setdefault(ref, []).append((g[i], v))
        dz.append(D2.D1.esurface(f) - s if hasattr(D1, 'esurface') else np.nan)
    R = dict(n=len(P['far']), efree_minus_s=[float(q) for q in np.nanpercentile(np.array(dz, float), [10, 50, 90])])
    for ref, L in P.items():
        gg = np.array([a for a, _ in L]); V = np.stack([b for _, b in L]); W = np.unique(gg); ix = [np.flatnonzero(gg == w) for w in W]
        B = np.stack([np.nanmean(V[np.concatenate([ix[j] for j in rng.integers(len(W), size=len(W))])], 0) for _ in range(400)]); R[ref] = dict(mean=np.nanmean(V, 0).round(4).tolist(), se=B.std(0).round(4).tolist())
    out['rows'][n] = R
print(json.dumps({k: v for k, v in out.items() if k != 'rows'})); print('o      ', list(range(-3, 7)))
for n, R in out['rows'].items():
    print(n, 'n', R['n'], 'efree - s p10/50/90', np.round(R['efree_minus_s'], 2))
    for ref in ('far', 'near'): print('   ', ref, R[ref]['mean'], ' se(o+1)', R[ref]['se'][4])
json.dump(out, open(f'{H}/out/KITFRAME_P4A.json', 'w'), indent=1); print(hashlib.md5(open(f'{H}/out/KITFRAME_P4A.json', 'rb').read()).hexdigest())
