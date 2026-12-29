"""lab diverse diag_kb.py (for READY-A, the checker 14:5x): on (d)'s draws (k 0..999, pairs as dv_measure views, seed 511), ROUND 2's path (arm U): share of partners whose halo the tile crops, and
k_full / k_R2 (fe3's k over the item's full halo vs Round 2's k over the MOVED, cropped halo). X15._mv is wrapped to capture the partner's E before / after the move; dv.py is not edited. Diagnostic only.
"""
import sys, os, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_measure as DM
dv = DM.dv; out = sys.argv[1]; os.path.exists(out) and sys.exit('exists'); X15 = DM.DR.X15; cap = []; _mv0 = X15._mv
def mv(a, dy, dx, fill):
    o = _mv0(a, dy, dx, fill)
    if np.ndim(a) == 3 and np.asarray(a).dtype == np.float32: cap.append((np.asarray(a), o))
    return o
X15._mv = mv; P = DM.Painter('A', 'DIALS_A_P2.json'); P.set('U'); R = []
for k in range(1000):
    for i in DM.PAIRS if hasattr(DM, 'PAIRS') else (0, 1):
        cap.clear(); e = P.pair(k, i); len(cap) == 1 or sys.exit(f'{k},{i}: {len(cap)} E moves'); E0, E1 = cap[0]
        j = int(e['key'][0]); mb0 = np.unpackbits(P.ink.M[j]).reshape(160, 160).astype(bool); mb = np.asarray(e['mb'], bool)
        kf, kr = dv.k_of(E0, mb0, X15), dv.k_of(E1, mb, X15); R.append(dict(k=k, i=i, crop=int(mb0.sum() - mb.sum()), halo=int(mb0.sum()), k_full=kf, k_r2=kr))
    if k % 100 == 99: print(k + 1, flush=True)
c = np.array([r['crop'] for r in R]); q = np.array([r['k_full'] / r['k_r2'] for r in R if r['k_r2'] != 0 and r['crop'] > 0])
S = dict(pairs=len(R), share_cropped=float((c > 0).mean()), crop_px_median_when_cropped=float(np.median(c[c > 0])), ratio_full_over_r2_cropped=dict(median=float(np.median(q)), p5=float(np.percentile(q, 5)), p95=float(np.percentile(q, 95)), n=len(q)),
         ratio_all=dict(median=float(np.median([r['k_full'] / r['k_r2'] for r in R if r['k_r2']])), p5=float(np.percentile([r['k_full'] / r['k_r2'] for r in R if r['k_r2']], 5)), p95=float(np.percentile([r['k_full'] / r['k_r2'] for r in R if r['k_r2']], 95))))
json.dump(dict(summary=S, rows=R), open(out, 'w')); print(S)
