"""lab diverse diag_spots.py ((281f) 3 (1), beside): the share of Round 2's FIXED item spots (ink.I ty / tx on the remapped host, every item of the faint bin and of the whole pool) that meet dv.CLEAR's rule
"""
import sys, os, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dv_measure as DM
dv = DM.dv; side, out = sys.argv[1], sys.argv[2]; os.path.exists(out) and sys.exit('exists'); P = DM.Painter(side, f'DIALS_{side}_BASE.json'); s, ink = P.pool, P.ink; I = np.asarray(ink.I); R = []
for i in range(len(I)):
    K = np.asarray(ink.lab[i] == 1)
    if not K.any(): continue
    w = s.ix[ink.w[i]]; ty, tx = int(I[i, 7]), int(I[i, 8]); box = np.asarray(s.lab[w][ty:ty + 160, tx:tx + 160]); ys, xs = np.nonzero(K)
    R.append((int(I[i, 0]), bool(dv.clear_box(dv.hostink(box), ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)), bool((box[K] == 0).all())))
R = np.array(R); S = dict(items=len(R), share_clear_all=float(R[:, 1].mean()), share_clear_faint_bin=float(R[R[:, 0] == 0, 1].mean()), share_blank_under_K=float(R[:, 2].mean()), share_both=float((R[:, 1] & R[:, 2]).mean()), n_faint=int((R[:, 0] == 0).sum()), clear_px=dv.CLEAR, dv_md5=__import__('hashlib').md5(open(dv.__file__, 'rb').read()).hexdigest())
json.dump(S, open(out, 'w'), indent=1); print(S)
