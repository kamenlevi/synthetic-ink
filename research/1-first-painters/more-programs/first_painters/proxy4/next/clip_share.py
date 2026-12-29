""""""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, away_spots as AS, train3d as T3; from scipy import ndimage as ndi; from collections import defaultdict
px = T3.A.frozen()[1]; SH = json.load(open(sys.argv[2])); P = AS.cg5.Pack(sys.argv[1], 0, 'train'); R = defaultdict(lambda: np.zeros(6))
for w, n in enumerate(P.names):
    if n in SH['dropped'] or n not in SH['rows']: continue
    v = np.asarray(P.sv[w])[5:12]; b = px.allow_of(P.t[w], np.asarray(P.pap[w]).astype(bool)); lab = np.asarray(P.lab[w]); big = np.flatnonzero(np.bincount(lab.ravel()) >= 100); k = ndi.distance_transform_edt(np.isin(lab, big[big > 0])) >= 3
    for i, m in enumerate((k, b)): x = v[:, m]; R[P.w[w]['sample']][3 * i:3 * i + 3] += ((x == 255).sum(), (x == 0).sum(), x.size)
for s, r in R.items(): print(f'{s}: letters 255 {r[0] / r[2]:.4%}, 0 {r[1] / r[2]:.4%} of {int(r[2])} | bare 255 {r[3] / r[5]:.4%}, 0 {r[4] / r[5]:.4%} of {int(r[5])}')
