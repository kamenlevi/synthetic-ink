"""rim.py (lab inkspec): share of each window's scored letter px (in the squares) that lie within 24 / 48 px of papyrus missing from the scan; from scan and labels alone."""
from where import *
W, S = Q.windows(), Q.squares(); o = {}
for w in W:
    v = Q.layers(w); d = cv2.distanceTransform(np.pad(~(v == 0).all(0), 1, constant_values=True).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]; I = Q.cut(w, 'ink', S[w['win']]); e = np.stack([d[y:y + N, x:x + N] for y, x in S[w['win']]])[I]; o.setdefault((w['scroll'], w['place']), []).append((len(e), (e <= 24).sum(), (e <= 48).sum()))
r = sorted(((np.sum([q[1] for q in x]) / np.sum([q[0] for q in x]), np.sum([q[2] for q in x]) / np.sum([q[0] for q in x]), sum(q[0] for q in x), k) for k, x in o.items()), reverse=True); [print(f'{k[0]} {k[1]}: {n} letter px, {a:.0%} within 24 px of missing papyrus, {b:.0%} within 48') for a, b, n, k in r[:6]]
z = np.load(f'{O_}/WHERE_OURREADER2_5001.npz'); sc, pl, A = z['sc'], z['place'], z['A']
for t in ('0343P',): k = sc == t; q = k & (pl != 'PLACE'); print(t, 'as it is: Lector %.3f, RALLP_S %.3f | without _22: %.3f, %.3f' % (A[k, 0].mean(), A[k, 1].mean(), A[q, 0].mean(), A[q, 1].mean()))
print('RIM DONE', flush=True)
