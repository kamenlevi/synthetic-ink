"""lab fine targets0139.py: TARGETS_0139.tsv. Clear teacher letters of PHerc0139 in the judge's 47 stock windows, same rows as TARGETS.tsv, beside Paris 4. Letter minus near bare and minus far bare; places redrawn 2 000 x; 'one a piece' = only the first patch of every piece (big pieces gave up to three)."""
import sys, json; sys.argv = ['x']; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; from meas import G; F = 'LABS/fine'
M = dict(np.load(f'{F}/big/FM_clearS.npz')); Z = R.load('S'); m = M['scroll'].astype(str) == 'PHerc0139'; z = {k: v[m] for k, v in Z.items()}; yx, win = M['yx'][m][:, 0], M['win'][m].astype(str)
B = R.Boot(z['place']); P = R.props(z); C = {(r['row'], r['layers']): r for r in json.load(open(f'{R.O}/C_ROWS.json'))}; near = np.zeros(len(win), bool)
for i in range(len(win)): near[i] = any(win[j] == win[i] and abs(yx[j] - yx[i]).max() < 128 for j in range(i))          # overlaps an earlier patch
O = []
for k, v in P.items(): a, f = B(v[:, 0] - v[:, 1]), B(v[:, 0] - v[:, 2:4].mean(1)); s = R.Boot(z['place'][~near])((v[:, 0] - v[:, 1])[~near]); O.append((*k, *a, *f[:3], *s[:3], *C[k]['pooled'][:3], 'SHOWN' if C[k]['shown'] else 'not shown'))
fm = lambda v: f'{v:+.4f}' if isinstance(v, float) else str(v); open(f'{F}/TARGETS_0139.tsv', 'w').write('property\tlayers\t0139_real\tlo\thi\tz\tagainst_far\tfar_lo\tfar_hi\tno_overlap\tno_lo\tno_hi\tParis4_real\tP4_lo\tP4_hi\tP4_effect\n' + ''.join('\t'.join(map(fm, o)) + '\n' for o in sorted(O, key=lambda o: -abs(o[5])))); t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
print(len(win), 'patches,', int((~near).sum()), 'without overlap,', len(set(z['place'])), 'places; rows with |z| >= 3.6:', [(o[0], o[1], round(o[2], 3), round(o[5], 1)) for o in O if abs(o[5]) >= 3.6]); q = P[('a FINE strength', '8-12')]; print('FINE 8-12 without overlapping patches', t(R.Boot(z['place'][~near])((q[:, 0] - q[:, 1])[~near])))
E = [0, 2, 4, 6, 9, 13, 18, 99]; A = np.load(f'{F}/big/F_clearS.npy', mmap_mode='r'); I = np.flatnonzero(m); box = np.zeros((128, 128), bool); box[32:96, 32:96] = True; o = np.full((len(I), 7, 2, 2, 17), np.nan)
for n, i in enumerate(I):
    X = np.array(A[i, :2]); d = -M['sd'][i]
    for a in (0, 1):
        x = np.moveaxis(X[a], 0, -1).astype(np.float32); f = (x - G(x, 2.)) ** 2
        for b in range(7):
            k = (d >= E[b]) & (d < E[b + 1]) & box
            if k.sum() >= 40: o[n, b, a] = f[k].mean(0), x[k].mean(0)
print('px inside | patches | FINE 4-7 | FINE 8-12 | brightness 3-8 | brightness 8-12')
for b in range(7): k = np.isfinite(o[:, b, 0, 0, 0]); BB = R.Boot(z['place'][k]); l = lambda g: .5 * np.log(o[k, b, 0, 0, g[0]:g[1]].mean(-1) / o[k, b, 1, 0, g[0]:g[1]].mean(-1)); g = lambda h: (o[k, b, 0, 1, h[0]:h[1]] - o[k, b, 1, 1, h[0]:h[1]]).mean(-1); print(f'{E[b]}-{E[b + 1]} | {k.sum()} | {t(BB(l((4, 8))))} | {t(BB(l((8, 13))))} | {t(BB(g((3, 9))))} | {t(BB(g((8, 13))))}')
