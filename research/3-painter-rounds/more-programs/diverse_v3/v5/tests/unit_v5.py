"""v5 synthetic checks (made-up shapes, no build): (0) Nb 0, Tm None: draw_paint, draw_shape = v4's dv.py 668b7bfe, generator state too; is_off; (1) donor_only on made-up tiles: donor + neighbour(s) cut by a halo -> the donor alone comes back px for px; ambiguous or unmatched sizes keep the stored outline; (2) Tm: params, and the in-letter effect on a made-up host: paint field constant in the core at m 0, proportional to the host at m 1, same dose at every m."""
import sys, os, types, importlib.util as iu, numpy as np, cv2
from scipy import ndimage as ndi
T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H.replace('/v5', '/v4') + '/tests'); _a = sys.argv; sys.argv = _a[:1]; import synth_turn as ST; sys.argv = _a
def load(n, f): sp = iu.spec_from_file_location(n, f); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
old, new = load('o', f'{T}/dv_668b7bfe.py'), load('n', f'{H}/dv.py'); res = []
def ok(n, c, x=''): res.append(bool(c)); print('PASS' if c else 'FAIL', n, x)
X = types.SimpleNamespace(A_FE3=(0.0647, 0.1040, 0.1243, 0.1040), OFF_FE3=(-1, 0, 1, 2), M_FE2=0.76, XS_FE=(-7, -5, -3, -1, 1, 3, 5, 7, 11), YS_FE=(1, .833, .769, .667, .583, .500, .389, .269, 0), REACH_FE2=11); X.w_fe = lambda K: old.w_dv(K, 1.0000001, X)
r = np.random.default_rng(5); L = []
while len(L) < 60:
    k = new.own_comp(ST.draw(ST.shape(r, ('strokes', 'blob')[len(L) % 2]), 0, 1, (79.5, 79.5)))
    if k.sum() >= 150 and not (k[:20].any() or k[-20:].any() or k[:, :20].any() or k[:, -20:].any()): L.append(k)
M = [cv2.dilate(k.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) for k in L]; lab = np.stack(L).astype(np.uint8); its = [np.array([i]) for i in range(60)]; D = dict(old.OFF, SP={'edges': [0, 1], 'share': [1]}, SS=.1, SR=30., SW=3., Ro=1., Tv=.2); same = True
for q in range(200):
    a, b = np.random.default_rng(q), np.random.default_rng(q); x, y = old.draw_shape(a, D, lab, lambda i: M[i], None, 0, 60, items=its), new.draw_shape(b, dict(new.OFF, **D), lab, lambda i: M[i], None, 0, 60, items=its); same &= x[0] == y[0] and np.array_equal(x[1], y[1]) and x[3:] == y[3:] and old.draw_paint(a, D, X) == new.draw_paint(b, dict(new.OFF, **D), X) and a.bit_generator.state == b.bit_generator.state
ok('0 dials off = v4 (200 draws, generator state too)', same); ok('0 only Nb, Ct, Tm are new', set(new.OFF) - set(old.OFF) == {'Nb', 'Ct', 'Tm'} and new.is_off(dict(new.OFF)) and not new.is_off(dict(new.OFF, Nb=1)) and not new.is_off(dict(new.OFF, Tm=.5)))
S, n_, W = [], [], []
for i in range(300):          # donor + 1-2 neighbours at >= 8 px, all cut to the donor's halo (12 px), as the painter stores them
    d = L[int(r.integers(60))]; dist = ndi.distance_transform_edt(~d); st_ = d.copy()
    for _ in range(int(r.integers(1, 3))): nb = np.roll(L[int(r.integers(60))], (int(r.integers(-45, 46)), int(r.integers(-45, 46))), (0, 1)); st_ |= nb & (dist >= 8) & (dist <= 20)
    S.append(st_); n_.append(int(d.sum())); W.append(d)
o, _, c = new.donor_only(np.stack(S).astype(np.uint8), np.array(n_)); got = np.array([np.array_equal(a == 1, w) for a, w in zip(o, W)]); had = np.array([s.sum() != n for s, n in zip(S, n_)]); kept = np.array([np.array_equal(a == 1, s) for a, s in zip(o, S)])
ok('1 donor back px for px, else the stored outline', got[had].mean() > .95 and (got | kept).all(), f'{had.sum()} tiles with neighbour ink: donor alone in {got[had].sum()}, kept as stored {(kept & had & ~got).sum()}; {c}')
g = np.zeros((160, 160), bool); g[60:80, 60:75] = 1; f = g.copy(); f[60:80, 79:84] = 1; f[60:90, 100:130] = 1; t = g.copy(); t[100:120, 60:75] = 1          # t: two pieces of the donor's own size = ambiguous
o, _, c = new.donor_only(np.stack([f, f, t]).astype(np.uint8), np.array([g.sum(), 7, g.sum()])); ok('1 small donor found beside a larger neighbour; unmatched and ambiguous sizes keep the stored outline', np.array_equal(o[0] == 1, g) and np.array_equal(o[1] == 1, f) and np.array_equal(o[2] == 1, t) and c['cleaned'] == c['largest_piece_changed'] == 1 and c['not_identified'] == 2, str(c))
e = np.zeros((160, 160), bool); e[0:30, 60:80] = 1; e2 = e.copy(); e2[40:60, 60:80] = 1; w = np.zeros((160, 160), bool); w[20:50, 0:20] = 1          # a donor cut off by the window's top edge (its count leaves out 3 rows), with and without a neighbour; one cut by the tile only (full count)
o, cu, c = new.donor_only(np.stack([e, e2, w, g]).astype(np.uint8), np.array([27 * 20, 27 * 20, 600, g.sum()])); ok('1b cut-off donors found and flagged, whole ones not', np.array_equal(o[0] == 1, e) and np.array_equal(o[1] == 1, e) and cu.tolist() == [True, True, True, False] and c['by_edge_rule'] == 2 and c['not_identified'] == 0, str(c))
B = r.integers(60, 200, (12, 160, 160)).astype(np.uint8); K = np.zeros((160, 160), np.uint8); cv2.circle(K, (80, 80), 26, 1, -1); K = K.astype(bool); m = cv2.dilate(K.astype(np.uint8), np.ones((23, 23), np.uint8)).astype(bool); core = ndi.distance_transform_edt(K) > 8; F = {}
for t in (None, 0., .38, .76, 1.): F[t] = new.fe3_dv(B, 1.3, m, 4, K, new.draw_paint(np.random.default_rng(0), dict(new.OFF, Tm=t), X), X)[5]
dose = [float(F[t].sum() / F[None].sum()) for t in F]; ok('2 Tm .76 = off; dose equal at every Tm', np.array_equal(F[.76], F[None]) and max(abs(np.array(dose) - 1)) < 1e-9, str([round(x, 4) for x in dose])); ok('2 Tm 0 flat in the core, Tm 1 proportional to the host', np.ptp(F[0.][core]) < 1e-9 and np.ptp(F[1.][core] / B[5][core]) < 1e-9)
sd = {t: float(np.std((B[5] + F[t])[core]) / np.std(B[5][core].astype(float)) - 1) for t in F}; ok('2 in-core spread added grows with Tm', sd[0.] < 1e-6 < sd[.38] < sd[.76] < sd[1.], str({k: round(v, 3) for k, v in sd.items()})); print(sum(res), 'of', len(res), 'PASS')
