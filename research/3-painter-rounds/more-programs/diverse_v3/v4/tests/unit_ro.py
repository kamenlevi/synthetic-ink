"""lab diverse v4/tests/unit_ro.py: synthetic checks of dial Ro (no real letter, no build). (0) Ro 0: transform and draw_shape bitwise = v2's dv.py 583b2956, same generator state after; (1) Ro acts only when there is a turn or a scale;
(2) dv.transform with Ro = tests/synth_turn.py's method c<Ro> (the one chosen there), px for px; (3) the halo still holds the letter; (4) a dials file without Ro = off; (5) made-up letters: area and turn cost."""
import sys, os, json, importlib.util as iu, numpy as np, cv2
T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T)
def load(n, f): sp = iu.spec_from_file_location(n, f); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
old, new, ST = load('o', f'{T}/dv_583b2956.py'), load('n', f'{H}/dv.py'), load('st', f'{T}/synth_turn.py'); res = []
def ok(n, c, x=''): res.append(bool(c)); print('PASS' if c else 'FAIL', n, x)
r = np.random.default_rng(21); L = []
while len(L) < 80:
    k = ST.draw(ST.shape(r, ('strokes', 'blob', 'bite', 'fine')[len(L) % 4]), 0, 1, (79.5, 79.5))
    if k.sum() >= 150 and not (k[:14].any() or k[-14:].any() or k[:, :14].any() or k[:, -14:].any()): L.append(k)
M = [cv2.dilate(k.astype(np.uint8), np.ones((17, 17), np.uint8)).astype(bool) for k in L]; eq = lambda a, b: (a is None and b is None) or (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]); P = [(float(np.exp(r.uniform(-.1, .1))), float(r.uniform(-30, 30)), float(r.uniform(-3, 3))) for _ in L]
ok('0 transform, Ro 0 = v2 (80 letters)', all(eq(old.transform(k, m, *p), new.transform(k, m, *p, ro=0.0)) for k, m, p in zip(L, M, P)))
ok('0 the same with the Wa warp on', all(eq(old.transform(k, m, *p, warp=(5, 1., 8.)), new.transform(k, m, *p, warp=(5, 1., 8.))) for k, m, p in zip(L, M, P)))
lab = np.stack([np.where(k, 1, 0) for k in L]).astype(np.uint8); its = [np.array([i]) for i in range(80)]; D = dict(old.OFF, SP={'edges': [0, 1], 'share': [1]}, SS=.1, SR=30., SW=3.); same = True; ro_diff = 0
for q in range(300):
    a, b, c = (np.random.default_rng(q) for _ in range(3)); x, y, z = old.draw_shape(a, D, lab, lambda i: M[i], None, 0, 60, items=its), new.draw_shape(b, dict(new.OFF, **D), lab, lambda i: M[i], None, 0, 60, items=its), new.draw_shape(c, dict(new.OFF, **dict(D, Ro=1.0)), lab, lambda i: M[i], None, 0, 60, items=its)
    same &= a.bit_generator.state == b.bit_generator.state and x[0] == y[0] and np.array_equal(x[1], y[1]) and np.array_equal(x[2], y[2]) and x[3:] == y[3:]; ro_diff += not np.array_equal(x[1], z[1]); same &= x[4] == z[4] and x[0] == z[0]
ok('0 draw_shape, Ro 0 = v2 (300 draws, generator state too); Ro 1 keeps donor and turn', same, f'outlines changed by Ro 1: {ro_diff} of 300')
ok('1 no turn, no scale: Ro does nothing', all(eq(new.transform(k, m, 1, 0, 1.2, ro=1.), old.transform(k, m, 1, 0, 1.2)) for k, m in zip(L, M)))
bad = 0
for k, m, p in zip(L, M, P):
    ys, xs = np.nonzero(k); c = (float(xs.mean()), float(ys.mean())); t = ST.turn(k, cv2.getRotationMatrix2D(c, p[1], p[0]), 'c1.0'); o = new.transform(k, m, p[0], p[1], 0, ro=1.0); C = np.zeros((480, 480), bool); C[o[2][0]:o[2][0] + o[0].shape[0], o[2][1]:o[2][1] + o[0].shape[1]] = o[0]; bad += int((C[160:320, 160:320] != t).sum())
ok("2 = synth_turn's c1.0", bad <= 5, f'{bad} px differ over 80 letters (centre offset 160 px: rounding only)')
def inside(o): y, x = o[2]; return o[1][y:y + o[0].shape[0], x:x + o[0].shape[1]][o[0]].all()
ok('3 halo holds the letter', all(inside(new.transform(k, m, *p, ro=1.)) for k, m, p in zip(L, M, P)))
ok('4 Ro off by default, is_off, in V3KEYS', new.OFF['Ro'] == 0 and new.is_off(dict(new.OFF)) and 'Ro' in new.V3KEYS and set(new.OFF) - set(old.OFF) == {'Ro'})
s = lambda o: ST.sol(new.own_comp(o[0])); f = lambda ro: (np.mean([s(new.transform(k, m, 1, p[1], 0, ro=ro)) - ST.sol(new.own_comp(k)) for i, (k, m, p) in enumerate(zip(L, M, P)) if i % 4 < 2]), np.mean([new.transform(k, m, 1, p[1], 0, ro=ro)[0].sum() / k.sum() - 1 for k, m, p in zip(L, M, P)])); a, b = f(0.), f(1.); ok('5 turn cost on strokes + blobs, Ro 0 -> 1', abs(b[0]) < .003 < -a[0] and abs(b[1]) < .01, f'{a[0]:+.4f} -> {b[0]:+.4f}; area {a[1]:+.4f} -> {b[1]:+.4f}')
print(sum(res), 'of', len(res), 'PASS')
