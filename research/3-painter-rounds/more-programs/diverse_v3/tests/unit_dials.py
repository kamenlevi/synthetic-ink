"""lab diverse tests/unit_dials.py: synthetic unit checks of the v3 dials (no build, no letters): (0) OFF -> dv_next == dv (draw_paint params + side-stream state, fe3_dv field, transform);
(1) Dg multiplies only offsets >= +1; (2) Sv: mean of ks ~ 1, sd ~ Sv; (3) Hh: ring paint only at sd in (r0, r1], sign follows h; (4) Wa: warp changes K, keeps area within 15 %, Wa -> 0 = identity;
"""
import sys, os, types, json, hashlib, numpy as np, cv2
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import importlib.util as iu
def load(n):
    sp = iu.spec_from_file_location(n, f'{H}/{n}.py' if os.path.exists(f'{H}/{n}.py') else f'{H}/tests/{n}.py'); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
old, new = load(os.environ.get('UT_OLD', 'dv_dtonly_28f31321')), load(os.environ.get('UT_NEW', 'dv_next'))
X = types.SimpleNamespace(A_FE3=(0.0647, 0.1040, 0.1243, 0.1040), OFF_FE3=(-1, 0, 1, 2), M_FE2=0.76, XS_FE=(-7, -5, -3, -1, 1, 3, 5, 7, 11), YS_FE=(1, .833, .769, .667, .583, .500, .389, .269, 0), REACH_FE2=11)
X.w_fe = lambda K: old.w_dv(K, 1.0000001, X)
res = []; ok = lambda name, c, extra='': res.append((name, bool(c), extra))
K = np.zeros((160, 160), bool); cv2.circle(K.view(np.uint8), (80, 80), 18, 1, 6); K = K.astype(bool); m = cv2.dilate(K.astype(np.uint8), np.ones((23, 23), np.uint8)).astype(bool)
B = np.random.default_rng(1).integers(60, 200, (12, 160, 160)).astype(np.uint8)
# (0) OFF identity, and v2 paint dials on (Dc, Eb, Tz, Xlam) identical too
for nm, extra in (('OFF', {}), ('v2 paint dials', dict(Dc=20.0, Dq=.3, Eb=.2, Tv=.2, Tz=.4, Xlam=2.0))):
    Do, Dn = dict(old.OFF, **extra), dict(new.OFF, **extra); r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
    po, pn = old.draw_paint(r1, Do, X), new.draw_paint(r2, Dn, X)
    same = po == pn and r1.bit_generator.state == r2.bit_generator.state
    if po['g'] == 1.0: fo, fn = old.fe3_dv(B, 1.3, m, 4, K, po, X), new.fe3_dv(B, 1.3, m, 4, K, pn, X); same = same and np.array_equal(fo, fn)
    ok(f'0 {nm}: new == old (params, rng state, field)', same)
to, tn = old.transform(K, m, 1.05, 12.0, 1.5), new.transform(K, m, 1.05, 12.0, 1.5); ok('0 transform (no warp) identical', all(np.array_equal(a, b) for a, b in zip(to[:2], tn[:2])) and to[2] == tn[2])
ok('0 is_off(OFF)', new.is_off(dict(new.OFF)) and not new.paint_on(dict(new.OFF)) and not new.shape_on(dict(new.OFF)))
# (1) Dg
p = new.draw_paint(np.random.default_rng(0), dict(new.OFF, Dg=3.0), X); ok('1 Dg: offsets >= +1 x 3, others kept', np.allclose(p['A'], (0.0647, 0.1040, 0.1243 * 3, 0.1040 * 3)))
f1 = new.fe3_dv(B, 1.3, m, 4, K, new.draw_paint(np.random.default_rng(0), dict(new.OFF), X), X); f3 = new.fe3_dv(B, 1.3, m, 4, K, p, X)
ok('1 Dg field: layers 5, 6 x 3; 3, 4 unchanged', np.allclose(f3[[3, 4]], f1[[3, 4]]) and np.allclose(f3[[5, 6]], 3 * f1[[5, 6]]))
# (2) Sv
g = np.random.default_rng(3); ks = np.array([new.draw_paint(g, dict(new.OFF, Sv=.3), X)['ks'] for _ in range(20000)]); ok('2 Sv .3: mean ks ~ 1, sd(log) ~ .3', abs(ks.mean() - 1) < .01 and abs(np.log(ks).std() - .3) < .01, f'mean {ks.mean():.4f} sdlog {np.log(ks).std():.4f}')
# (3) halo
ph = new.draw_paint(np.random.default_rng(0), dict(new.OFF, Hh=-.5, Hr0=3.0, Hr1=9.0), X); fh = new.fe3_dv(B, 1.3, m, 4, K, ph, X); d = fh - f1
sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * (~K); ring = (sd > 3) & (sd <= 9)
ok('3 Hh -.5: change only on the ring, negative, on the 4 layers', (np.abs(d[:, ~ring]) < 1e-12).all() and (d[3:7][:, ring] < 0).all() and (np.abs(d[[0, 1, 2, 7, 8, 9, 10, 11]]) < 1e-12).all())
# (4) warp
tw = new.transform(K, m, 1.0, 0.0, 0.0, warp=(7, 2.0, 8.0)); t0 = new.transform(K, m, 1.0, 0.0, 0.0); tz = new.transform(K, m, 1.0, 0.0, 0.0, warp=(7, 1e-9, 8.0))
iou = lambda a, b: (a & b).sum() / (a | b).sum()
def canvas(t):
    C = np.zeros((480, 480), bool); C[t[2][0]:t[2][0] + t[0].shape[0], t[2][1]:t[2][1] + t[0].shape[1]] = t[0]; return C
ok('4 Wa 2: K changed (IoU < .95), area within 15 %', iou(canvas(tw), canvas(t0)) < .95 and abs(tw[0].sum() / t0[0].sum() - 1) < .15, f'IoU {iou(canvas(tw), canvas(t0)):.3f} area ratio {tw[0].sum() / t0[0].sum():.3f}')
ok('4 Wa -> 0: identity', np.array_equal(canvas(tz), canvas(t0)))
# (5) module hooks
mp = 'TMP'; open(mp, 'w').write('def apply(O, **kw):\n    return O * kw.get("f", 2.0)\n'); md = hashlib.md5(open(mp, 'rb').read()).hexdigest()
new.load_mod('SF', dict(path=mp, md5=md, args=dict(f=2.0))); ps = dict(new.draw_paint(np.random.default_rng(0), dict(new.OFF), X), sf=True); ok('5 SF planted x2 doubles the field', np.allclose(new.fe3_dv(B, 1.3, m, 4, K, ps, X), 2 * f1))
try: new.load_mod('TX', dict(path=mp, md5='0' * 32)); ok('5 md5 mismatch refused', False)
except AssertionError: ok('5 md5 mismatch refused', True)
# (6) polarity
pp = new.draw_paint(np.random.default_rng(0), dict(new.OFF, Pm=-0.5), X); ok('6 Pm -.5: field = -.5 x the bright field', np.allclose(new.fe3_dv(B, 1.3, m, 4, K, pp, X), -.5 * f1))
g = np.random.default_rng(4); pv = np.array([new.draw_paint(g, dict(new.OFF, Pm=0.0, Pw=.3), X)['pol'] for _ in range(5000)]); ok('6 Pw .3 about 0: uniform [-.3, .3]', abs(pv.mean()) < .01 and pv.min() >= -.3 and pv.max() <= .3 and pv.std() > .16, f'mean {pv.mean():.4f} sd {pv.std():.4f}')
ok('6 Pm 1 Pw 0 = off', new.is_off(dict(new.OFF, Pm=1.0, Pw=0.0)))
# (7) strength compression
pc = new.draw_paint(np.random.default_rng(0), dict(new.OFF, Sc=0.5), X); fa = new.fe3_dv(B, 1.6, m, 4, K, pc, X); fb = new.fe3_dv(B, 1.3, m, 4, K, new.draw_paint(np.random.default_rng(0), dict(new.OFF), X), X)
ok('7 Sc .5: k 1.6 paints like k 1.3', np.allclose(fa, fb)); ok('7 Sc 1 = off', new.is_off(dict(new.OFF, Sc=1.0)))
for n_, c, e in res: print(('PASS' if c else 'FAIL'), n_, e)
print('ALL', 'PASS' if all(c for _, c, _ in res) else 'FAIL')
