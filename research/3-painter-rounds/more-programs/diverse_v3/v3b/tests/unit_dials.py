"""lab diverse tests/unit_dials.py: synthetic unit checks of the v3 dials (no build, no letters): (0) OFF -> dv_next == dv (draw_paint params + side-stream state, fe3_dv field, transform);
(1) Dg multiplies only offsets >= +1; (2) Sv: mean of ks ~ 1, sd ~ Sv; (3) Hh: ring paint only at sd in (r0, r1], sign follows h; (4) Wa: warp changes K, keeps area within 15 %, Wa -> 0 = identity;
"""
import sys, os, types, json, hashlib, numpy as np, cv2
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H)
import importlib.util as iu
def load(n):
    sp = iu.spec_from_file_location(n, f'{H}/{n}.py' if os.path.exists(f'{H}/{n}.py') else f'{H}/tests/{n}.py'); m = iu.module_from_spec(sp); sp.loader.exec_module(m); return m
old, new = load(os.environ.get('UT_OLD', 'dv_583b2956')), load(os.environ.get('UT_NEW', 'dv'))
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
# (8) v3b: Tm, Fs, DF
sys.path[:0] = ['LABS/difftable']
from scipy import ndimage as ndi
def ref_surface(prof):          # difftable.SurfE.surface, copied text
    v = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0); g = np.diff(v); k = int(np.clip(np.argmax(np.abs(g)), 1, len(g) - 2)); a, b, c = g[k - 1:k + 2]; den = a - 2 * b + c
    return k + .5 + (.5 * (a - c) / den if abs(den) > 1e-9 else 0.)
rg = np.random.default_rng(8); same = True
for _ in range(200):
    B_ = np.clip(rg.normal(100, 30, (17, 1, 1)) + rg.normal(0, 8, (17, 160, 160)), 0, 255).astype(np.uint8); same &= new.surf_e3(B_, K) == int(round(float(ref_surface(B_[:, K].astype(np.float64).mean(1)))))
ok('8 Fs: surf_e3 == difftable E3 (200 random hosts)', same)
KF = np.zeros((160, 160), np.uint8); cv2.circle(KF, (80, 80), 26, 1, -1); KF = KF.astype(bool); mF = cv2.dilate(KF.astype(np.uint8), np.ones((23, 23), np.uint8)).astype(bool)          # a filled letter (K above is a 6 px ring without a core)
pt = new.draw_paint(np.random.default_rng(0), dict(new.OFF, Tm=1.0), X); ft = new.fe3_dv(B, 1.3, mF, 4, KF, pt, X); f1F = new.fe3_dv(B, 1.3, mF, 4, KF, new.draw_paint(np.random.default_rng(0), dict(new.OFF), X), X)
core = cv2.distanceTransform(np.pad(KF, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] > 8
R_ = B[5].astype(float) + ft[5]; ratio = R_[core] / B[5][core].astype(float); ok('8 Tm 1: paint is purely multiplicative in the core (constant ratio)', core.sum() > 100 and np.ptp(ratio) < 1e-9, f'ratio {ratio.mean():.4f}, core px {core.sum()}')
ok('8 Tm 1: same added mean per layer as Tm off (within 2 %)', abs(ft[5].sum() / f1F[5].sum() - 1) < .02, f'{ft[5].sum() / f1F[5].sum():.4f}')
ok('8 Fs / Tm / DF off = off; Fs, Tm on = on', new.is_off(dict(new.OFF)) and not new.is_off(dict(new.OFF, Fs='E3')) and not new.is_off(dict(new.OFF, Tm=1.0)))
lab = np.zeros((60, 160, 160), np.uint8); comp = np.arange(60) // 2; rs = np.random.default_rng(9)
for i in range(60):
    q = lab[i]; cv2.ellipse(q, (80, 80), (int(rs.integers(10, 30)), int(rs.integers(6, 20))), int(rs.integers(0, 180)), 0, 360, 1, -1)
    if comp[i] % 3 == 0: cv2.circle(q, (80, 118 if q[118 - 8:118 + 8, 80].sum() == 0 else 20), 3, 1, -1)
g_ = [np.flatnonzero(comp == u) for u in range(30)]; fl = np.array([new.far_frag(lab[x[0]]) for x in g_])
o_, i_ = new.trim_typical([g_], lab, comp, .2, frag=True); o0, i0 = new.trim_typical([g_], lab, comp, .2); oo, io = old.trim_typical([g_], lab, comp, .2)
ok('8 DF: fragment share kept within 1 component; DT drop count about the same', abs(i_[0]['frag']['share_all'] - i_[0]['frag']['share_kept']) < 1 / 24 + 1e-9 and abs(i_[0]['dropped'] - i0[0]['dropped']) <= 1, f"{i_[0]['frag']} dropped {i_[0]['dropped']} vs {i0[0]['dropped']}; flagged {fl.sum()}")
ok('8 DF off: trim == old', all(np.array_equal(a, b) for a, b in zip(o0[0], oo[0])))
for n_, c, e in res: print(('PASS' if c else 'FAIL'), n_, e)
print('ALL', 'PASS' if all(c for _, c, _ in res) else 'FAIL')
