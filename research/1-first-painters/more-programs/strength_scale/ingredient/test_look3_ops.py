"""C5' of look 3 (PF0_LOOK3.md): label-free tests of ops3.py's in-place edits on synthetic tiles. Writes logs/test_look3_ops.json."""
import json, os, sys, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/vendor'); sys.path.insert(0, HERE)
import numpy as np, cv2
import ops as O, ops3 as E
g = np.random.default_rng(11); R = {}
yy, xx = np.mgrid[:160, :160]; K = ((yy - 80) ** 2 + ((xx - 80) / 3.) ** 2) < 7 ** 2; c = O.Ctx(K); Km, sd = c.Km, c.sd; w = E.feather(Km)
x = cv2.GaussianBlur(g.normal(120, 30, (160, 160, 17)).astype(np.float32), (0, 0), 1.2).transpose(2, 0, 1).copy(); x[:, K] -= 15
ring = E.ring_of(sd, np.ones((160, 160), bool)); NAMES = ('fine_xy', 'mid_xy', 'z_blur', 'z_up', 'z_dn', 'qmatch')
R['ring_px'] = int(ring.sum()); R['km_px'] = int(Km.sum())
R['identity_at_0'] = all(np.array_equal(E.edit(n, x, Km, w, 0., ring), x) for n in NAMES)
R['outside_km_unchanged'] = all(np.array_equal(E.edit(n, x, Km, w, 1., ring)[:, ~Km], x[:, ~Km]) for n in NAMES)
dt = cv2.distanceTransform(Km.astype(np.uint8), cv2.DIST_L2, 5); R['feather'] = bool(w[~Km].max() == 0 and abs(w.max() - 1) < 1e-6 and w[(dt > 0) & (dt <= 1)].max() <= .25 + 1e-6)
q = E.T('qmatch', x, Km, ring); ok_rank = ok_q = True
for l in range(17):
    ok_rank &= bool(np.array_equal(np.argsort(x[l][Km], kind='stable'), np.argsort(q[l][Km], kind='stable')))
    a, r = np.quantile(q[l][Km], (.1, .5, .9)), np.quantile(x[l][ring], (.1, .5, .9)); ok_q &= bool(np.abs(a - r).max() < .02 * (x[l][ring].max() - x[l][ring].min()))
R['qmatch_keeps_ranks'] = ok_rank; R['qmatch_ring_quantiles'] = ok_q
R['qmatch_removes_km_shift'] = bool(abs(q[:, Km].mean() - x[:, ring].mean()) < 1.5 and abs(x[:, Km].mean() - x[:, ring].mean()) > 3)
R['info_stroke_minus_ring_before_after'] = [round(float(x[:, K].mean() - x[:, ring].mean()), 2), round(float(q[:, K].mean() - x[:, ring].mean()), 2)]   # ranks kept: the stroke stays the darkest part of Km
R['z_shift_exact'] = bool(all(np.array_equal(E.T('z_up', x, Km, k=2)[l], x[max(l - 2, 0)]) and np.array_equal(E.T('z_dn', x, Km, k=1)[l], x[min(l + 1, 16)]) for l in range(17)))
zc = np.repeat(x[:1], 17, 0); R['z_blur_constant_kept'] = bool(np.allclose(E.zblur(zc), zc, atol=1e-3))
za = np.stack([x[0] + (20 if l % 2 else -20) for l in range(17)]); R['z_blur_alternating_damped'] = bool(np.abs(E.zblur(za)[3:14] - x[0]).max() < 20 * .25)
def amp(name, lam):
    s = (10 * np.sin(2 * np.pi * xx / lam)).astype(np.float32); t = np.repeat(s[None], 17, 0); o = E.T(name, t, Km)
    return float(np.abs(o[8, 40:120, 40:120]).max() / 10)
A = {f'{n}@{lam}': round(amp(n, lam), 3) for n in ('fine_xy', 'mid_xy') for lam in (3, 12, 60)}; R['band_amplitudes'] = A
R['fine_xy_bands'] = bool(A['fine_xy@3'] < .2 and A['fine_xy@60'] > .95 and A['fine_xy@12'] > .75); R['mid_xy_bands'] = bool(A['mid_xy@12'] < .35 and A['mid_xy@3'] > .7 and A['mid_xy@60'] > .85)   # Gaussian edges are soft: ~11 % goes at 60 px
import ingredient as I
it_at = (0, 0); V = np.clip(np.rint(x), 0, 255).astype(np.uint8); cc = O.Ctx(K, x, x, key=(1,))
e = I.ed(cc, it_at, E.edit('fine_xy', x, Km, w, 1.)); wy, wx, val = e; R['ed_inside_km_only'] = bool(Km[wy, wx].all())
R['all_pass'] = all(v for k, v in R.items() if isinstance(v, bool))
R['code'] = {f: hashlib.md5(open(f'{HERE}/{f}', 'rb').read()).hexdigest() for f in ('ops3.py', 'ops.py', 'test_look3_ops.py')}
json.dump(R, open(f'{HERE}/logs/test_look3_ops.json', 'w'), indent=1); print(json.dumps(R, indent=1))
