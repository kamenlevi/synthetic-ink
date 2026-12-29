""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, diag_ct2 as Q; from scipy import ndimage as ndi; Q1 = Q.Q1; k_ = [0]
def ok(t, x): k_[0] += 1; print(f'{k_[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
ink = np.exp(-.5 * ((np.arange(17) - 8) / 2.) ** 2); q, pat = Q1.lean(ink), Q.patterns(ink); B1 = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
def pap(r, streak=1.): a = r.standard_normal((17, 160, 160)).astype(np.float32); c = r.standard_normal((160, 160)).astype(np.float32); return .5 * a + 2 * streak * cv2.GaussianBlur(c, (0, 0), sigmaX=1.2, sigmaY=9)[None] + 2 * B1(r.standard_normal((160, 160)).astype(np.float32), 3)[None]
w0 = pap(np.random.default_rng(1)); u = Q.grain(np.tensordot(q[1], w0, 1).astype(np.float32)); ok(f'the grain is found (up and down, {np.round(np.abs(u), 2).tolist()})', abs(u[0]) > .97)
def world(real, painted, n=240, G=24, seed=0, bg=None, raw=None, nb=False):
    r = np.random.default_rng([9, seed]); T = {k: [] for k in Q.KINDS}; b, g = [], []
    for i in range(n):
        t = np.zeros((160, 160), np.uint8); cv2.line(t, (70 + int(r.integers(-9, 9)), 45), (80 + int(r.integers(-20, 20)), 115), 1, 13); K = t > 0; o = np.zeros((160, 160), bool); o[40:120, 112:124] = nb; sd, N = Q1.region(K, ~o); free = ndi.distance_transform_edt(~o) >= 20 if nb else np.ones(K.shape, bool); N = N & free; near = np.indices(K.shape) - ndi.distance_transform_edt(~K, return_distances=False, return_indices=True); s = r.uniform(.7, 1.3); A, B = pap(r), (bg or pap)(r); X = dict(REAL=A + real(K, s, r, A) + (1.5 * ink[:, None, None] * o), USED=B + painted(K, s, r, B), RAW=B + (raw or painted)(K, s, r, B), BLANK=B)
        for k, x in X.items(): x = x.astype(np.float32); T[k].append(Q1.measure(x, K, N, sd, q) | Q.more(x, K, N, sd, near, q, pat, free) | {Q.LAB[0]: {'REAL': .2, 'BLANK': 0.}.get(k, .1) + .01 * r.standard_normal()})
        b.append(i % 3); g.append(i % G)
    return Q.analyse(T, b, g)
def lay(patch=0., spot=0., gap=0., thick=2., shift=0, halo=None, wob=0.):
    def f(K, s, r, P):
        m = K.astype(np.float32); e = m.copy()
        if halo == 'round': e = B1(m, 3)
        if halo == 'grain': e = cv2.GaussianBlur(m, (0, 0), sigmaX=.8, sigmaY=6)
        if patch: z = B1(r.standard_normal((160, 160)).astype(np.float32), 8); e = e * np.clip(1 + patch * z / z.std(), 0, 3)
        if spot: z = B1(r.standard_normal((160, 160)).astype(np.float32), 1.5); e = e + spot * m * (z > 1.9 * z.std())
        if gap: d = B1(np.tensordot(q[1], P, 1).astype(np.float32), 1); e = e * (1 - gap * (d <= np.percentile(d[K], 20)))
        l = np.arange(17)[:, None, None]; c = 8 + shift + (wob * np.sign(np.arange(160)[:, None] - 80) if wob else 0); return 1.5 * s * np.exp(-.5 * ((l - c) / thick) ** 2) * e[None]
    return f
D = lambda O, n, k='USED': O['new'][n][k]['diff']; hit = lambda d: not d[1] <= 0 <= d[2]; plain = lay(); O = world(plain, plain); bad = [n for n in Q.NEW + Q.GROUND if hit(D(O, n))]; ok(f'same ink on both sides: at most 2 of {len(Q.NEW + Q.GROUND)} new lines flagged ({bad})', len(bad) <= 2); ok('ink share in the crop: half is found', hit(D(O, Q.LAB[0])) and abs(D(O, Q.LAB[0])[0] + .1) < .01)
for i, (n, real, pa, sign) in enumerate([('patches', lay(patch=.5), plain, -1), ('spots', lay(spot=1.5), plain, -1), ('gaps', lay(gap=1.), plain, 1), ('depth wobble', lay(wob=2.5), plain, -1), ('thickness in depth', lay(thick=3.5), plain, None), ('halo along - across the grain', lay(halo='grain'), plain, -1), ('halo 2-8 px', lay(halo='round'), plain, -1)]): d = D(world(real, pa, seed=10 + i), n); ok(f'{n}: a real-ink habit the paint lacks is found ({d[0]:+.2f})', hit(d) and (sign is None or np.sign(d[0]) == sign))
O = world(plain, plain, seed=30, bg=lambda r: pap(r, .3)); ok('painted on papyrus without streaks: the ground line says so', hit(D(O, 'ground streaks'))); O = world(plain, plain, seed=31, nb=True); ok('a neighbouring letter 8-20 px away makes no false halo', abs(D(O, 'halo 8-14 px')[0]) < .08 and abs(D(O, 'halo 2-8 px')[0]) < .08)
O = world(plain, lay(shift=-3), seed=32, raw=plain); d = {k: O['old'][k]['depth']['layers_to_move_painted'][0] for k in ('USED', 'RAW')}; ok(f'a fault of the dials is told from a fault of the painter {d}', d == dict(USED=3, RAW=0)); A = {n: O for n in ('ALL', 'painter 0', 'painter 1', 'x', 'y')}; s0 = Q.repeats(A, Q.flat); P = world(plain, plain, seed=33); ok('REPEATS asks for all four groups', ('depth wobble', 'RAW') not in s0 and (Q.LAB[0], 'USED') in s0 and len(Q.repeats(A | {'y': P}, Q.flat)) < len(s0)); Q.show(A | {'y': P}) if '-v' in sys.argv else None
import hashlib; print('ALL', k_[0], 'TESTS PASSED | diag_ct2', hashlib.md5(open(f'{H}/diag_ct2.py', 'rb').read()).hexdigest())
