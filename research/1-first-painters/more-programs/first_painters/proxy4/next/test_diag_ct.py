""""""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, diag_ct as Q; k_ = [0]
def ok(t, x): k_[0] += 1; print(f'{k_[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
ink = np.exp(-.5 * ((np.arange(17) - 7) / 2.) ** 2); q = Q.lean(ink); ok('depth weights: unit length, the 5 far layers hold the least ink', abs((q[0] ** 2).sum() - 1) < 1e-5 and set(np.flatnonzero(q[1])) <= {0, 1, 2, 13, 14, 15, 16, 12})
def pap(r): a = r.standard_normal((17, 160, 160)).astype(np.float32); s = Q.blur(r.standard_normal((1, 160, 160)).astype(np.float32), 3); return a * .5 + 3 * s + .5 * Q.blur(r.standard_normal((17, 160, 160)).astype(np.float32), 2)
def world(real, painted, n=240, G=24, seed=0):
    r = np.random.default_rng([8, seed]); T = {k: [] for k in ('REAL', 'PAINTED', 'BLANK')}; b, g = [], []
    for i in range(n):
        t = np.zeros((160, 160), np.uint8); cv2.line(t, (70 + int(r.integers(-9, 9)), 45), (80 + int(r.integers(-20, 20)), 115), 1, 13); K = t > 0; sd, N = Q.region(K, np.ones((160, 160), bool)); s = r.uniform(.6, 1.4); B, A = pap(r), pap(r)
        T['REAL'].append(Q.measure(A + real(K, s, r), K, N, sd, q)); T['PAINTED'].append(Q.measure(B + painted(K, s, r), K, N, sd, q)); T['BLANK'].append(Q.measure(B, K, N, sd, q)); b.append(i % 3); g.append(i % G)
    return Q.analyse(T, b, g)
def lay(K, s, shift=0, rough=0., soft=0., flat=False):
    def f(r): m = K.astype(np.float32); m = Q.blur(m[None], soft)[0] if soft else m; m = m * (1 + rough * np.clip(Q.blur(r.standard_normal((1, 160, 160)).astype(np.float32), 1)[0] * 3, -2, 2)) if rough else m; return (1. if flat else s) * 1.5 * np.roll(ink, shift)[:, None, None].astype(np.float32) * m[None]
    return f
same = lambda K, s, r: lay(K, s, rough=.5)(r); O = world(same, same); f = [n for n, x in O['lines'].items() if x['different']]; ok(f'same ink on both sides: at most 2 of {len(Q.SCAL)} lines cry different ({f})', len(f) <= 2); ok('its depth needs no move, spread ratio near 1', O['depth']['layers_to_move_painted'][0] == 0 and .85 < O['depth']['spread_between_letters_painted_over_real'][0] < 1.15); ok('its edges agree', sum(not x[1] <= 0 <= x[2] for x in O['edge']['shape_diff']) <= 2)
fa = np.mean([x['control_false_alarms'] for x in O['lines'].values()]); ok(f'false alarms between real halves stay low ({fa:.0%})', fa < .15)
O = world(same, lambda K, s, r: lay(K, s)(r), seed=1); L = O['lines']; ok('smooth painted ink: fine texture at the ink depth found missing', L['texture ink depth 1-2 px']['different'] and L['texture ink depth 1-2 px']['diff'][0] < 0); ok('and its strength still agrees', not L['strength']['different'])
O = world(same, lambda K, s, r: lay(K, s, rough=.5, flat=True)(r), seed=2); ok('every painted letter equally strong: the spread between letters is found smaller', O['lines']['strength']['spread_different'] and O['lines']['strength']['spread_painted'][0] < .5 * O['lines']['strength']['spread_real'][0] and O['depth']['spread_between_letters_painted_over_real'][0] < .8)
O = world(same, lambda K, s, r: lay(K, s, shift=2, rough=.5)(r), seed=3); ok('painted ink 2 layers too deep: told to move by -2', O['depth']['layers_to_move_painted'] == [-2, -2, -2]); O = world(same, lambda K, s, r: lay(K, s, rough=.5, soft=3)(r), seed=4); d = O['edge']['shape_diff']; ok('blurred painted edge: ink found outside the outline', d[3][1] > 0)
import hashlib; print('ALL', k_[0], 'TESTS PASSED | diag_ct', hashlib.md5(open(f'{H}/diag_ct.py', 'rb').read()).hexdigest())
