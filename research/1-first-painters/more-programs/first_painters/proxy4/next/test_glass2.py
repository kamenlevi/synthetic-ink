""""""
import os, sys; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]; import numpy as np, glass2 as X, glass33 as Q
z = np.load(sys.argv[1]); b, g = z['b'], z['g'].astype(str); r = np.random.default_rng(3); n = len(b); one = [0, 3, 6, 9]; base = z['D1 BARE']
def made(moved, vers, part):
    noise = lambda k: r.normal(0, .03, (k, n)); S = {m: base + noise(12) for m in X.MAIN}; add = dict(REAL=.13, TODAY=.016, X2=.03, MOVED=moved) | {v: .016 + e for v, e in zip(X.VERS, vers)}
    for m, e in add.items(): S[m] = S[m] + e
    for m in X.PARTN: k, p = m.split(' ', 1)[0], m[len(m.split(' ', 1)[0]) + 1:]; S[m] = base[one] + noise(4) + (moved if k == 'M<bare' else .016) + (part if p == Q.PARTS[0] and k == 'T<real' else -part if p == Q.PARTS[0] and k == 'M<bare' else 0)
    return X.read(S, b, g, one)
O = made(.12, (.03, -.02, 0.), .06); print('ink moves with the letter:', O['A']['word'], O['A']['sieve_may_drop'], {k: v['word'] for k, v in O['D'].items()}, 'leads', [p for p, v in O['B'].items() if v['lead']])
O = made(0., (.03, -.02, 0.), .06); print('place only:', O['A']['word'], O['A']['sieve_may_drop'], {k: v['word'] for k, v in O['D'].items()}, 'leads', [p for p, v in O['B'].items() if v['lead']])
B = Q.boot(b, g, 12); d = Q.lev({'x': z['D1 PAINTED'] - z['D1 BARE']}, 'x', B)[1:]; s = d.std() * 2 ** .5; from math import erf
for m in (1, 3): print(f'noise of a difference between two paints {m} x {s:.4f}: kept if truly +.02 {.5 * (1 + erf(.02 / (m * s) / 2 ** .5)):.1%}, +.01 {.5 * (1 + erf(.01 / (m * s) / 2 ** .5)):.1%}, 0 50%, -.01 {.5 * (1 + erf(-.01 / (m * s) / 2 ** .5)):.1%}')
