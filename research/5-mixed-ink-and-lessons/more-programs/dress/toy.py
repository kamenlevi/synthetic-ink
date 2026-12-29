"""toy.py: where the made-up test misses, by wave and direction: version 3; with the bins' own answer (map applied exactly at the bins) beside it"""
import sys; sys.path.insert(0, '.'); import dress as D, numpy as np; from test_dress import mixed, Fake
np.set_printoptions(precision=2, suppress=True, linewidth=170); st = lambda v: D.stats([Fake(v)], np.random.default_rng(1), most=100); a, h, x, hh = st(mixed(1, 1., .65, 18, 70)), st(mixed(3, 1.3, .8, 25, 85)), mixed(2, 1., .65, 18, 70), st(mixed(4, 1.3, .8, 25, 85)); L = lambda q: np.einsum('bazz->baz', q['S']); q = st(D.Dresser(a, h)(x)); e = {**st(x)}; T = D.plan(a, h); e['S'] = np.einsum('baij,bajk,balk->bail', T, e['S'], T); e['m'] = h['m']
for n, u in (('dressed', q), ('exact at the bins', e), ('host half', h)): print(n, D.compare(u, hh), '\n by wave: along x', np.log((L(u) + .3) / (L(hh) + .3)).mean(2)[:, 0], '\n          along y', np.log((L(u) + .3) / (L(hh) + .3)).mean(2)[:, 2])
print('strength', L(hh).mean((1, 2)))
