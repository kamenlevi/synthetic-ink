""""""
import os, sys, json, pickle, tempfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_screen2d as Q; A = Q.A; J = json.load(open(f'{A.S}/data/proxy4/LIST_ea1.json')); W = sorted(J['windows']); U = pickle.load(open(f'{A.S}/data/night/UNITS_33.pkl', 'rb')); u, tm, k_ = [], [], [0]
def ok(t, x): k_[0] += 1; print(f'{k_[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
for i, w in enumerate(W):
    q = U.get(w)
    if q: u += [i] * q['n']; tm += list(q['tmed'])
u, tm = np.array(u), np.array(tm, float); cc = np.unique([J['windows'][w]['comp'] for w in W], return_inverse=True)[1]
def world(lv, i, G=0., P=0., L=.02):
    r = np.random.default_rng([91, i]); R = {}
    for a, m in lv.items():
        fx = r.normal(0, P, cc.max() + 1)
        for c in Q.S.CELLS:
            for s in Q.S.SEEDS[c]: R[a, c, s] = dict(wins=np.array(W), u_win=u, u_tmed=tm, u_auc=.5 + m + r.normal(0, G) + fx[cc][u] + r.normal(0, L, len(u)), u_auc0=np.full(len(u), .5))
    return Q.read(R, J, Q.S.CELLS, Q.S.SEEDS)
T = dict(RP6=.02, RP25=.08, RP=.14, NO=0.); D = world(T | dict(SO=.08), 0); ok('clean world: levels come back', all(abs(D['over_chance'][a]['v'] - m) < .006 for a, m in T.items())); ok('usable when more real ink helps', D['usable']); ok('SO = the quarter arm: rate .25, share 57 %', abs(D['rate']['rate'] - .25) < .03 and abs(D['share']['v'] - .571) < .05 and abs(D['rate']['points_per_doubling'] - .03) < .002)
D = world(T | dict(SO=.14), 1); ok('SO = all real ink: rate near 1', D['rate']['rate'] > .9 and abs(D['pairs']['SO - RP']['v']) < .006); D = world(T | dict(SO=.20), 2); ok('SO better than real: never read beyond the line', D['rate']['rate'] == 1 and 'not read further' in Q.word(D['rate']['rate'])); D = world(T | dict(SO=-.01), 3); ok("SO at chance: 'fewer than a sixteenth'", Q.word(D['rate']['rate']) == 'fewer than a sixteenth of the windows')
D = world(dict(RP6=.08, RP25=.08, RP=.07, NO=0., SO=.04), 4); ok('flat line: not usable, no rate', not D['usable'] and Q.word(D['rate']['rate']).startswith('no rate'))
n = 300; N = [world(T | dict(SO=.08), 100 + i, .033, .052, .0815) for i in range(n)]; cov = np.mean([d['rate']['lo'] <= .25 <= d['rate']['hi'] for d in N if np.isfinite(d['rate']['lo'])]); sh = np.mean([d['share']['lo'] <= .08 / .14 <= d['share']['hi'] for d in N]); print(f"   noisy worlds ({n}): the 95 % range holds the true rate {cov:.0%}, the true share {sh:.0%}; median range of the rate {np.median([d['rate']['lo'] for d in N]):.2f} to {np.median([d['rate']['hi'] for d in N]):.2f}"); ok('ranges of rate and share hold the truth in >= 92 % of noisy worlds', min(cov, sh) >= .92)
D = world(T | dict(SO=.08), 1); ok('ADD beside ADDC in every line', all({'add', 'addc'} <= set(d) for q in (D['over_chance'], D['pairs'], *D['classes'].values()) for d in q.values()))
try: Q.read({}, J, ('0B', '1B'), {'0B': (31, 32, 33), '1B': (31, 42, 43)}); x = False
except AssertionError as e: x = 'two cells' in str(e)
ok('refused: a seed number used in two cells', x)
with tempfile.TemporaryDirectory() as t:
    open(f'{t}/T2D__RP__0B__s31.zip', 'wb').write(b'x')
    try: Q.load(t, f'{A.S}/data/proxy4/LIST_ea1.json', False, Q.S.CELLS, Q.S.SEEDS); x = False
    except AssertionError as e: x = 'nothing was opened' in str(e)
ok('refused: an incomplete set, nothing opened', x); print('ALL', k_[0], 'TESTS PASSED | read_screen2d', A.md5f(f'{H}/read_screen2d.py'), '| rule59', A.md5f(f'{H}/rule59.py'))
