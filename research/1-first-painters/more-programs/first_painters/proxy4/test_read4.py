"""read4.py on made-up results with known answers, and its power on the real letter structure of the four test halves (labels only: window, class, surface component). No run of A3 is opened.
Noise per letter = component + window + letter (shared by all arms, sizes of A2's opened runs, power3d.py) + per seed, shared by the arms of a seed + per run. The run noise is set so that the SE of R - R25 on 3d's own structure equals the .016 that 3d measured (two thirds / one third / zero of it put on seeds x components instead of letters, since 3d can't tell which).
"""
import io, json, os, pickle, sys, zipfile; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, read4 as F, main4; D, MODE = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 200; SPf = f'{A.GROUND}/full255/SPLIT3.json'; SP = json.load(open(SPf)); U = {f: pickle.load(open(f'{A.GROUND}/full255/units3_f{f}.pkl', 'rb')) for f in (0, 1)}; L = {}
for c in A.CELLS:
    w = sorted(SP['cells'][c]['test']); u, t = [], []
    for i, n in enumerate(w):
        q = U[int(c[0])].get(n)
        if q: u += [i] * q['n']; t += list(q['tmed'])
    L[c] = (np.array(w), np.array(u), np.array(t, float))
CI = {g: i for i, g in enumerate(sorted(set(SP['comp'].values())))}; print('test letters', {c: len(L[c][1]) for c in L}, '| components with letters', len({SP['comp'][L[c][0][i]] for c in L for i in L[c][1]}))
SH = dict(c=.05, w=.05, l=.10)
def world(rng, eff, arms, seeds=(1, 2, 3), run=.12, sc=.03, sd=.004, level=.14):
    """eff[arm] = true gain over R25's level; run = letter noise per run, sc = component noise per run"""
    R = {}; comp = rng.normal(0, SH['c'], len(CI)); se = {s: rng.normal(0, sd) for s in seeds}
    for c in A.CELLS:
        w, u, t = L[c]; ci = np.array([CI[SP['comp'][x]] for x in w]); base = comp[ci][u] + rng.normal(0, SH['w'], len(w))[u] + rng.normal(0, SH['l'], len(u))
        for a in arms:
            for s in seeds: R[a, c, 0, s] = dict(wins=w, u_win=u, u_tmed=t, u_auc=.5 + level + eff[a] + base + se[s] + rng.normal(0, sc, len(CI))[ci][u] + rng.normal(0, run, len(u)), u_auc0=np.full(len(u), .5))
    return R
if MODE == 'truth':
    k = [0]
    def ok(t, x): k[0] += 1; print(f'{k[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
    def dump(d, R, **over):
        os.makedirs(d)
        for (a, c, _, s), r in R.items():
            m = dict(arm=a, cell=c, seed=s, steps=19200, dry=False, split=A.md5f(SPf), code=main4.code(), net='HS', ink=f'i{c}' if F.main4.ARMS[a][1] else None, tags=['t'] if F.main4.ARMS[a][1] else [], device='MOCK') | over; b = io.BytesIO(); np.savez(b, meta=json.dumps(m), **r); n = f'A3__{a}__{c}__s{s}'
            with zipfile.ZipFile(f'{d}/{n}.zip', 'w') as z: z.writestr(f'{n}.npz', b.getvalue())
        return d
    q = []; go = lambda n, part, e, exp, **kw: (lambda v: ok(f'{n} -> {v[:66]}', v.startswith(exp)))(F.read(part, dump(f'{D}/{n}', world(np.random.default_rng(1), e, F.PART[part][0], run=.05, sc=.01, **kw)), SPf, out=q.append)[0])
    go('ink helps', 'A', dict(R=.07, R25=0, S25=.06, N25=0), 'HELPS WHEN'); go('only variety helps', 'A', dict(R=.07, R25=0, S25=.06, N25=.06), 'INCONCLUSIVE: better'); go('nothing helps, ground sees', 'A', dict(R=.07, R25=0, S25=0, N25=0), 'NO GAIN'); go('harms', 'A', dict(R=.07, R25=0, S25=-.06, N25=-.06), 'HARMS'); go('nothing helps, reader blind to more real ink', 'A', dict(R=0, R25=0, S25=0, N25=0), 'INCONCLUSIVE: this ground'); go('nothing helps, reader at chance', 'A', dict(R=0, R25=0, S25=0, N25=0), 'INCONCLUSIVE: this ground', level=0.)
    go('adding helps', 'B1', dict(ADD=.05, R2=0), 'ADD - R2 > 0: run'); go('adding does nothing', 'B1', dict(ADD=0, R2=0), 'NO GAIN'); go('adding helps, not scrambled', 'B1N', dict(ADD=.05, R2=0, ADDN=0), 'HELPS AS'); go('adding helps, scrambled too', 'B1N', dict(ADD=.05, R2=0, ADDN=.05), 'INCONCLUSIVE: a gain'); go('secondary', 'B2', dict(R=0, S=.05, N=0), 'SECONDARY')
    def no(t, f):
        try: f(); x = False
        except AssertionError as e: x = 'REFUSED' in str(e)
        ok(f'refused: {t}', x)
    W = world(np.random.default_rng(2), dict(R=0, R25=0, S25=0, N25=0), F.PART['A'][0]); X = dict(W); X.pop(('S25', '0A', 0, 2)); no('a missing run', lambda: F.read('A', dump(f'{D}/m1', X), SPf, out=q.append)); no('smoke runs', lambda: F.read('A', dump(f'{D}/m2', W, dry=True), SPf, out=q.append)); no('other steps', lambda: F.read('A', dump(f'{D}/m3', W, steps=9600), SPf, out=q.append)); no('other code', lambda: F.read('A', dump(f'{D}/m4', W, code={}), SPf, out=q.append)); b = []; sw = lambda v: json.dump(dict(extra_seeds=v, by='x', at='y'), open(f'{D}/sw_{v}.json', 'w')) or f'{D}/sw_{v}.json'; F.blind('A', dump(f'{D}/b', W), SPf, sw('funded'), out=b.append); no('blind check after the extra seeds were dropped', lambda: F.blind('A', f'{D}/b', SPf, sw('dropped'), out=b.append)); no('blind check without a decision', lambda: F.blind('A', f'{D}/b', SPf, sw('later'), out=b.append)); ok('blind check prints no mean, no sign: ' + b[0][:60], not any(x in b[0] for x in ('+', 'bound', 'mean')) and 'se ' in b[0]); ok('per class, scroll, fold, cell, seed printed', all(any(x in l for l in q) for x in ('faint', 'mid', 'strong', 'fold 0', 'cell 1B', 'seed 3')))
    X = world(np.random.default_rng(3), dict(R=.07, R25=0, S25=.06, N25=0), ('R25', 'S25', 'N25'), (1, 2, 3, 4, 5)); Y = world(np.random.default_rng(3), dict(R=.07, R25=0, S25=.06, N25=0), F.PART['A'][0]); ok('seeds 4-5 without R: reads', F.read('A', dump(f'{D}/s5', X | {k: v for k, v in Y.items() if k[0] == 'R'}), SPf, out=q.append)[0].startswith(('HELPS', 'INC'))); Z = world(np.random.default_rng(4), dict(ADD=.05, R2=0, ADDN=0), ('ADD', 'R2', 'ADDN'), (1, 2, 3, 4, 5), run=.05, sc=.01); q.clear(); ok('B1N with seeds 4-5 for ADD and R2 only: reads, per class too', F.read('B1N', dump(f'{D}/s6', {k: v for k, v in Z.items() if k[0] != 'ADDN' or k[3] <= 3}), SPf, out=q.append)[0].startswith('HELPS AS') and not any('too few' in l for l in q if 'faint' in l or 'mid' in l)); no('ADDN with seeds 4-5', lambda: F.read('B1N', dump(f'{D}/s7', Z), SPf, out=q.append)); print('ALL', k[0], 'TESTS PASSED | read4', A.md5f(F.__file__))
else:
    for nm, run, sc in (('run noise on letters only', None, 0.), ('a third on components', None, 1 / 3), ('two thirds on components', None, 2 / 3)):
        # calibrate on 3d's structure: 33 windows, 2 readers per arm, 3 seeds -> SE .016 for R - R25
        J = json.load(open(f'{A.S}/data/proxy4/LIST_ea1.json'))['windows']; units = pickle.load(open(f'{A.S}/data/night/UNITS_33.pkl', 'rb')); n = {}; bins = {}
        for w, q in J.items():
            x = units.get(w)
            if x:
                for t in x['tmed']: b = int(t >= 208) + int(t >= 226); n.setdefault(b, {}).setdefault(q['comp'], 0); n[b][q['comp']] += 1
        mx = (.45, .35, .20); unit = lambda part: sum(m * m * (sum(v * v for v in n[b].values()) if part == 'c' else sum(n[b].values())) / sum(n[b].values()) ** 2 for b, m in enumerate(mx)); V3 = .016 ** 2 * 6 / 2                            # variance of one run's mean: 2 arms, 2 cells x 3 seeds
        run, scv = ((1 - sc) * V3 / unit('l')) ** .5, (sc * V3 / unit('c')) ** .5; o = {e: [] for e in (0., .01, .02, .03, .05)}; S = []
        for e in o:
            for i in range(N):
                R = world(np.random.default_rng([7, i, int(e * 1000)]), dict(R=.07, R25=0., S25=e, N25=0.), F.PART['A'][0], run=run, sc=scv); E = F.reader(SP, R, ('R25', 'S25', 'N25'), (1, 2, 3)); T = F.contrasts(E, 'A'); T |= dict(level=dict(lb=1), more_real=dict(lb=1)); o[e].append(F.verdict('A', T)[:8]); S.append(T['main']['se'])
        print(f'{nm} (letter sd {run:.3f}, component sd {scv:.3f} per run): SE of S25 - R25 {np.mean(S):.4f}, MDE at 97.5 % {2.8 * np.mean(S):.3f} | share HELPS by true gain ' + ', '.join(f'{100 * e:.0f} points {np.mean([x.startswith("HELPS") for x in v]):.2f}' for e, v in o.items()) + f' | at no gain: NO GAIN {np.mean([x.startswith("NO GAIN") for x in o[0.]]):.2f}', flush=True)
