"""Power of A3's main comparison, part A, on the real letter structure of the test halves (labels only), through read4.py's own reader and verdicts. Opens no A3 run.
"""
import sys, os; N = int(sys.argv[1]); SE3 = float(sys.argv[2]) if len(sys.argv) > 2 else .016; sys.argv = ['test_read4.py', '/none', 'power', '0']; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import json, pickle, numpy as np; t = open(f'{H}/test_read4.py').read(); g = {'__name__': 'x', '__file__': f'{H}/test_read4.py'}; exec(compile(t[:t.index("if MODE == 'truth'")], 'test_read4.py', 'exec'), g); F, SP, L, world, A = g['F'], g['SP'], g['L'], g['world'], g['A']; import flags3 as F3
SD = tuple(int(x) for x in os.environ.get('P_SEEDS', '1,2,3,4,5').split(',')); LO = float(os.environ.get('P_LO', '2.5'))
def ci_(s, v): z = v[s.k + 1:]; q = np.percentile(z, [LO, 5, 95, 100 - LO]); return dict(v=float(v[s.k]), lo=q[0], lb=q[1], ub=q[2], hi=q[3], sd=float(v[:s.k].std(ddof=1)), se=float(z.std()))
F.an.Read.ci = ci_                                              # the same bounds with another level for lo / hi
J = json.load(open(f'{A.S}/data/proxy4/LIST_ea1.json')); W = sorted(J['windows']); X = pickle.load(open(f'{A.S}/data/night/UNITS_33.pkl', 'rb')); u, tm = [], []
for i, w in enumerate(W):
    q = X.get(w)
    if q: u += [i] * q['n']; tm += list(q['tmed'])
u, tm = np.array(u), np.array(tm, float); cc = np.unique([J['windows'][w]['comp'] for w in W], return_inverse=True)[1]; bn = lambda t: np.bincount((t >= 208).astype(int) + (t >= 226), minlength=3).tolist(); print('letters by class: 3d', bn(tm), '| main read, four test halves', bn(np.concatenate([L[c][2] for c in L])), {c: bn(L[c][2]) for c in L})
def se3(run, sc, n=30):
    o = []
    for i in range(n):
        r = np.random.default_rng([9, i]); R = {}
        for a in ('R', 'R25'):
            for c in ('0B', '1B'):
                for s in (11, 12, 13): R['HS', a, c, s] = dict(wins=np.array(W), u_win=u, u_tmed=tm, u_auc=.5 + r.normal(0, sc, cc.max() + 1)[cc][u] + r.normal(0, run, len(u)), u_auc0=np.full(len(u), .5))
        E = F3.reader(R, J, ('0B', '1B')); d = E.ci(E.gain('HS_R', 0, F3.ALL) - E.gain('HS_R25', 0, F3.ALL)); o.append((d['se'], d['v']))
    o = np.array(o); return o[:, 0].mean(), o[:, 1].std()
for nm, mix in (('run noise on letters only', (1., 0.)), ('half the noise on components', (.14, .04)), ('run noise on components only', (0., 1.))):
    a, b = se3(*(np.array(mix) * .1)); k = SE3 / a * .1; run, sc = mix[0] * k, mix[1] * k; out = []
    for e in (0., .01, .02, .03, .04, .05):
        V = []
        for i in range(N): R = world(np.random.default_rng([7, i, int(e * 1000)]), dict(R=.07, R25=0., S25=e, N25=0.), F.PART['A'][0], seeds=SD, run=run, sc=sc); T = F.contrasts(F.reader(SP, R, ('R25', 'S25', 'N25'), SD), 'A'); T |= dict(level=dict(lb=1), more_real=dict(lb=1)); V.append((T['main']['se'], T['main']['v'] - e, F.verdict('A', T)))
        out.append((e, np.mean([v[0] for v in V]), np.std([v[1] for v in V]), np.mean([v[2].startswith('HELPS') for v in V]), np.mean([v[2].startswith('NO GAIN') for v in V])))
    s = np.mean([o[1] for o in out]); print(f"{nm} (per run: letter sd {run:.3f}, component sd {sc:.3f}; 3d's SE {SE3} against a true spread of {b * k / .1:.4f}): printed SE {s:.4f}, true spread {np.mean([o[2] for o in out]):.4f}, MDE printed (2.80 x SE) {2.8 * s:.3f} | HELPS at a true gain of " + ', '.join(f'{100 * o[0]:.0f}: {o[3]:.2f}' for o in out) + f' | at no gain, NO GAIN {out[0][4]:.2f}', flush=True)
