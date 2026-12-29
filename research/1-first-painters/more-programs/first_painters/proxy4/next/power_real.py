"""Power of plans 2 and 1b (and of A, for the record) with noise matched to A's BLIND check (standard errors only: se .0152, se_components .0074). Opens no A3 run. Made-up readers on the real letters of the test halves, read by read4.py's own reader.
Noise = the filed model of test_read4.py (per letter and per component, per run) + a shift of a whole run (its training seed), drawn per run ('cell') or shared by the cells of one arm and seed ('seed').
"""
import sys, os, json; a = sys.argv[1:]; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); sys.argv = ['test_read4.py', '/none', 'power', '0']; import numpy as np; t = open(f'{H}/test_read4.py').read(); g = {'__name__': 'x', '__file__': f'{H}/test_read4.py'}; exec(compile(t[:t.index("if MODE == 'truth'")], 'test_read4.py', 'exec'), g); F, SP, world, A = g['F'], g['SP'], g['world'], g['A']
RUN, SC = .163, .047; SM = {w['win']: w['sample'] for w in json.load(open(f'{A.S}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; LO = [2.5]
def ci_(s, v): z = v[s.k + 1:]; q = np.percentile(z, [LO[0], 5, 95, 100 - LO[0]]); return dict(v=float(v[s.k]), lo=q[0], lb=q[1], ub=q[2], hi=q[3], sd=float(v[:s.k].std(ddof=1)), se=float(z.std()))
F.an.Read.ci = ci_
def w2(key, eff, arms, seeds, var, k, G):
    R = world(np.random.default_rng(key), eff, arms, seeds=seeds, run=RUN * k, sc=SC * k); r = np.random.default_rng([77] + list(key)); d = {}
    for q in sorted(R): d.setdefault((q[0], q[3], q[1] if var == 'cell' else ''), r.normal(0, G)); R[q]['u_auc'] = R[q]['u_auc'] + d[q[0], q[3], q[1] if var == 'cell' else '']
    return R
def blind(var, k, G, n, tag=1):
    o = [F.noise(SP, w2([tag, i], dict(R25=0., S25=0.), ('R25', 'S25'), (1, 2, 3), var, k, G), ('S25', 'R25'), (1, 2, 3)) for i in range(n)]; return np.array([[q['se'], q['se_components']] for q in o])
if a[0] == 'old':
    B = blind('cell', 1., 0., int(a[1])); print(f"old model, no shift: printed se mean {B[:, 0].mean():.4f}, 95th percentile {np.percentile(B[:, 0], 95):.4f}, largest {B[:, 0].max():.4f}; share of worlds printing >= .0152: {(B[:, 0] >= .0152).mean():.3f}; se_components mean {B[:, 1].mean():.4f}", flush=True)
if a[0] == 'calib':
    for var in ('cell', 'seed'):
        for k in (.8, 1., 1.2):
            for G in ((.01, .02, .03) if var == 'cell' else (.005, .01, .015)):
                B = blind(var, k, G, int(a[1])); print(f"{var} k {k} G {G}: se mean {B[:, 0].mean():.4f} rms {(B[:, 0] ** 2).mean() ** .5:.4f}, share >= .0152 {(B[:, 0] >= .0152).mean():.2f}; se_components {B[:, 1].mean():.4f}", flush=True)
if a[0] == 'table':
    var, k, G, n = a[1], float(a[2]), float(a[3]), int(a[4])
    for nm, lo, cells, keep, KS in (('A', 2.5, A.CELLS, None, (3,)), ('plan 2', 1.25, A.CELLS, None, (5, 8)), ('plan 1b', 1.25, ('0A', '0B'), (lambda w: SM[w] == 'PHerc0139'), (5, 6, 8, 10))):
        LO[0] = lo
        for ns in KS:
            sd = tuple(range(1, ns + 1)); o = []
            for e in (0., .02, .03, .04, .05):
                V = [F.contrasts(F.reader(SP, w2([7, i, int(e * 1000), ns], dict(R25=0., S25=e, N25=0.), ('R25', 'S25', 'N25'), sd, var, k, G), ('R25', 'S25', 'N25'), sd, cells, keep=keep), 'A') for i in range(n)]; o.append((e, np.mean([q['main']['lo'] > 0 and q['null']['lo'] > 0 for q in V]), np.mean([q['main']['se'] for q in V]), np.std([q['main']['v'] for q in V])))
            print(f"{var} k {k} G {G} | {nm}, {ns} seeds, bar {100 - lo} %: printed SE {np.mean([q[2] for q in o]):.4f}, true spread {np.mean([q[3] for q in o]):.4f} | HELPS at a true gain of " + ', '.join(f'{100 * q[0]:.0f}: {q[1]:.2f}' for q in o), flush=True)
