"""Power of a read with k seeds, one-sided 98.75 %, both contrasts together (S25 > R25 and S25 > N25). Serves plan 2 (5-10 seeds) and the cheaper second look with fresh seeds of A's own setup. Opens no A3 run.
Noise matched to A's blind check (se .0152, se_components .0074), PESSIMISTIC about places: most of the place part is an arm-by-place effect that more seeds do NOT shrink (the judge's point, 12:45; power_p2.py let it shrink). Filed noise per run x K, plus P = sd of a fixed effect per arm and surface component, plus G = a shift of every whole run.
"""
import sys, os, json; a = sys.argv[1:]; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); sys.argv = ['test_read4.py', '/none', 'power', '0']; import numpy as np; t = open(f'{H}/test_read4.py').read(); g = {'__name__': 'x', '__file__': f'{H}/test_read4.py'}; exec(compile(t[:t.index("if MODE == 'truth'")], 'test_read4.py', 'exec'), g); F, SP, world, A = g['F'], g['SP'], g['world'], g['A']
RUN, SC = .163, .047; SM = {w['win']: w['sample'] for w in json.load(open(f'{A.S}/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; LO = [2.5]
def ci_(s, v): z = v[s.k + 1:]; q = np.percentile(z, [LO[0], 5, 95, 100 - LO[0]]); return dict(v=float(v[s.k]), lo=q[0], lb=q[1], ub=q[2], hi=q[3], sd=float(v[:s.k].std(ddof=1)), se=float(z.std()))
F.an.Read.ci = ci_
def w2(key, eff, arms, seeds, var, k, G):
    R = world(np.random.default_rng(key), eff, arms, seeds=seeds, run=RUN * k, sc=SC * k); r = np.random.default_rng([77] + list(key)); d = {}
    for q in sorted(R): d.setdefault((q[0], q[3], q[1] if var == 'cell' else ''), r.normal(0, G)); R[q]['u_auc'] = R[q]['u_auc'] + d[q[0], q[3], q[1] if var == 'cell' else '']
    return R
def w3(key, eff, arms, seeds, k, P, G):
    R = w2(key, eff, arms, seeds, 'cell', k, G); r = np.random.default_rng([78] + list(key)); ci = g['CI']; fx = {x: r.normal(0, P, len(ci)) for x in arms}
    for q in sorted(R): d = R[q]; c = np.array([ci[SP['comp'][str(w)]] for w in d['wins']]); d['u_auc'] = d['u_auc'] + fx[q[0]][c[d['u_win']]]
    return R
def blind(var, k, G, n, tag=1):
    o = [F.noise(SP, w2([tag, i], dict(R25=0., S25=0.), ('R25', 'S25'), (1, 2, 3), var, k, G), ('S25', 'R25'), (1, 2, 3)) for i in range(n)]; return np.array([[q['se'], q['se_components']] for q in o])
k, P, G, n = map(float, a[1:5]); n = int(n)
if a[0] == 'calib':
    B = np.array([[q['se'], q['se_components']] for q in [F.noise(SP, w3([1, i], dict(R25=0., S25=0.), ('R25', 'S25'), (1, 2, 3), k, P, G), ('S25', 'R25'), (1, 2, 3)) for i in range(n)]]); print(f"K {k} P {P} G {G}: se mean {B[:, 0].mean():.4f}, share <= .0152 {(B[:, 0] <= .0152).mean():.2f}; se_components {B[:, 1].mean():.4f}", flush=True)
if a[0] == 'power':
    LO[0] = 1.25
    for ns in map(int, a[5].split(',')):
        sd = tuple(range(1, ns + 1)); o = []
        for e in map(float, a[6].split(',')):
            V = [F.contrasts(F.reader(SP, w3([7, i, int(e * 1000), ns], dict(R25=0., S25=e, N25=0.), ('R25', 'S25', 'N25'), sd, k, P, G), ('R25', 'S25', 'N25'), sd), 'A') for i in range(n)]; o.append((e, np.mean([q['main']['lo'] > 0 and q['null']['lo'] > 0 for q in V]), np.mean([q['main']['se'] for q in V]), np.std([q['main']['v'] for q in V])))
        print(f"K {k} P {P} G {G} | {ns} seeds, bar 98.75 %, {n} worlds: printed SE {np.mean([q[2] for q in o]):.4f}, true spread {np.mean([q[3] for q in o]):.4f} | HELPS at a true gain of " + ', '.join(f'{100 * q[0]:.0f}: {q[1]:.2f}' for q in o), flush=True)
