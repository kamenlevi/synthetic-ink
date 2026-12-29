""""""
import io, json, os, subprocess, sys, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_le as Q; S, A, E = Q.S, Q.A, Q.E; T = f'{sys.argv[1]}/le_{os.getpid()}'; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 300; os.makedirs(T); n = 0
def ok(s, x, more=''):
    global n; n += 1; print(f'{n:2d} {s}: {bool(x)} {more}', flush=True); assert x, s
g0 = np.random.default_rng(5); J = dict(windows={f'w{i:02d}': dict(comp=f'c{i % 26}', sample='A') for i in range(33)}); W = np.array(sorted(J['windows'])); uw = np.sort(g0.integers(0, 33, 237)); tm = g0.choice([190., 215., 240.], 237, p=[.41, .42, .17]); pl = np.array([int(J['windows'][w]['comp'][1:]) for w in W])[uw]
def world(i, lay=0., edge=0., inter=0., G=.055):
    r = np.random.default_rng([8, i]); R = {}; pf = {a: r.normal(0, .052 / 2 ** .5, 26) for a in E.ARMS}
    for c in S.CELLS:
        for s in E.SEEDS[c]:
            for a, (z, e) in E.ARMS.items(): R[a, c, s] = dict(wins=W, u_win=uw, u_tmed=tm, u_auc=.6 + lay * z + edge * e + inter * z * e + pf[a][pl] + r.normal(0, .0235 / 2 ** .5, 26)[pl] + r.normal(0, G / 2 ** .5) + r.normal(0, .0815 / 2 ** .5, 237), u_auc0=np.full(237, .5))
    return R
def put(d, R, drop=None, **over):
    os.makedirs(d)
    for (a, c, s), r in R.items():
        if (a, c, s) == drop: continue
        nm = f'T2D__{a}__{c}__s{s}'; b = io.BytesIO(); np.savez_compressed(b, meta=json.dumps(dict(arm=a, cell=c, seed=s, code=S.code(), steps=S.STEPS, sel=A.md5f(f'{T}/sel.json'), split='x', dry=True, train_loss=.2) | over), **r)
        with zipfile.ZipFile(f'{d}/{nm}.zip', 'w') as z: z.writestr(f'{nm}.npz', b.getvalue())
json.dump(J, open(f'{T}/sel.json', 'w')); run = lambda d, *x: subprocess.run([sys.executable, '-B', f'{H}/read_le.py', d, f'{T}/sel.json', f'{d}.json', *x], capture_output=True, text=True)
ok('arms and seeds are this plan\'s; seeds used by no earlier screen', list(S.ARMS) == ['SO', 'SL', 'SD', 'SLD'] and S.SEEDS == E.SEEDS and not {s for v in E.SEEDS.values() for s in v} & set(range(1, 46)))
put(f'{T}/a', world(1, lay=.12)); q = run(f'{T}/a', '--dry'); D = json.load(open(f'{T}/a.json')); ok('a layout repair worth 12 points HELPS, read from files', q.returncode == 0 and D['lines']['LAYOUT']['verdict'] == 'HELPS' and abs(D['lines']['LAYOUT']['v'] - .12) < .05 and abs(D['lines']['EDGE']['v']) < .05, q.stderr[-300:]); ok('a second reading is refused', 'already read' in run(f'{T}/a', '--dry').stderr)
put(f'{T}/b', world(2), drop=('SD', '1B', 63)); q = run(f'{T}/b', '--dry'); ok('31 of 32 runs: refused, nothing opened', 'REFUSED: 31 of 32' in q.stderr); put(f'{T}/c', world(3)); ok('made-up runs are refused in the real reading', run(f'{T}/c').returncode != 0)
L = lambda R: Q.read(R, J, S.CELLS, S.SEEDS)['lines']; d = L(world(4, edge=-.12)); ok('an edge that harms is called HURTS', d['EDGE']['verdict'] == 'HURTS'); x, y = Q.read(world(5), J, S.CELLS, S.SEEDS), Q.read(world(5, inter=.10), J, S.CELLS, S.SEEDS); ok('an interaction shows in its own line at full size and in each main line at half', abs(y['report']['interaction']['v'] - x['report']['interaction']['v'] - .10) < 1e-6 and abs(y['lines']['EDGE']['v'] - x['lines']['EDGE']['v'] - .05) < 1e-6)
bar = .025 + 2 * (.025 * .975 / (4 * nw)) ** .5
for G in (.055, .033): z = [L(world(100 + i, G=G)) for i in range(nw)]; e = np.mean([[v['verdict'] != 'NOT SEEN' for v in q.values()] for q in z]) / 2; w = np.mean([[v['addc'] for v in q.values()] for q in z]); ok(f'no repair helps, run noise {G}: false alarms per side within the allowed 2.5 %', e <= bar, f'{100 * e:.1f} % (bar {100 * bar:.1f}), half-width {100 * w:.1f} points'); print('   chance to see a true gain of', {f'{100 * g:.0f} points': round(float(np.mean([L(world(9000 + i, lay=g, G=G))['LAYOUT']['verdict'] == 'HELPS' for i in range(nw)])), 2) for g in (.03, .05, .08)})
print('ALL', n, 'TRUE | read_le.py', A.md5f(Q.__file__))
