"""mkstats.py ROLL: bare numbers of 0139 (OWNINK's two sides) or 0841 (two halves by scan segment: PLACE | the other two), each from at most 14 windows"""
import sys, time; sys.path.insert(0, '.'); import dress as D, own as O, numpy as np, json
r = np.random.default_rng(7); t = time.time()
if sys.argv[1] == '0139': J = json.load(open(f'{O.H}/sides.json')); S = {s: [q for k in ('ground', 'bank', 'real') for q in J[s][k][:6]][:14] for s in ('learn', 'judge')}
else: N = json.load(open(f'{O.A}/new0841a/names.json')); S = {s: [('new0841a', i) for i in range(len(N)) if (N[i]['seg'] == 'PLACE') == (s == 'learn') and i not in (26, 27, 29, 30, 31, 34)][:14] for s in ('learn', 'judge')}
for s, w in S.items():
    q = D.stats((O.Win(*k) for k in w), r, most=40); np.savez(f'out/ST_{sys.argv[1]}_{s}.npz', **q); print(sys.argv[1], s, len(w), 'windows', len(q['m']), 'patches', f'{time.time() - t:.0f} s; tops', q['tops'], 'grey', q['m'].mean(0).round(0), 'scatter of a patch', q['m'].std(0).round(0), flush=True)
