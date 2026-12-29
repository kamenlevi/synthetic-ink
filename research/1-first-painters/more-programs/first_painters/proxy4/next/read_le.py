"""The ONE reading of the 2 x 2 painter screen (PLAN_LAYOUT_EDGE.md). Tuning ground: nothing here is a result. Loader, tables and rule = read_screen2d.py / rule59.py unchanged, with screen_le.py's arms and seeds; opens nothing unless all 32 runs are there.
LAYOUT = mean of (SL - SO) and (SLD - SD); EDGE = mean of (SD - SO) and (SLD - SL). Each at 97.5 % one-sided, ADDC (no seed number in two cells), ADD beside. HELPS: lower bound > 0; HURTS: upper bound < 0; else NOT SEEN with its range.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, screen_le as E; E.patch(); import screen2d as S, read_screen2d as B, rule59 as U, real3; A = S.A
LINES = dict(LAYOUT=(('SL', 'SLD'), ('SO', 'SD')), EDGE=(('SD', 'SLD'), ('SO', 'SL')))
def word(d): return 'HELPS' if d['v'] > d['addc'] else 'HURTS' if d['v'] < -d['addc'] else 'NOT SEEN'
def read(R, J, cells, seeds):
    assert len({s for c in cells for s in seeds[c]}) == sum(len(seeds[c]) for c in cells), 'REFUSED: a seed number in two cells'; X, N = B.tables(R, J, cells, seeds)
    for k, (p, q) in LINES.items(): X[k + '+'], X[k + '-'] = (np.mean([X[a] for a in z], 0) for z in (p, q))
    X['one'], X['both'] = X['SL'] + X['SD'], X['SLD'] + X['SO']; r = U.Rule(X, N); D = dict(letters=int(N.sum()), places=len(N), lines={k: r.bound(k + '+', k + '-') for k in LINES}, over_chance={a: r.bound(a) for a in E.ARMS}, report={f'{a} - SO': r.bound(a, 'SO') for a in ('SL', 'SD', 'SLD')} | {'interaction': r.bound('both', 'one')}, classes={n: {k: r.bound(k + '+', k + '-', (i,)) for k in LINES} for i, n in enumerate(A.BINS)})
    D['cells'] = {c: {k: round(float(np.mean(D['lines'][k]['runs'][i])), 4) for k in LINES} for i, c in enumerate(cells)}
    for k, d in D['lines'].items(): d['verdict'] = word(d); d['verdict_add_agrees'] = bool((abs(d['v']) > d['add']) == (d['verdict'] != 'NOT SEEN'))
    return D
def show(D, Z):
    f = lambda d: f"{100 * d['v']:+.1f} points  ADDC [{100 * (d['v'] - d['addc']):+.1f}, {100 * (d['v'] + d['addc']):+.1f}]  ADD [{100 * (d['v'] - d['add']):+.1f}, {100 * (d['v'] + d['add']):+.1f}]"; print(f"THE 2 x 2 PAINTER SCREEN. Tuning letters ({D['letters']} letters, {D['places']} places): NOTHING HERE IS A RESULT. Readers trained on painted letters only, scored on real tuning letters.")
    for k, d in D['lines'].items(): print(f"{k}: {d['verdict']}  {f(d)}" + ('' if d['verdict_add_agrees'] else '  (the stricter ADD range does not agree)') + ('' if d['verdict'] != 'NOT SEEN' else '  This is not "no effect".'))
    print('Report-only. Over chance:'); [print(f'  {a:4s} {f(d)}') for a, d in D['over_chance'].items()]; [print(f'  {a:12s} {f(d)}') for a, d in D['report'].items()]; print('By cell, no range:', D['cells']); print('By class:'); [print(f'  {n:6s} {k:6s} {f(d)}') for n, q in D['classes'].items() for k, d in q.items()]; print('Training loss, mean:', {a: round(float(np.mean([m['train_loss'] for m in Z if m['arm'] == a])), 3) for a in E.ARMS})
def main():
    a = [x for x in sys.argv[1:] if x != '--dry']; dry = '--dry' in sys.argv; J = json.load(open(a[1])) if dry else real3.sel(a[1]); assert not os.path.exists(a[2]), 'REFUSED: already read'; R, Z = B.load(a[0], a[1], dry, S.CELLS, S.SEEDS); D = read(R, J, S.CELLS, S.SEEDS); show(D, Z); json.dump(D | dict(code=A.md5f(os.path.abspath(__file__)), rule=A.md5f(U.__file__), runs=len(Z)), open(a[2] + '.tmp', 'w'), indent=1); os.replace(a[2] + '.tmp', a[2])
if __name__ == '__main__': main()
