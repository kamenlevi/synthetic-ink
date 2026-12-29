"""lab inkphys loop/cutoff.py: the judge 11:32:31 (2). In the round's own painted CNN tasks, with fitcnn.py's own exchange (same seeds): how often is the borrowed mask cut off at the letter it is laid on (it covers part of that letter, so it is cut there)? Masks only, no score, no grey value.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
rd, vs = sys.argv[1], sys.argv[2].split(','); q = {}
for h in ('P4A', 'P4B'):
    for v in vs:
        A = {}
        for t in json.load(open(f'{HERE}/{rd}/TASKS_{h}_{v}.json'))['tasks']:
            n, fr, s = t['id'].split('|')
            if n != v or fr != 'crop' or 'cnn' not in t['fam']: continue
            for f in (t['A'], t['B']): f in A or A.setdefault(f, (lambda z: (z['K'].astype(bool), z['other'].astype(bool)))(np.load(f)))
            K, O = (np.concatenate([A[t['A']][k][t['ia']], A[t['B']][k][t['ib']]]) for k in (0, 1)); y = np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))]; r = np.random.default_rng([31, t['seed']]); ia, ib = np.flatnonzero(y == 0), np.flatnonzero(y == 1); sw = np.where(y == 0, r.choice(ib, len(y)), r.choice(ia, len(y)))          # fitcnn.data's own lines
            c = (O[sw] & K).any((1, 2)); q.setdefault((h, v), []).append((c[y == 0].mean(), c[y == 1].mean()))
        m = np.mean(q[h, v], 0); q[h, v] = m; print(h, v, f'borrowed mask cut off at the letter: real letters {m[0]:.3f}, painted letters {m[1]:.3f}, real minus painted {100 * (m[0] - m[1]):+.1f} points', flush=True)
    a, b = q[h, vs[0]], q[h, vs[1]]; d = [100 * (b[0] - a[0]), 100 * (b[1] - a[1]), 100 * ((b[0] - b[1]) - (a[0] - a[1]))]; print(h, f'{vs[1]} minus {vs[0]}: real {d[0]:+.1f}, painted {d[1]:+.1f}, gap {d[2]:+.1f} points:', 'WITHIN 5' if max(map(abs, d)) <= 5 else 'MORE THAN 5')
