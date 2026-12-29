"""frame_read2 on made-up letters (Gaussian noise SD .36, 1100 letters, 160 places): share of each word over 40 trials per truth"""
import sys, numpy as np; sys.path.insert(0, 'LABS/diverse_v3/v3b'); import frame_read2 as FR, frame_test as FT
from collections import Counter
def mk(r, F, j, a, bare):
    n = 1100; Z = {k: r.uniform(1, 12, n) for k in ('E3', 'qE3')} | {k: r.uniform(6, 10, n) for k in ('E4', 'qE4')} | dict(place=r.integers(0, 160, n)); Z['p'] = r.normal(0, .36, (n, 17)) + a * FT.tmpl(Z[F], j, True) + bare * FT.tmpl(Z['E3'], 1, True); Z['qp'] = r.normal(0, .36, (n, 17)) + bare * FT.tmpl(Z['qE3'], 1, True); return Z
for nm, F, j, a, bare in (('E3 +1 a 1', 'E3', 1, 1., 0), ('E4 0 a 1', 'E4', 0, 1., 0), ('no ink', 'E3', 0, 0., 0), ('no ink, bare structure .7 at E3', 'E3', 0, 0., .7)):
    print(nm, dict(Counter(FR.word(*(FR.side(mk(np.random.default_rng([q, s]), F, j, a, bare)) for s in (0, 1))).split(':')[0].split(' (')[0] for q in range(40))), flush=True)
