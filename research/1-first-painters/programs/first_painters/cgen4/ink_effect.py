"""EXPLORATORY (look 1 numbers, split may leak on 0500P2): is the painted INK weaker at a new spot, or only its baseline? Effect = painted minus strength 0 at the SAME spot: in place gen - gen0,
new spot tp - blank0. Amplitude = projection of the mean effect on R = mean(real - gen0). 95 % CI: segments resampled. Also without 0500P2."""
import numpy as np
V = ['real', 'gen', 'gen0', 'blank', 'blank0', 'blank0t', 'paste', 'tp']; Z = [np.load(f'LABS/first_painters/data/cgen4/cloud_out_v1/cgen4/check/ROWS_{f}.npz') for f in (0, 1)]
P = np.concatenate([z['prof'] for z in Z]); st = np.concatenate([z['st'] for z in Z]); sg = np.concatenate([z['seg'] for z in Z]); k = {v: P[:, i] for i, v in enumerate(V)}; p2 = np.array([s[:8] in ('20250611', '20250716', '20250825') for s in sg])
for nm, keep in (('all', np.ones(len(st), bool)), ('without 0500P2', ~p2)):
    for b in ('faint', 'mid', 'strong'):
        ix = np.flatnonzero((st == b) & keep); us = np.unique(sg[ix]); by = [ix[sg[ix] == u] for u in us]; rng = np.random.default_rng(3)
        def f(i): R = (k['real'][i] - k['gen0'][i]).mean(0); n = R @ R; a = (k['gen'][i] - k['gen0'][i]).mean(0) @ R / n; c = (k['tp'][i] - k['blank0'][i]).mean(0) @ R / n; return a, c, a - c
        B = np.array([f(np.concatenate([by[j] for j in rng.integers(0, len(us), len(us))])) for _ in range(2000)]); v = f(ix); q = np.percentile(B, [2.5, 97.5], 0); R = (k['real'][ix] - k['gen0'][ix]).mean(0)
        print(f"{nm:15s} {b:6s} n {len(ix)} segs {len(us)} | " + ' | '.join(f'{n} {v[j]:.2f} [{q[0, j]:.2f}, {q[1, j]:.2f}]' for j, n in enumerate(('in place', 'new spot', 'difference'))) + f' | peak of real - no-ink {R.max():.1f} grey')
