"""sweep_width.py GAIN: how much of its gap does a winner lose in the filed width check (both maps at the parent's best width), made-up maps? Winners by width alone (1 or 2 px a side wider than the parent; parent as narrow, or parent just right and the winner too wide) and winners by contrast alone. Letters 21 px wide, smooth noise."""
import sys; sys.path.insert(0, '.'); import two as X, selftest_two as T, numpy as np
g = float(sys.argv[1]); px = X.Q.frozen()[1]; A = dict(p2=T.drawn(g, -2), p1=T.drawn(g, -1), ok=T.drawn(g, 0), o1=T.drawn(g, 1), o2=T.drawn(g, 2), b2=T.drawn(1.3 * g, -2), b0=T.drawn(1.3 * g, 0)); M = []; R = []
import io, contextlib
for s in (0, 1):
    with contextlib.redirect_stdout(io.StringIO()): y = T.world(X, px, list(A.values()), nw=8, seed=s)[1]
    M.append((y['letter'] - y['near']).mean(2)); R.append(X.share(y['ink'].sum(1), y['rim'].sum(1)))
M = dict(zip(A, np.mean(M, 0).T)); R = dict(zip(A, np.mean(R, 0))); 
for kind, p, c in (('WIDTH  parent 2 px too narrow, winner right', 'p2', 'ok'), ('WIDTH  parent 1 px too narrow, winner right', 'p1', 'ok'), ('WIDTH  parent 2 too narrow, winner 1 too narrow', 'p2', 'p1'), ('WIDTH  parent right, winner 1 px too wide', 'ok', 'o1'), ('WIDTH  parent right, winner 2 px too wide', 'ok', 'o2'), ('BETTER contrast x 1.3, both 2 px too narrow', 'p2', 'b2'), ('BETTER contrast x 1.3, both right', 'ok', 'b0')):
    q = int(np.argmax(M[p])); g0 = M[c][2] - M[p][2]; g1 = M[c][q] - M[p][q]; qc = int(np.argmax(M[c])); g2 = M[c][qc] - M[p][q]; print(f'gain {g}: {kind:48s} as drawn {g0:+.4f}, parent best {X.RS[q]:+d}, lost {1 - g1 / g0 if g0 > 0 else float("nan"):+.0%}; RIM parent {R[p]:.3f}, winner {R[c]:.3f}')
