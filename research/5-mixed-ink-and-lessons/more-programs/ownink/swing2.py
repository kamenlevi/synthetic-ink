"""swing2.py SIDE SEED N WAY..: papyrus alone, no ink: the grey's swing in the stroke's OWN rim (8 to 28 px beside the ink, where the piece lies whole) against the same px of its twin; and the grey itself. If the twin is flatter, the choice of twins makes it so"""
import sys, json, numpy as np, maker as M, own as O
side, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = M.Side(json.load(open(f'{O.H}/sides.json'))[side], 38, seed); G = (slice(0, 5), slice(5, 11), slice(11, 17))
for w in sys.argv[4:]:
    A = []; K = []
    for i in range(n):
        q = M.make(S, w, i, seed); d = O.edt(q['lab'] != 1); m = O.quarter((d > 8) & (d <= 28) & (q['a'] >= 1)).mean((1, 3)) > .9
        if m.sum() < 30: continue
        f = lambda k: O.quarter(q[k].astype(np.float32)).mean((2, 4))[:, m]; a, b = f('ink'), f('twin'); A.append([[x[z].std(1).mean() for z in G] + [x[z].mean() for z in G] for x in (a, b)]); K.append(q['rec'][0])
    A = np.array(A); K = np.array(K); D = A[:, 1] - A[:, 0]; u = [D[K == k].mean(0) for k in np.unique(K)]; print(w, len(A), 'pairs,', len(u), 'strokes. own rim: swing, grey', A[:, 0].mean(0).round(1).tolist(), 'twin less rim', D.mean(0).round(1).tolist(), 'two errors by stroke', (2 * np.std(u, 0) / len(u) ** .5).round(1).tolist(), flush=True)
