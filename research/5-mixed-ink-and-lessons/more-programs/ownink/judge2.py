"""judge2.py: a fresh judge for lin.py and kinds.py: 900 crops of real strokes from the 'judge' windows teach.judge never used (bank from the 13th on), features and labels only -> teach/judge2_feats.npy, judge2_l.npy, out/judge2_windows.npy"""
import json, numpy as np, own as O, teach as E, lin
J = json.load(open(f'{O.H}/sides.json'))['judge']; L = J['bank'][12:]; assert not {tuple(q) for q in L} & {tuple(q) for q in J['real'] + J['bank'][:12]}; r = np.random.default_rng([2, 6]); X, Y, K = [], [], []; per = -(-900 // len(L))
for k, q in enumerate(L):          # as many crops a window, so that a window full of ink doesn't rule
    w = O.Win(*q); P = O.pieces(w); n = t = 0; V = []
    while P and n < per and t < 60 * per:
        t += 1; p = P[int(r.integers(len(P)))]; at = O.view(p, r)
        if at is None: continue
        l = w.b[at[0]:at[0] + O.T, at[1]:at[1] + O.T]
        if (O.inner(l) == 0).sum() < 1500: continue
        V.append(w.cut(*at)); Y.append(l.copy()); K.append(k); n += 1
    if V: X.append(lin.feats(np.array(V)))
np.save(f'{E.D}/judge2_feats.npy', np.concatenate(X)); np.save(f'{E.D}/judge2_l.npy', np.array(Y)); np.save(f'{O.H}/out/judge2_windows.npy', K); print('JUDGE2', len(K), 'crops of', len(set(K)), 'windows')
