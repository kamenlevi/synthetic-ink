"""kinds.py KIND.. : 38 strokes in place plus a kind, less the 38 alone, and less the 38 plus as many moved crops; whole WINDOWS of the judge and the draws (1 to 4) drawn again; 95 and 99 in 100. KIND: a name with {s} for the draw"""
import sys, os, json, numpy as np, own as O
two = len(sys.argv) > 1 and sys.argv[1] == 'JUDGE2'; D = f'{O.H}/out/{"lin2" if two else "lin"}_'; f = f'{O.H}/out/{"judge2" if two else "judge"}_windows.npy'; sys.argv[1:2] = [] if two else sys.argv[1:2]
if not os.path.exists(f):          # the judge's crops drawn once more as teach.judge drew them (300, seed 1), only the window's number kept
    J = json.load(open(f'{O.H}/sides.json'))['judge']; r = np.random.default_rng([1, 6]); w = [O.Win(*q) for q in J['real'] + J['bank'][:12]]; P = [p for q in w for p in O.pieces(q)]; Y = np.load('DISK/Prizes/OWNINK/teach/judge_l.npy'); K = []
    while len(K) < 300:
        p = P[int(r.integers(len(P)))]; at = O.view(p, r)
        if at is None: continue
        l = p.w.b[at[0]:at[0] + O.T, at[1]:at[1] + O.T]
        if (O.inner(l) == 0).sum() < 1500: continue
        assert (l == Y[len(K)]).all(); K.append(w.index(p.w))
    np.save(f, K)
W = np.load(f); r = np.random.default_rng(1); g = lambda k: np.load(D + k.replace(',', '+').replace(':', '-') + '_a.npy'); u = np.unique(W); at = {k: np.flatnonzero(W == k) for k in u}
def word(name, X):          # X (draws, crops)
    m = [np.nanmean(X[r.integers(0, len(X), len(X))][:, np.concatenate([at[k] for k in r.choice(u, len(u))])]) for _ in range(4000)]; q = np.percentile(m, (2.5, 97.5, .5, 99.5)); print(f'{name:52s} {np.nanmean(X):+.4f}  95 [{q[0]:+.3f}, {q[1]:+.3f}]  99 [{q[2]:+.3f}, {q[3]:+.3f}]  by draw', np.nanmean(X, 1).round(3).tolist(), flush=True)
S = [int(k) for k in os.environ.get('DRAWS', '1,2,3,4,5,6,7,8' if two else '1,2,3,4').split(',')]
for k in sys.argv[1:]:
    A = np.array([g(f'place_x_38_{s},' + k.format(s=s)) for s in S]); word(k + ' less 38 alone', A - np.array([g(f'place_x_38_{s}') for s in S]))
    if 'made_wide' not in k: word(k + ' less 38 + moved', A - np.array([g(f'place_x_38_{s},made_wide_38_{s}:own') for s in S]))
    if os.path.exists(D + (f'place_x_38_{S[0]},' + k.format(s=S[0])).replace(',', '+').replace(':own', '') .replace(':', '-') + '-bare_a.npy'): word(k + ' less ITS BARE PAPYRUS ALONE', A - np.array([g(f'place_x_38_{s},' + k.format(s=s).replace(':own', '') + ':bare') for s in S]))
