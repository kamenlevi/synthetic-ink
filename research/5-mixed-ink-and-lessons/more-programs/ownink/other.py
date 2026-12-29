"""other.py PACK SEED N: N crops of real strokes in place and N bare crops from another roll that may teach (new0841a, new0009b) -> T9 OWNINK/teach/other_PACK_SEED.npy, in teach.py's form"""
import sys, numpy as np, maker as M, own as O, teach as Q
p, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); assert p in ('new0841a', 'new0009b'); k = len(np.load(f'{O.L}/{p}_b.npy', mmap_mode='r')); r = np.random.default_rng([seed, 9]); S = M.Side(dict(bank=[[p, int(i)] for i in r.permutation(k)[:60]], ground=[], largest=10000), 600, 0); V, L = np.zeros((2 * n, O.Z, O.T, O.T), np.uint8), np.zeros((2 * n, O.T, O.T), np.uint8)
for i in range(n):
    at = None
    while at is None: q = S.P[min(int(np.searchsorted(S.cum, r.random())), len(S.P) - 1)]; at = O.view(q, r)
    V[2 * i], L[2 * i] = q.w.cut(*at), Q.label(q.w, *at, [z.k for z in S.P if z.w is q.w]); V[2 * i + 1] = M.real(None, r, False, S.bank)[0]
Q.keep(f'{Q.D}/other_{p}_{seed}', V, L); print(p, len(S.P), 'strokes', len(S.bank), 'windows', n, 'crops CUT DONE')
