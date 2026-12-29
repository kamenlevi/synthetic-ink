"""the paint file before it is read: all 80 letters there, sizes, no holes, ink and twin alike outside the region. No reader."""
import sys, numpy as np; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code']; import see4f as S; s = S.side(); J = S.letters(s); Z, pos = S.painted(); print({k: (v.shape, str(v.dtype)) for k, v in Z.items()}); k = [pos[int(i)] for i in J]; bad = 0
for i, r in zip(J, k):
    sd = s.sd[i][S.c, S.c]; near = s.x(i)[1][:, S.c, S.c].astype(float); m = sd > 6
    for a in ('ink', 'bare', 'lin', 'lin_t'): v = Z[a][r].astype(float); bad += (not np.isfinite(v).all()) or np.abs(v - near)[:, m].max() > 1 or v[:, sd <= 0].std() < 1
print(len(J), 'letters,', bad, 'faults; spread inside outlines', {a: round(float(np.mean([Z[a][r][:, s.sd[i][S.c, S.c] <= 0].astype(float).std() for i, r in zip(J, k)])), 2) for a in ('ink', 'bare', 'lin', 'lin_t')})
