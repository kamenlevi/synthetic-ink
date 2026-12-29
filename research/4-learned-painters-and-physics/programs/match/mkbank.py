""""""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *
s, b = sys.argv[1], int(sys.argv[2]); S = Side(s); W = b + 4; NB = {32: 3000, 16: 8000, 8: 20000}[b]; g = np.random.default_rng([909500, ord(s), b]); up = np.unique(S.place); per = int(np.ceil(NB / len(up))); I_, F_, T_, J_ = [], [], [], []
from collections import defaultdict
want = defaultdict(list)
for p in up:
    c = np.flatnonzero(S.place == p); n = 0
    for _ in range(per * 40):
        if n >= per: break
        j = int(g.choice(c)); y, x = (int(v) for v in g.integers(8, 121 - W, 2)); d = S.sd[j][y:y + W, x:x + W]
        if (d <= 0).mean() < .08: continue
        want[j].append((y, x)); n += 1
for j in sorted(want):
    A = S.x(j)[:3].astype(np.float32); K = (S.sd[j] <= 2) & (A[1] > 0).all(0); lev = A[1][:, K].mean(1)[:, None, None]; ok = (A[0] > 0).all(0) & (A[2] > 0).all(0)
    for y, x in want[j]:
        q = (slice(y, y + W), slice(x, x + W))
        if not ok[q].all(): continue
        I_.append(np.rint(A[0][(slice(None),) + q] - lev).astype(np.int16)); F_.append(np.rint(A[2][(slice(None),) + q] - lev).astype(np.int16)); T_.append(cv2.resize(np.clip(S.sd[j][q], -8, 6).astype(np.float32), (8, 8), interpolation=cv2.INTER_AREA).ravel()); J_.append(j)
np.savez(f'{HERE}/BANK_{s}_{b}.npz', ink=np.array(I_), bare=np.array(F_), sd8=np.array(T_, np.float32), donor=np.array(J_), place=S.place[J_], side=s, block=b); print(s, b, 'blocks', len(I_), 'letters', len(set(J_)), 'places', len(set(S.place[J_])), 'MB', os.path.getsize(f'{HERE}/BANK_{s}_{b}.npz') // 10 ** 6)
