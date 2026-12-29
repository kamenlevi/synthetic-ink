"""lab match base.py: shared loading. Clear patches = lab fine's crops (0 letter, 1 near bare, 2 far 1, 3 far 2). Side X = the training half of side X only. Places are split in two fixed halves: FIT (sets dials) and TEST (measures)."""
import sys, os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
FINE = 'LABS/fine'; HERE = 'LABS/match'
sys.path[:0] = [f'{FINE}/code', 'LABS/learned/code']
import numpy as np, cv2, json
cv2.setNumThreads(1)
from meas import measure, G
import clear2 as C2
class Side:
    def __init__(s, side):
        s.side = side; M = np.load(f'{C2.OUT}/FM_clear{side}.npz'); s.sd, s.bad, s.win, s.place = M['sd'], M['bad'], M['win'].astype(str), M['place'].astype(str)
        s.fn = f'{C2.OUT}/F_clear{side}.npy'; A = np.load(s.fn, mmap_mode='r'); s.off, s.sh = A.offset, A.shape[1:]; s.n = A.shape[0]; del A; s.sz = int(np.prod(s.sh))
        S, d = C2.surf(side); s.s = np.array([S.get(w, d) for w in s.win]); s.known = np.array([w in S for w in s.win])
        u = np.unique(s.place); g = np.random.default_rng([900000, ord(side)]); fit = set(u[g.permutation(len(u))[:len(u) // 2]]); s.fit = np.array([p in fit for p in s.place])
    def x(s, i): return np.fromfile(s.fn, np.uint8, s.sz, offset=s.off + i * s.sz).reshape(s.sh)
BOX = C2.cen(C2.BOX)
def core(sd):
    m = (sd <= -2) & BOX; return m if m.sum() >= 40 else (sd <= 0) & BOX
