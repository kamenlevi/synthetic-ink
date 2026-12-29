""""""
import sys, numpy as np; sys.path.insert(0, 'LABS/scale128/code'); import real_grain as R
Z = np.load(f'{R.BIG}/FM_clearB.npz'); A = np.load(f'{R.BIG}/F_clearB.npy', mmap_mode='r'); sc = float(sys.argv[1]); look = np.array([.7, .7, .7, .7, .2, -.2, -.3, .5, 2., 2.8, 2.9, 2.7, 2.2, 1.7, .9, .3, -.3]); n = len(A); pl = Z['place']; nxt = [next(j for j in ((i + d) % n for d in range(1, n)) if pl[j] != pl[i]) for i in range(n)]
from functools import lru_cache
@lru_cache(8)
def patch(i, j): return np.array(A[nxt[i], 1]).astype(np.float32) + sc * look[:, None, None] * (Z['sd'][i] <= 0) if j == 0 else np.array(A[i, j]).astype(np.float32)
SD = Z['sd']; Z = dict(sd=SD, bad=Z['bad'], win=Z['win'])          # npz members re-read the file at every access: read once
class P:
    def __getitem__(s, k): q = patch(int(k[0]), int(k[1])); return q if len(k) == 2 else q[k[2]]
R.main(P(), Z['sd'], Z['bad'], Z['win'], pl, per=2)
