"""lab inkspec lib.py: the 120 USED clear letters of side B (seed 900080, lab seen's list), nothing else. Every letter: L letter, N near bare (host), F far bare (twin's source), G2 far bare; (128,128,17) float32, sd = distance to the outline (<= 0 inside).
Places are split in two halves by their own fixed draw (seed 910500): TUNE sets ranges, CHECK tests them."""
import sys, os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
_a = sys.argv; sys.argv = ['cuts', 'none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0]); sys.argv = _a
ME = 'LABS/inkspec'
def letters():
    S = side(); J = S.J[:120]; u = np.unique(S.place[J]); g = np.random.default_rng(910500); t = set(u[g.permutation(len(u))[:len(u) // 2]]); S.tune = np.array([p in t for p in S.place]); return S, J
def get(S, i): return [z for z in np.moveaxis(S.x(i).astype(np.float32), 1, -1)]
fadew = lambda sd: np.interp(sd, (0, 6), (1, 0)).astype(np.float32)[..., None]
def put(H, Z, w): o = H + w * (Z - H); return np.where(H == 0, 0, np.clip(np.rint(o), 0, 255)).astype(np.float32)
