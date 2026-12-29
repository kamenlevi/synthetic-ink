"""lab ink0211 look1.py (the test page): letter against its OWN surroundings, per layer and distance, on lab fine's patches; arms letter / near / far1 / far2 share one mask.
"""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np
F = 'LABS/fine/big'; H = 'LABS/ink0211'
E = [-99, -18, -13, -9, -6, -4, -2, 0, 2, 5, 8, 12, 16, 24, 40]  # px, minus = inside the outline
def patch(X, sd, bad):
    """X (4, 17, H, W) -> mean (4, bins, 17), n (bins,)"""
    o = np.full((X.shape[0], len(E) - 1, 17), np.nan, np.float32); n = np.zeros(len(E) - 1, int); ok = (X > 0).all((0, 1))
    for b in range(len(E) - 1):
        k = (sd > E[b]) & (sd <= E[b + 1]) & ok & ((sd <= 0) | ~bad); n[b] = k.sum()
        if n[b] >= 30: o[:, b] = X[:, :, k].astype(np.float32).mean(-1)
    return o, n
def stats(t):
    M = np.load(f'{F}/FM_clear{t}.npz'); A = np.load(f'{F}/F_clear{t}.npy', mmap_mode='r'); sd, bad = M['sd'], M['bad']; R = [patch(np.array(A[i, :4]), sd[i], bad[i]) for i in range(len(A))]
    sc = M['scroll'].astype(str) if 'scroll' in M.files else np.array(['PHercParis4'] * len(A)); np.savez_compressed(f'{H}/out/L1_{t}.npz', m=np.stack([r[0] for r in R]), n=np.stack([r[1] for r in R]), place=M['place'].astype(str), win=M['win'].astype(str), scroll=sc, tmed=M['tmed'], yx=M['yx'][:, 0]); print(t, len(R), 'patches; ring 5-16 px present in', int(np.isfinite(np.stack([r[0] for r in R])[:, 0, 9:12, 0]).any(1).sum()))
def test():
    g = np.random.default_rng(1); y, x = np.mgrid[:128, :128]; sd = np.hypot(y - 64, x - 64) - 25; X = np.repeat(g.normal(100, 10, (1, 17, 128, 128)), 4, 0); X[0, 4:9] += 8 * (sd <= 0); X = np.clip(X.round(), 1, 255).astype(np.uint8); o, n = patch(X, sd, np.zeros_like(sd, bool)); d = (o[0] - o[1]); print('planted +8 at layers 4-8, bins inside', d[1:7, 4:9].mean().round(2), 'outside', np.nanmean(d[7:, :]).round(3), 'other layers', np.nanmean(d[1:7, 10:]).round(3), 'n', n.tolist())
if __name__ == '__main__': test() if sys.argv[1] == 'test' else stats(sys.argv[2])
