"""patches.py (lab mark): do real strokes hold smooth even patches that hide the fibre pattern (INKPHYSICS 18:03), and does the ink that has them (INK_NOFINE.json) look like real ink by the same numbers? No net. Same 453 strokes and bare fields as the test page, read along the smoothed face at 13 depths; E = strength of the fine greys round a px (Gauss 4 px), over the stroke px.
  patches.py rows PACK.. | say"""
import sys, glob, json, zlib; sys.path.insert(0, 'LABS/inkphysics/code'); import level as V, measure as Q, twins as W, ink, numpy as np; H, N, DS, NS = W.H, W.N, Q.DS, Q.NS; T_ = f'{H}/patch'; QU = (2, 5, 10, 25, 50, 75, 90, 95, 98); NF = json.load(open('LABS/inkphysics/out/INK_NOFINE.json')); NF = {k: tuple(v) if isinstance(v, list) else v for k, v in NF.items()}
NAMES = [f'strength round a px, {q} of 100 (log)' for q in QU] + ['strength, all', 'bright where smooth (corr)', 'grey where smoothest fifth, less mean', 'skewness', 'mean grey']; K = len(NAMES)
def stats(X, m):
    f, ok = W.face(X)
    if ok[m].mean() < .85: return np.zeros((K, NS), np.float32), ok
    u = W.U
    try: W.U = DS; P = W.sheet(X, Q.smooth(f, ok)); s, g = W.split(P)
    finally: W.U = u
    k = W.edt(m) > 2; E = np.log(np.stack([W.g(p * p, 4.) for p in g])[:, k] + 1.) / 2; B = np.stack([W.g(p, 4.) for p in P])[:, k]; z = g[:, k]; b = B - B.mean(1, keepdims=True); e = E - E.mean(1, keepdims=True); low = E <= np.percentile(E, 20, axis=1)[:, None]
    return np.stack([*np.percentile(E, QU, axis=1), np.log(z.std(1)), -(b * e).mean(1) / (b.std(1) * e.std(1) + 1e-6), (b * low).sum(1) / low.sum(1), (z ** 3).mean(1) / (z.std(1) ** 3 + 1e-6), P[:, k].mean(1)]).astype(np.float32), ok
def look_at(X, m, bare=None):
    a, ok = stats(X, m); c = np.zeros_like(a)
    if bare is None and a.any(): c = stats(ink.paint(X, m.astype(np.float32), NF, zlib.crc32(X.tobytes())), m)[0]
    return np.stack([a, c]), ok
def rows(*ps):
    V.table = look_at; V.H = T_
    for p in ps: V.rows(p, 'new')
def say():
    F = [np.load(f) for f in sorted(glob.glob(f'{T_}/LEVEL_y139*_new.npz'))]; F = [q for q in F if len(q['I'])]; I, B, who = (np.concatenate([q[k] for q in F]) for k in ('I', 'B', 'who')); good = (B[:, :, 1, 9] != 0).all((1, 2)); u, ui = np.unique(who[good], return_inverse=True); r = np.random.default_rng(1).integers(0, len(u), (2000, len(u))); n = np.bincount(ui).astype(float); print(len(I), 'strokes,', int(good.sum()), 'with a face under made ink too; depth below the smoothed face, px:', ' '.join('%6d ' % d for d in DS), '  * = over 3 errors'); I, B = I[good], B[good]
    for j, nm in enumerate(NAMES):
        for t, A in (('real ink', I[:, 0] - B[:, :, 0].mean(1)), ('made, nf', (B[:, :, 1] - B[:, :, 0]).mean(1)), ('bare', B[:, 0, 0] - B[:, 1, 0])): S = np.stack([np.bincount(ui, c, len(u)) for c in A[:, j].T], 1); v = S.sum(0) / n.sum(); e = (S[r].sum(1) / n[r].sum(1)[:, None]).std(0); print('  %-38s %-9s' % (nm if t == 'real ink' else '', t), ' '.join('%+6.3f%s' % (a, '*' if abs(a) > 3 * c else ' ') for a, c in zip(v, e)))
if __name__ == '__main__': dict(rows=rows, say=say)[sys.argv[1]](*sys.argv[2:])
