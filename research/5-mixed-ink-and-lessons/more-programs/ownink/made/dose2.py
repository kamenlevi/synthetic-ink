"""dose2.py: made/dose.py again with lab mark2's MENDED ruler (mark/can2.py 2683da22: only px where the face is found). 74 bare 'look' fields of 0139, no net. Against real ink's own numbers from the 453 strokes lab mark2 read (can/px), all as ink over bare: following, height, forecast (greys beneath), px used.
  dose2.py lay NAME K OF ARM...   ARM = kind:share:dose      dose2.py say NAME      dose2.py real"""
import sys, os, json, time, glob; H_ = 'LABS/'; sys.path[:0] = [f'{H_}/mark', f'{H_}/ownink/made']; import made as MD, can2 as C, numpy as np; L, W = C.L, C.W; OUT = f'{H_}/ownink/made'
def lay(name, k, of, *arms):
    t = time.time(); w = np.load(f'{C.C_}/W_px.npy'); o = {'arms': np.array(arms)}; A = [a.split(':') for a in arms]
    for i, d in enumerate(L.full('look')):
        for j, s in enumerate(('tar', 'bar')):
            n = 2 * i + j
            if n % int(of) != int(k): continue
            X = d[s]['V']; m = L.wide(d) > .5; r = W.edt(d['m']) > 2; Y = [X] + [MD.lay(X, m, float(D), np.random.default_rng([7, n]), kd, share=float(sh))[0] for kd, sh, D in A]; o[f'F{n}'] = np.array([C.one(y, r, w)[0] for y in Y])
    np.savez(f'{OUT}/dose2_{name}_{k}.npz', **o); print('DOSE2 LAID', name, k, len(o) - 1, 'fields', round(time.time() - t), 's')
def four(a, b, q=slice(None)):
    """a, b [units, 5] -> following, height, forecast, share of px used: a over b"""
    s, u = a[q].sum(-2), b[q].sum(-2); f = lambda z: z[..., 0] / z[..., 1]; h = lambda z: np.sqrt(z[..., 2] / z[..., 3]); p = lambda z: np.sqrt(z[..., 1] / z[..., 3]); return np.stack([f(s) / f(u), h(s) / h(u), p(s) / p(u), (s[..., 3] / s[..., 4]) / (u[..., 3] / u[..., 4])], -1)
def show(t, a, b, seed=3): r = np.random.default_rng(seed).integers(0, len(a), (3000, len(a))); v, z = four(a, b), np.percentile(four(a, b, r), (2.5, 97.5), 0); print(f'  {t:22s}' + ' | '.join(f'{x:.2f} [{l:.2f}, {h:.2f}]' for x, l, h in zip(v, *z)))
def real():
    Q = [np.load(f) for f in sorted(glob.glob(f'{C.C_}/px/LEVEL_y139*_new.npz'))]; Q = [q for q in Q if len(q['I'])]; I, B, who = (np.concatenate([q[k] for q in Q]) for k in ('I', 'B', 'who')); u, i = np.unique(who, return_inverse=True); pl = lambda T: np.stack([np.bincount(i, T[:, k], len(u)) for k in range(5)], 1); show(f'REAL INK {len(I)}', pl(I[:, 0]), pl(B[:, :, 0].sum(1)))
def say(name):
    z = {}; [z.update(dict(np.load(f))) for f in glob.glob(f'{OUT}/dose2_{name}_[0-9].npz')]; F = np.array([z[f'F{i}'] for i in range(len(z) - 1)]); F = F[0::2] + F[1::2]; print('  ink over bare:       FOLLOWING | HEIGHT | FORECAST (greys beneath) | PX USED'); real(); [show(str(a), F[:, j], F[:, 0]) for j, a in enumerate(z['arms'], 1)]
if __name__ == '__main__': globals()[sys.argv[1]](*sys.argv[2:])
