"""lab learned3 profile.py: do real letters differ from each other in their brightness-by-depth (and detail-by-depth) curve more than bare spots do? = is there letter-to-letter ink variety that version 9 lacks? From the ruler files only (M11), no fit, no reader.
Per letter: curve(real) - curve(near bare), 17 layers, inside the stroke. Compared: near - far 1, far 1 - far 2, paint - near. Places redrawn 500 times."""
import sys, glob, numpy as np
def load(s): p = [np.load(f) for f in sorted(glob.glob(f'LABS/match/out/M11_{s}_*.npz'))]; return {k: np.concatenate([q[k] for q in p]) for k in ('mean', 'fine', 'place')}
for s in 'AB':
    Z = load(s); B = Z['mean'][:, :, 0]; F = .5 * np.log(np.maximum(Z['fine'][:, :, 0], 1e-3)); u, ix = np.unique(Z['place'], return_inverse=True); g = np.random.default_rng([919000, ord(s)]); W = [np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix].astype(float) for _ in range(500)]
    for nm, v in (('BRIGHTNESS (grey)', B), ('DETAIL (log)', F)):
        D = dict(real_near=v[:, 0] - v[:, 1], near_far=v[:, 1] - v[:, 2], far_far=v[:, 2] - v[:, 3], real_far=v[:, 0] - v[:, 2], paint_near=v[:, 4] - v[:, 1]); lev = lambda d: d[:, 4:14].mean(1); shp = lambda d: d[:, 4:14] - d[:, 4:14].mean(1)[:, None]; rob = lambda x, w=None: np.sqrt(np.average((x - np.average(x, axis=0, weights=w)) ** 2, axis=0, weights=w).mean())
        print(f'side {s} {nm}: letter-to-letter spread over layers 4-13: of the level | of the shape (level taken off)')
        for k, d in D.items(): a, b = lev(d), shp(d); ca, cb = ([rob(q, w) for w in W] for q in (a, b)); print(f'   {k:11s} {rob(a):.3f} [{np.quantile(ca, .025):.3f}, {np.quantile(ca, .975):.3f}] | {rob(b):.3f} [{np.quantile(cb, .025):.3f}, {np.quantile(cb, .975):.3f}]')
        a, b = D['real_far'], D['near_far']; e = [rob(shp(a), w) ** 2 - rob(shp(b), w) ** 2 for w in W]; h = [rob(lev(a), w) ** 2 - rob(lev(b), w) ** 2 for w in W]; q = lambda e, m: f'{np.sign(m) * np.sqrt(abs(m)):+.3f} (variance {m:+.4f} [{np.quantile(e, .025):+.4f}, {np.quantile(e, .975):+.4f}])'
        print('   real - far minus near - far (same far spot; what ink adds):', 'level', q(h, rob(lev(a)) ** 2 - rob(lev(b)) ** 2), '| shape', q(e, rob(shp(a)) ** 2 - rob(shp(b)) ** 2))
        a, b = np.linalg.eigvalsh(np.cov(shp(D['real_near']).T))[::-1][:4], np.linalg.eigvalsh(np.cov(shp(D['far_far']).T))[::-1][:4]; print('   main shape directions, variance: real - near', a.round(3).tolist(), '| far - far', b.round(3).tolist())
