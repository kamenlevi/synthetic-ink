"""lab fine read_paint.py: paint against the same spot unpainted, core and edge. DVA4 / L1 / today; null = another bare spot (bareB); realB = faint marks (not a target). Intervals: places redrawn 2 000 x."""
import numpy as np, glob; B = 'LABS/fine/out'; g = np.random.default_rng(899100); R = {}
def load(k): fs = sorted(sum([glob.glob(f'{B}/S_{q}_*.npz') for q in k], [])); z = [np.load(f) for f in fs]; return {q: np.concatenate([a[q] for a in z]) for q in ('mean', 'fine', 'mid', 'cov', 'skew', 'patch', 'band', 'sdfine', 'sdmean', 'place')}
def ci(v, pl):
    u, ix = np.unique(pl, return_inverse=True); n = np.bincount(ix); s = np.bincount(ix, v); q = g.integers(0, len(u), (2000, len(u))); b = s[q].sum(1) / n[q].sum(1); return f'{v.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]'
S = {'DVA4 paint': ('dva4A', 'dva4B'), 'today rebuilt': ('today',), 'L1': ('L1',), 'faint marks': ('realB',), 'other bare spot': ('bareB',)}
for nm, k in S.items():
    z = load(k); pl = z['place']; lr = lambda q, r, a, b: .5 * np.log(z[q][:, 0, r, a:b].mean(1) / z[q][:, 1, r, a:b].mean(1)); d = z['mean'][:, 0] - z['mean'][:, 1]
    print(f'\n{nm}: {len(pl)} letters, {len(set(pl))} places'); print('  brightness core, layers 7..12:', d[:, 0, 7:13].mean(0).round(2).tolist(), ' edge:', d[:, 1, 7:13].mean(0).round(2).tolist(), ' 5-11 px outside:', d[:, 3, 7:13].mean(0).round(2).tolist())
    c = z['cov']; e = np.einsum('njii->nji', c); r = c / np.sqrt(e[:, :, :, None] * e[:, :, None, :]); lk = np.stack([r[:, :, l, l - 2] for l in range(8, 13)], -1).mean(-1)
    for t, v in (('fine rms, core, layers 6-10', lr('fine', 0, 6, 11)), ('fine rms, core, layers 8-12', lr('fine', 0, 8, 13)), ('fine rms, edge, layers 6-10', lr('fine', 1, 6, 11)), ('2-4 px rms, core, layers 6-10', lr('mid', 0, 6, 11)), ('fine skew, layers 6-10', (z['skew'][:, 0, 6:11] - z['skew'][:, 1, 6:11]).mean(1)), ('fine patchiness, layers 6-10', (z['patch'][:, 0, 6:11] - z['patch'][:, 1, 6:11]).mean(1)), ('fine link 2 layers apart, 8-12', lk[:, 0] - lk[:, 1])): print(f'  {t:32s}', ci(v, pl))
