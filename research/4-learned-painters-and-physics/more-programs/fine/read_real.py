"""
log-ratio = .5 * log(power letter / power bare) (so .05 = 5 % more rms). Placebo 1 = near bare vs far bare; placebo 2 = far 1 vs far 2; label shift. Intervals: places redrawn 2 000 x."""
import sys, glob, numpy as np
B = 'LABS/fine'; sides = sys.argv[1]; Z, M = {}, {}
for s in sides:
    p = [np.load(f) for f in sorted(glob.glob(f'{B}/out/S_real_{s}_*.npz'))]; ix = np.concatenate([q['idx'] for q in p]); o = np.argsort(ix); m = np.load(f'{B}/big/FM_{s}.npz')
    for k in p[0].files:
        if k not in ('idx', 'shift_d'): Z.setdefault(k, []).append(np.concatenate([q[k] for q in p])[o])
    assert (ix[o] == np.arange(len(m['place']))).all()
    for k in ('place', 'win', 'area', 'tmed', 'st', 'prof'): M.setdefault(k, []).append(m[k])
Z = {k: np.concatenate(v) for k, v in Z.items()}; M = {k: np.concatenate(v) for k, v in M.items()}; D = p[0]['shift_d']; grp = sys.argv[2] if len(sys.argv) > 2 else 'all'; dcl = np.concatenate([np.load(f'{B}/big/CLEAR40_{s}.npy') for s in sides]); tg = np.concatenate([np.load(f'{B}/big/LINEGAP_{s}.npy') for s in sides]); sel = dict(all=dcl > -1, near=dcl < 40, lone=dcl >= 40, line=tg == 'line', gap=tg == 'gap')[grp]; Z = {k: v[sel] for k, v in Z.items()}; M = {k: v[sel] for k, v in M.items()}; n = len(M['place']); u, pi = np.unique(M['place'], return_inverse=True); rg = np.random.default_rng(899000); BW = [np.bincount(rg.integers(0, len(u), len(u)), minlength=len(u))[pi].astype(float) for _ in range(2000)]; BW = np.stack(BW)
def ci(v, fmt='+.3f', st=None):
    """v (n,) -> mean [2.5, 97.5] over places"""
    g = np.isfinite(v); v = v[g]; w = BW[:, g]; b = (w @ v) / w.sum(1); return f'{v.mean():{fmt}} [{np.quantile(b, .025):{fmt}}, {np.quantile(b, .975):{fmt}}]'
def rat(num, den, fmt='.3f'):
    """ratio of sums (energy-weighted), sqrt -> rms ratio"""
    g = np.isfinite(num) & np.isfinite(den); a, b = num[g], den[g]; w = BW[:, g]; q = np.sqrt((w @ a) / (w @ b)); return f'{np.sqrt(a.sum() / b.sum()):{fmt}} [{np.quantile(q, .025):{fmt}}, {np.quantile(q, .975):{fmt}}]'
if __name__ == '__main__':
    print('group', grp, 'letters', n, 'places', len(u)); L = range(17); lr = lambda a, b: .5 * np.log(a / b); far = lambda k, *q: (Z[k][(slice(None), 2) + q] + Z[k][(slice(None), 3) + q]) / 2; bar = lambda k, *q: Z[k][(slice(None), slice(1, 4)) + q].mean(1)
    print('\n(0) mean grey bare | brightness letter - near | letter - far | near - far (core)')
    for l in L: print(l, f"{bar('mean', 0, l).mean():6.1f}", ci(Z['mean'][:, 0, 0, l] - Z['mean'][:, 1, 0, l], '+.2f'), ci(Z['mean'][:, 0, 0, l] - far('mean', 0, l), '+.2f'), ci(Z['mean'][:, 1, 0, l] - far('mean', 0, l), '+.2f'))
    for k in ('fine', 'mid'):
        print(f'\n(a) {k} core: rms bare | mean log ratio letter/near | letter/far | placebo near/far | placebo far1/far2 | letter/near divided by brightness')
        for l in L: a = Z[k][:, 0, 0, l]; q = Z[k][:, 1, 0, l]; print(l, f"{np.sqrt(bar(k, 0, l).mean()):5.2f}", ci(lr(a, q)), ci(lr(a, far(k, 0, l))), ci(lr(q, far(k, 0, l))), ci(lr(Z[k][:, 2, 0, l], Z[k][:, 3, 0, l])), ci(lr(a, q) - np.log(Z['mean'][:, 0, 0, l] / Z['mean'][:, 1, 0, l])))
    print('\n(a2) layers pooled: log ratio letter/near, letter/far, near/far')
    for k in ('fine', 'mid'):
        for a, b in ((0, 4), (4, 8), (8, 13), (13, 17)): f = lambda i: Z[k][:, i, 0, a:b].mean(1); fr = (f(2) + f(3)) / 2; print(k, f'layers {a}-{b - 1}', ci(lr(f(0), f(1))), ci(lr(f(0), fr)), ci(lr(f(1), fr)))
