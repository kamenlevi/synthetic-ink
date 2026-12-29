""""""
import sys, warnings; warnings.simplefilter('ignore'); sys.path.insert(0, 'LABS/fine/code'); from read_real import *
def props(j):
    """crop j -> dict name -> (n,17)"""
    g = lambda k, *q: Z[k][(slice(None), j) + q].astype(np.float64); ln = lambda a: .5 * np.log(a); P = {}
    P['bright'] = g('mean', 0); P['sd_all'] = ln(g('var')); P['fine_rms'] = ln(g('fine', 0)); P['mid_rms'] = ln(g('mid', 0)); P['fine_rms/bright'] = P['fine_rms'] - np.log(P['bright'])
    for i, s in enumerate(('0-.7', '.7-1', '1-1.4', '1.4-2', '2-2.8', '2.8-4', '4-5.6', '5.6-8')): P[f'band {s}'] = ln(g('band', i))
    P['tilt fine (b0/b3)'] = P['band 0-.7'] - P['band 1.4-2']; P['skew'] = g('skew'); P['kurt'] = np.log(g('kurt')); q = g('quant'); sc = np.sqrt(g('fine', 0)); P['p99-p50 /rms'] = (q[:, 8] - q[:, 4]) / sc; P['p50-p1 /rms'] = (q[:, 4] - q[:, 0]) / sc
    J = g('J'); tr = J[:, 0] + J[:, 1]; P['coherence'] = np.sqrt((J[:, 0] - J[:, 1]) ** 2 + 4 * J[:, 2] ** 2) / tr; P['x-y gradient'] = (J[:, 0] - J[:, 1]) / tr; P['grad/rms'] = ln(tr) - P['fine_rms']
    A = g('acf'); f0 = g('fine', 0)[:, None, None]; r = (A / f0).mean(2)
    for i, L in enumerate((1, 2, 3, 4)): P[f'acf lag {L}'] = r[:, i]
    P['patchiness fine'] = g('patch'); P['patchiness bright'] = np.log(g('patchmean'))
    for nm in ('cov', 'covm'):
        c = g(nm); d = np.sqrt(np.einsum('nii->ni', c)); c = c / (d[:, :, None] * d[:, None, :])
        for L in (1, 2, 4, 6): v = np.full((n, 17), np.nan); v[:, L:] = np.stack([c[:, l, l - L] for l in range(L, 17)], 1); P[f'{"fine" if nm == "cov" else "mid"} corr with {L} layers lower idx'] = v
    e, h = g('fine', 1), g('fine', 3); P['fine edge/core'] = ln(e) - P['fine_rms']; P['fine halo/core'] = ln(h) - P['fine_rms']; P['bright core-halo'] = g('mean', 0) - g('mean', 3); P['bright core-edge'] = g('mean', 0) - g('mean', 1); return P
def zs(v):
    g = np.isfinite(v); w = BW[:, g]; b = (w @ v[g]) / w.sum(1); return v[g].mean(), v[g].mean() / b.std()
if __name__ == '__main__':
    P = [props(j) for j in range(4)]; rows = []
    print('group', grp, 'letters', n, 'places', len(u), '| per property: layer groups 0-3, 4-7, 8-12, 13-16: effect in sd of bare (z letter-near ; z near-far placebo)')
    for k in P[0]:
        s = []; sd = np.nanstd(P[1][k], axis=0); m = 0
        for a, b in ((0, 4), (4, 8), (8, 13), (13, 17)):
            if np.isnan(P[0][k][:, a:b]).all(): s.append('-'); continue
            f = lambda j: np.nanmean(P[j][k][:, a:b] / sd[a:b], 1); d, z = zs(f(0) - f(1)); _, zp = zs(f(1) - (f(2) + f(3)) / 2); s.append(f'{d:+.2f} ({z:+.1f}; {zp:+.1f})'); m = max(m, abs(z))
        rows.append((m, k, s))
    for m, k, s in sorted(rows, reverse=True): print(f'{k:34s}', ' | '.join(f'{q:22s}' for q in s))
