"""
C[b, l, k] = g[b, l] * s[l] * h[b, |k|] (h at 0 = 1). FINE / MID products of the painted spot = v' R v with v = (1, C of that layer's 21 pictures, 1 for brightness).
fit: a2, a3 = one factor each on h for 2 and for 3 layers apart (all bands, all layers), picked on one half of the places and read on the other; s is solved again each time so that FINE strength stays on version 8's."""
import sys, glob, json, numpy as np; HERE = 'LABS/'; LO = 4
def load(s): p = [np.load(f) for f in sorted(glob.glob(f'{HERE}/learned3/big/GR_{s}_*of*.npz'))]; return {k: np.concatenate([q[k] for q in p]) for k in p[0].files}
def tab(s, h): return json.load(open(f'{HERE}/match/out/T8_{s}_{h}.json'))
def draws(side, idx):
    """version 8's own three random numbers a letter, lab match's seeds: strength, brightness, depth shift"""
    return np.stack([np.random.default_rng([900060, ord(side), int(i)]).standard_normal(3) for i in idx])
def vec(T, z, a2=1., a3=1., s=None):
    """filter numbers with each letter's own strength and depth shift -> (n, 17, 23)"""
    L = np.arange(17); g, h, s = np.array(T['g']), np.array(T['h']) * np.array([1, a2, a3]), np.array(T['s'] if s is None else s); d = np.array(T['d']); sp = T['spread']; ln = lambda k, x: np.exp(sp.get(k, 0.) * x - .5 * sp.get(k, 0.) ** 2); F, fd, dz = ln('F', z[:, 0]), ln('d', z[:, 1]), sp.get('z', 0.) * z[:, 2]; v = np.zeros((len(z), 17, 23)); v[:, :, 0] = 1
    gs = np.stack([[np.interp(L - q, L, g[b] * s, left=0, right=0) for b in range(3)] for q in dz]) * F[:, None, None]; dd = np.stack([np.interp(L - q, L, d) for q in dz]); v[:, :, 22] = dd * fd[:, None]
    for b in range(3):
        for k in range(-3, 4): v[:, :, 1 + 7 * b + k + 3] = gs[:, b] * (1 if k == 0 else h[b, abs(k) - 1])
    return v
def paint(R, v):
    """R (n, 2, 4, 13, 23, 23), v (n, 17, 23) -> products (n, 2, 4, 13) of the painted spot"""
    O = np.zeros(R.shape[:4], np.float64)
    for d in range(4):
        for l in range(4, 17):
            if l - d >= LO: O[:, :, d, l - LO] = np.einsum('ni,nzij,nj->nz', v[:, l], R[:, :, d, l - LO], v[:, l - d], optimize=True)
    return O
def power(R, v):
    """FINE strength products alone (n, 13)"""
    return np.stack([np.einsum('ni,nij,nj->n', v[:, l], R[:, 0, 0, l - LO], v[:, l], optimize=True) for l in range(4, 17)], 1)
def link(P):
    """products (n, 2, 4, 13) -> links (n, 2, 3, 8) for 1, 2, 3 apart, layers 7..14"""
    return np.stack([P[:, :, d, 3:11] / np.sqrt(np.maximum(P[:, :, 0, 3:11] * P[:, :, 0, 3 - d:11 - d], 1e-9)) for d in (1, 2, 3)], 2)
def host(R): return R[:, :, :, :, 0, 0].astype(np.float64)
def solve(T, R, z, a2, a3, want):
    """s per layer so that the mean FINE log ratio, painted over host, equals `want` (13 layers)"""
    s = np.array(T['s'], float); H = .5 * np.log(host(R)[:, 0, 0])
    for _ in range(8): f = (.5 * np.log(np.maximum(power(R, vec(T, z, a2, a3, s)), 1e-9)) - H).mean(0); s[LO:] = np.clip(s[LO:] * np.clip((want + .01) / (f + .01), .6, 1.6), 0, 3)
    return s
rms = lambda e: float(100 * np.sqrt((e ** 2).mean()))
if __name__ == '__main__' and sys.argv[1] == 'fit':
    side = sys.argv[2]; Z = load(side); R, fit, pl = Z['R'], Z['fit'], Z['place']; lr, lh = link(Z['V'][:, 0].astype(np.float64)), link(host(R)); lf = np.stack([link(Z['V'][:, a].astype(np.float64)) for a in (1, 2)]).mean(0); res = {}
    print(f'side {side}: {len(pl)} letters, {len(set(pl))} places. link gap = real - paint, points, layers 7-14, 1 to 3 apart')
    for h in '01':
        T = tab(side, h); on = ~fit if h == '0' else fit; off = ~on; z = draws(side, Z['idx'])
        w = (.5 * np.log(np.maximum(paint(R[on], vec(T, z[on]))[:, 0, 0], 1e-9)) - .5 * np.log(host(R[on])[:, 0, 0])).mean(0)
        def cell(a2, a3): s = solve(T, R[on], z[on], a2, a3, w); return rms((lr[on] - link(paint(R[on], vec(T, z[on], a2, a3, s)))).mean(0)), a2, a3, s
        seen = {(a2, a3): cell(a2, a3) for a2 in np.arange(0, 1.01, .25) for a3 in np.arange(0, 1.01, .25)}; best = min(seen.values(), key=lambda c: c[0])          # coarse steps, then steps of .125 around the best
        for a2 in best[1] + np.array([-.125, 0, .125]):
            for a3 in best[2] + np.array([-.125, 0, .125]):
                if min(a2, a3) >= 0 and max(a2, a3) <= 1.25 and (a2, a3) not in seen: seen[a2, a3] = cell(a2, a3)
        best = min(seen.values(), key=lambda c: c[0])
        v8, new = (link(paint(R[off], v)) for v in (vec(T, z[off]), vec(T, z[off], *best[1:]))); e8, en, eh = (rms((lr[off] - x).mean(0)) for x in (v8, new, lh[off])); g8, gn = (rms((lr[off] - x).mean(0)[0, 1:]) for x in (v8, new)); u, ix = np.unique(pl[off], return_inverse=True); g = np.random.default_rng([910600, ord(side)]); D = []
        for _ in range(1000): c = np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix].astype(float); c /= c.sum(); D.append(rms(np.tensordot(c, lr[off] - v8, 1)) - rms(np.tensordot(c, lr[off] - new, 1)))
        print(f'  picked on half {h} ({on.sum()} letters): a2 {best[1]:.3f}, a3 {best[2]:.3f}, gap there {best[0]:.2f} | on the OTHER half ({off.sum()} letters): untouched spot {eh:.2f}, version 8 {e8:.2f}, new {en:.2f}, better by {e8 - en:.2f} [{np.quantile(D, .025):.2f}, {np.quantile(D, .975):.2f}] | FINE 2 and 3 apart {g8:.2f} -> {gn:.2f} | largest s {best[3].max():.2f}', flush=True); res[h] = dict(a2=best[1], a3=best[2], s=best[3].round(4).tolist())
    json.dump(res, open(f'{HERE}/learned3/out/DIALFAST_{side}.json', 'w'), indent=1)
if __name__ == '__main__' and sys.argv[1] == 'check':          # against lab match's painted pictures of version 8, as measured by lab fine's ruler
    for side in 'AB':
        if not glob.glob(f'{HERE}/learned3/big/GR_{side}_*'): continue
        Z = load(side); M = np.load(f'{HERE}/match/out/M8_{side}_1.npz'); c, i, j = np.intersect1d(Z['idx'], M['idx'], return_indices=True); P = np.zeros((len(i), 2, 4, 13))
        for h in '01': k = (Z['fit'][i] if h == '0' else ~Z['fit'][i]); P[k] = paint(Z['R'][i][k], vec(tab(side, h), draws(side, Z['idx'][i][k])))
        for nm, mine, arm in (('host', host(Z['R'][i]), 1), ('real', Z['V'][i, 0].astype(float), 0), ('paint', P, 4)):
            K = np.stack([M['cov'][j, arm], M['covm'][j, arm]], 1); Q = np.zeros_like(mine)
            for d in range(4):
                for l in range(4 + d, 17): Q[:, :, d, l - 4] = K[:, :, l, l - d]
            a, b = link(mine), link(Q); f = .5 * np.log(mine[:, 0, 0, 3:11] / Q[:, 0, 0, 3:11]); print(f'side {side} {nm:5s} {len(i)} letters | mean link, largest difference {100 * np.abs((a - b).mean(0)).max():.2f} points, FINE strength {np.abs(f.mean(0)).max():.4f} log')
