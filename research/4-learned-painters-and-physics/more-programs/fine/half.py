"""lab fine half.py: how far inside the teacher's outline has clear ink's signal fallen to half? (the judge 2026-12-22 00:20:04). Per side, layers 8-12, letter against near bare on the same px, 2 px steps.
Definition: full = mean over 18 px or more inside; none = 4-11 px OUTSIDE the outline (px the teacher calls bare); half = none + (full - none) / 2. Going outwards from 18 px, the first place where the profile (2 px bins, linear between bin centres) falls below half. Twice: FINE (log rms ratio) and brightness (grey).
Interval: places redrawn 2 000 x, the whole thing redone each time; 'never' = no crossing down to the outline's edge or outside it. CAN'T TELL = more than 5 % of redraws never cross, or the interval is wider than 10 px.
Disclosed: written after DEPTH.txt (coarse bins) was read. A test on made-up strokes comes first."""
import sys; av = sys.argv[1:]; sys.argv = ['x']; sys.path.insert(0, 'LABS/fine/code'); import numpy as np; from meas import G
F = 'LABS/fine/big'; ED = np.arange(-12, 31, 2.); CB = (ED[:-1] + ED[1:]) / 2; nb = len(CB); box = np.zeros((128, 128), bool); box[32:96, 32:96] = True
def prof(L, N, depth, ok):
    """L, N (5 layers,128,128) -> per bin: (n, FINE power letter, near, grey letter, near); last bin = 18+, first = 4-11 px outside"""
    k = ok & box; o = []
    for x in (L, N): x = np.moveaxis(x, 0, -1).astype(np.float32); o += [((x - G(x, 2.)) ** 2).mean(-1)[k], x.mean(-1)[k]]
    d = depth[k]; ix = np.digitize(d, ED) - 1; g = (ix >= 0) & (ix < nb); c = lambda w: np.concatenate([np.bincount(ix[g], w[g], nb), [w[(d <= -4) & (d >= -11)].sum(), w[d >= 18].sum()]]); n = c(np.ones(len(d))); return np.stack([n] + [c(o[j]) / np.maximum(n, 1) for j in (0, 2, 1, 3)])
def cross(p, none, full):
    h = none + (full - none) / 2; j = np.flatnonzero(CB <= 18)[::-1]
    for a, b in zip(j[:-1], j[1:]):
        if p[b] < h <= p[a]: return CB[b] + 2 * (h - p[b]) / (p[a] - p[b])
        if p[a] < h: return CB[a]
    return np.nan
def solve(P, pl, nm):
    n = P[:, 0]; u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng(895000); W = np.vstack([np.ones(len(pl))] + [np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(2000)]); out = {}
    for sig, v in (('FINE', .5 * np.log(np.maximum(P[:, 1], 1e-6) / np.maximum(P[:, 2], 1e-6))), ('brightness', P[:, 3] - P[:, 4])):
        k = n >= 20; m = (W @ np.where(k, v, 0)) / np.maximum(W @ k, 1e-9); x = np.array([cross(q[:nb], q[nb], q[nb + 1]) for q in m]); b = x[1:]; miss = np.isnan(b).mean(); q = np.nanquantile(b, [.025, .975]) if miss < 1 else (np.nan, np.nan); ok = miss <= .05 and q[1] - q[0] <= 10 and np.isfinite(x[0]); out[sig] = (x[0], *q, miss, ok)
        print(f"{nm} {sig}: {'HALF-WAY ' + format(x[0], '.1f') + ' px inside the outline [' + format(q[0], '.1f') + ', ' + format(q[1], '.1f') + ']' if ok else chr(67) + 'AN' + chr(39) + 'T TELL (' + format(x[0], '.1f') + ' [' + format(q[0], '.1f') + ', ' + format(q[1], '.1f') + '])'}; redraws without a crossing {miss:.3f}; none {m[0][nb]:+.3f}, full {m[0][nb + 1]:+.3f}\n   profile, px inside: " + ', '.join(f'{c:+.0f}: {z:+.3f}' for c, z in zip(CB, m[0]) if c <= 20))
    return out
def main():
    for s in 'AB':
        M = dict(np.load(f'{F}/FM_clear{s}.npz')); A = np.load(f'{F}/F_clear{s}.npy', mmap_mode='r'); P = np.stack([prof(np.array(A[i, 0, 8:13]), np.array(A[i, 1, 8:13]), -M['sd'][i], ~M['bad'][i] | (M['sd'][i] <= 0)) for i in range(len(A))]); print(); solve(P, M['place'], f'side {s}')
def test():
    g = np.random.default_rng(3); y, x = np.mgrid[:128, :128]
    for true in (0, 6, 12):
        P = []
        for i in range(120):
            h = 26 + g.integers(-2, 6); d = h - abs(y - 64 - g.integers(-20, 20)).astype(float); ink = np.clip((d - true) / 4 + .5, 0, 1); w = lambda: np.stack([(lambda q: q / q.std())(G(g.standard_normal((128, 128)).astype(np.float32), 1.)) for _ in range(5)]); P.append(prof(np.clip(80 + 10 * w() * (1 + .25 * ink) + 4 * ink, 0, 255), np.clip(80 + 10 * w(), 0, 255), d, np.ones(d.shape, bool)))
        r = solve(np.stack(P), np.arange(120) // 3, f'made-up, ink ends {true} px inside'); print('PASS' if all(abs(q[0] - true) < 1.5 for q in r.values()) else 'FAIL')
(test if av and av[0] == 'test' else main)()
