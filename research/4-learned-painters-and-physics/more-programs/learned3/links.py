""""""
import sys, glob, numpy as np
def load(px, s): p = [np.load(f) for f in sorted(glob.glob(f'{px}_{s}_*.npz'))]; return {k: np.concatenate([q[k] for q in p]) for k in ('cov', 'covm', 'place', 'acf', 'fine')}
for s in (av[1] if len(av) > 1 else 'AB'):
    Z = load(sys.argv[1], s); u, ix = np.unique(Z['place'], return_inverse=True); g = np.random.default_rng([910400, ord(s)]); W = np.stack([np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))[ix] for _ in range(1000)]).astype(float); W /= W.sum(1, keepdims=True)
    for nm, k in (('FINE', 'cov'), ('MID', 'covm')):
        v = Z[k]; d = np.sqrt(np.einsum('nakk->nak', v)); r = v / (d[..., None] * d[..., None, :]); print(f'side {s} {nm}, x 100: bare link | real - bare | paint - bare | gap (* = its 95 % interval leaves out 0)'); tot = 0
        for L in (1, 2, 3, 4, 5):
            o = []
            for l in range(7, 15):
                q = r[:, :, l, l - L]; e = q[:, 0] - q[:, 4]; b = np.quantile(W @ e, [.025, .975]); st = '*' if b[0] > 0 or b[1] < 0 else ' '; tot += st == '*'; o.append(f'{100 * q[:, 1].mean():+4.0f}|{100 * (q[:, 0] - q[:, 1]).mean():+3.0f}|{100 * (q[:, 4] - q[:, 1]).mean():+3.0f}|{100 * e.mean():+3.0f}{st}')
            print(f'  {L} apart, layers 7..14:', '  '.join(o))
        print('  starred', tot, 'of 40')
    a = Z['acf'] / Z['fine'][:, :, 0][:, :, None, None]; print(f'side {s} FINE correlation inside one layer, layers 8-12, x 100, by px 1 2 3 4 6 8 (rows then columns): real - bare', np.round(100 * (a[:, 0] - a[:, 1])[..., 8:13].mean((0, 3)).T, 1).tolist(), '| paint - bare', np.round(100 * (a[:, 4] - a[:, 1])[..., 8:13].mean((0, 3)).T, 1).tolist())
