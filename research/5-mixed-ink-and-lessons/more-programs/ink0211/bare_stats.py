"""Bare papyrus of 0139 against Paris 4 from lab fine's saved statistics: links between layers of the fine and middle bands, and px-to-px correlation. No px opened."""
import numpy as np, glob
O = 'LABS/fine/out'; S = np.load('LABS/ink0211/out/L1_S.npz')['scroll']
def load(s): p = [np.load(f) for f in sorted(glob.glob(f'{O}/C_{s}_[0-9]*.npz'))]; return {k: np.concatenate([q[k] for q in p]) for k in ('cov', 'covm', 'acf', 'fine', 'mid', 'band', 'place', 'var')}
def link(c, k):  # c (n, 17, 17)
    d = np.sqrt(np.einsum('nii->ni', c)); r = c / (d[:, :, None] * d[:, None]); return np.array([np.nanmean(r[:, l, l + k]) for l in range(17 - k)])
Z = {'S': load('S'), 'A': load('A'), 'B': load('B')}; G = {'0139': (Z['S'], S == 'PHerc0139'), 'P4 A': (Z['A'], slice(None)), 'P4 B': (Z['B'], slice(None))}
for nm, (z, m) in G.items():
    for arm, a in (('bare', slice(1, 4)), ('letter', slice(0, 1))):
        c = z['cov'][m][:, a].reshape(-1, 17, 17); cm = z['covm'][m][:, a].reshape(-1, 17, 17); ac = z['acf'][m][:, a].reshape(-1, 6, 2, 17).mean(2); v = z['fine'][m][:, a, 0].reshape(-1, 17); r = np.nanmean(ac / v[:, None], 0)
        print(nm, arm, 'FINE link k=1,2,3 mean layers', [round(float(link(c, k).mean()), 3) for k in (1, 2, 3)], '| MID', [round(float(link(cm, k).mean()), 3) for k in (1, 2, 3)], '| px corr of FINE at 1,2,3,4 px', [round(float(r[i].mean()), 3) for i in range(4)])
        if arm == 'bare': b = z['band'][m][:, a]; print('   rms per band, layers 4-7', np.sqrt(np.nanmean(b[..., 4:8], (0, 1, 3))).round(2).tolist(), '8-12', np.sqrt(np.nanmean(b[..., 8:13], (0, 1, 3))).round(2).tolist(), '| FINE link k=1 by layer', link(c, 1).round(2).tolist())
