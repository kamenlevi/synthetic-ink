"""How many public chunks (109 x 128 x 128 uint8, no compression, level 2 = 9.596 um) the clear letters and their bare spots need. Metadata only."""
import json, numpy as np, urllib.request
F = 'LABS/fine/big'; M = np.load(f'{F}/FM_clearS.npz'); W = {w['win']: w for w in json.load(open('LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'))['windows']}; R = 9.362 / 9.596; pad = 90; tot = {}
for sc in ('PHerc0139', 'PHerc0814'):
    for w in sorted(set(M['win'][M['scroll'] == sc].tolist())):
        m = W[w]; C = set()
        for i in np.flatnonzero(M['win'] == w):
            for a in range(4):
                y, x = M['yx'][i, a]; c = lambda v: range(int((v - pad) * R) // 128, int((v + pad) * R) // 128 + 1); C |= {(p, q) for p in c(m['y0'] + y) for q in c(m['x0'] + x)}
        tot[w] = (sc, m['seg'], int((M['win'] == w).sum()), len(C)); print(w, m['seg'], 'patches', tot[w][2], 'chunks', len(C), 'MB', round(len(C) * 109 * 128 * 128 / 1e6))
for sc in ('PHerc0139', 'PHerc0814'): n = sum(v[3] for v in tot.values() if v[0] == sc); print(sc, n, 'chunks', round(n * 109 * 128 * 128 / 1e9, 2), 'GB')
