"""labels only: how much papyrus is LINE / GAP by linegap.side's rule (random points, same windows), and faint scored letters per area"""
import sys; sys.path.insert(0, 'LABS/synth/linegap'); from linegap import *
E = json.loads(str(np.load(LT, allow_pickle=False)['letters']))['P4A']; st = json.load(open(f'{KIT}/STORES.json'))['stores']; TT = np.load(f'{KIT}/t_0.npy', mmap_mode='r'); PB = np.load(f'{KIT}/pap_0.npy', mmap_mode='r')
Z = json.load(open(f'{HERE}/LETTERS_LG.json')); wins = {}
for e, z in zip(E, Z):
    if z[2] >= 0: wins.setdefault(e['n'], [e['place'], np.zeros(3), np.zeros(3)])[1][z[2]] += 1
rng = np.random.default_rng(887000); n = 300
for w, r in wins.items():
    t = np.array(TT[st[w][1]]); lab, m = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=m + 1); ids = np.flatnonzero(ar >= 120); ids = ids[ids > 0]; med = ndi.median(t, lab, ids) if len(ids) else np.zeros(0); cl = np.isin(lab, ids[med >= 208]); H, W = t.shape; pap = np.unpackbits(np.array(PB[st[w][1]]), axis=-1).astype(bool)[:, :W]
    for _ in range(n):
        y, x = int(rng.integers(16, H - 16)), int(rng.integers(16, W - 16))
        if pap[y, x] and not cl[y, x]: r[2][side(cl, y, x - 16, x + 16)] += H * W / n / 1e6
pl = np.array([r[0] for r in wins.values()]); C = np.array([r[1] for r in wins.values()]); A = np.array([r[2] for r in wins.values()]); u, ix = np.unique(pl, return_inverse=True); c = np.stack([np.bincount(ix, C[:, k], len(u)) for k in range(3)], 1); a = np.stack([np.bincount(ix, A[:, k], len(u)) for k in range(3)], 1)
f = lambda i: (c[i, 1].sum() / a[i, 1].sum()) / (c[i, 0].sum() / a[i, 0].sum()); b = [f(rng.integers(0, len(u), len(u))) for _ in range(4000)]
print('windows', len(wins), 'open Mpx line / gap / neither', a.sum(0).round(2), 'scored faint letters', c.sum(0), 'per Mpx', (c.sum(0) / a.sum(0)).round(1)); print('gap / line density of scored faint letters', np.round([f(np.arange(len(u))), *np.quantile(b, [.025, .975])], 3))
