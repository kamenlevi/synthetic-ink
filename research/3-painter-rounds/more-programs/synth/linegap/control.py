""""""
import sys; sys.path.insert(0, 'LABS/synth/linegap'); from linegap import *
if sys.argv[1] != 'sum':
    q = int(sys.argv[1]); E = json.loads(str(np.load(LT, allow_pickle=False)['letters']))['P4A']; st = json.load(open(f'{KIT}/STORES.json'))['stores']; TT = np.load(f'{KIT}/t_0.npy', mmap_mode='r'); PB = np.load(f'{KIT}/pap_0.npy', mmap_mode='r'); wins = {e['n']: e['place'] for e in E if even(e['place'])}; O = []; rng = np.random.default_rng(888000 + q); n = 300
    for w in sorted(wins)[q::3]:
        t = np.array(TT[st[w][1]]); lab, m = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=m + 1); ids = np.flatnonzero(ar >= 120); ids = ids[ids > 0]; med = ndi.median(t, lab, ids) if len(ids) else np.zeros(0); ci = ids[med >= 208]; cl = np.isin(lab, ci); H, W = t.shape; pap = np.unpackbits(np.array(PB[st[w][1]]), axis=-1).astype(bool)[:, :W]; c, a = np.zeros(3), np.zeros(3); bx = ndi.find_objects(lab)
        for i in ci: y, x = bx[i - 1]; yy = np.nonzero(lab[y, x] == i)[0]; c[side(cl, y.start + yy.mean(), x.start, x.stop)] += 1
        for _ in range(n):
            y, x = int(rng.integers(16, H - 16)), int(rng.integers(16, W - 16))
            if pap[y, x]: a[side(cl, y, x - 16, x + 16)] += H * W / n / 1e6          # all papyrus: clear marks may lie anywhere
        O.append([wins[w], c.tolist(), a.tolist()])
    json.dump(O, open(f'{HERE}/CTRL_{q}.json', 'w'))
else:
    O = sum([json.load(open(f'{HERE}/CTRL_{q}.json')) for q in range(3)], []); u, ix = np.unique([o[0] for o in O], return_inverse=True); C, A = np.array([o[1] for o in O]), np.array([o[2] for o in O]); c, a = (np.stack([np.bincount(ix, Z[:, k], len(u)) for k in range(3)], 1) for Z in (C, A)); rng = np.random.default_rng(888100)
    f = lambda i: (c[i, 1].sum() / a[i, 1].sum()) / (c[i, 0].sum() / a[i, 0].sum()); b = [f(rng.integers(0, len(u), len(u))) for _ in range(4000)]
    print('CONTROL clear marks line / gap / neither', c.sum(0), 'Mpx', a.sum(0).round(2), 'gap / line density', np.round([f(np.arange(len(u))), *np.quantile(b, [.025, .975])], 3))
