""""""
import sys, os, json, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch, gen_cgen4 as g1, gen_cgen4_v2 as g2; from scipy import ndimage as ndi
torch.set_num_threads(6); torch.use_deterministic_algorithms(True); S = g1._S; R = g1.registry(); W = sorted(R['by_sv_md5'].values(), key=lambda r: r['win']); dep = 0; reads = 0; lazy_paint = 0; eager_paint = 0
for k, i in (('strict_ink', 3), ('strict_blank', 110), ('any_ink', 215)):
    C = dict(json.load(open(f'{S}/data/cgen4/adapter_dry/DRY_{k}.json')), cache_dir=None); assert g1.cfg_md5(C) == g2.cfg_md5(C) == g2.cfg_md5(dict(C, lazy=True)); sig = json.load(open(C['sig'])); d = f"{S}/data/d1merged2/{W[i]['win']}"; sv, t, pap = (np.load(f'{d}/{q}.npy') for q in ('sv', 'truth', 'pap'))
    allow = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap.astype(bool); c = g1.public_variant(dict(C, gap_px=1, layout='scatter') if 'layout' in C else C); out = []
    ys, xs = np.nonzero(ndi.uniform_filter(allow.astype(np.float32), 161) > .97); assert len(ys), 'no free area'; q = len(ys) // 2; cy, cx = int(ys[q]), int(xs[q])
    def pos(H_, W_, h, w, cfg, rng, st):
        for _ in range(60): yield cy + int(rng.integers(-90, 90)) - h // 2, cx + int(rng.integers(-90, 90)) - w // 2
    for g, lz in ((g1, None), (g2, False), (g2, True)):
        g.positions = pos; b = g.Bank(C['bank']); p0 = g.STATS['painted']; out.append(g.plant(sv, allow, b, c if lz is None else dict(c, lazy=lz), np.random.default_rng(5), sig, n=7)); print(k, 'lazy' if lz else 'eager', 'painted in plant', g.STATS['painted'] - p0, 'units', len(out[-1][2]), flush=True)
    a, e, z = out; L = z[0]; assert type(L).__name__ == 'Lazy' and isinstance(e[0], np.ndarray) and np.array_equal(a[0], e[0]) and np.array_equal(a[1], z[1]) and all(np.array_equal(p, q) for p, q in zip(a[3], z[3]))
    eager_paint += len(a[2]); p0 = g2.STATS['painted']; r = np.random.default_rng(0); n = len(L.jobs); dep += sum(len(L._hit((g2._span(*L.box[j][:2], 1024), g2._span(*L.box[j][2:], 1024)), j)) for j in range(n))
    for j in r.permutation(n)[:max(1, n // 2)]:                      # scrambled order: later units first
        y, x = np.argwhere(L.jobs[j][0])[0]; s = (slice(6, 22), slice(max(0, y - 20), y + 44), slice(max(0, x - 20), x + 44)); assert np.array_equal(L[s], a[0][s]); reads += 1
    part = g2.STATS['painted'] - p0; lazy_paint += part; assert L._full is None
    assert np.array_equal(np.asarray(L), a[0]) and np.array_equal(L != sv, a[0] != sv) and np.array_equal(L.max(0), a[0].max(0)); un = lambda U: [json.loads(json.dumps(dict(u), default=lambda o: o.item())) for u in U]; assert un(a[2]) == un(e[2]) == un(z[2]), 'unit records'
print('GEN_V2_OK: eager and lazy == parent (volume, truth, masks, unit records);', reads, 'partial reads identical;', dep, 'blocks that see an earlier unit; partial reads painted', lazy_paint, 'of', eager_paint)
