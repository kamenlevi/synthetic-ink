"""stroke2.py: masks only. Two ways to give the painter the public stock's stroke width, on outlines that fit whole on 0211's bare px: (1) SP = the stock's own size classes; (2) version 2's size classes with the stroke step d ~ U[-3, 3] moved by m px a side. lab scale's width (2 x area / outline length)."""
import json
exec(open('LABS/loop_r3/tests/stroke.py').read().split("rep('public stock")[0])
q = lambda G: (len(G), round(float(np.median([th2(k) for k in G])), 1), np.percentile([th2(k) for k in G], [25, 75]).round(1).tolist(), int(np.median([k.sum() for k in G])))
print('stock, each letter once (n, width, quartiles, area)', q(S)); bins = dv.area_bins([dv.own_comp(k).sum() for k in S]); json.dump(bins, open('LABS/loop_r3/out_STOCK_BINS.json', 'w'), indent=1)
def run(n, sp, m):
    global BI, BS
    dd['SP'] = sp; BI, BS = dv.bin_items(L, ok_, sp, ids); t0 = dv.transform
    dv.transform = lambda K, M, s, th, d, *a, **k: t0(K, M, s, th, d + m, *a, **k); D = [shape(c) for c in np.random.default_rng(7).choice(len(BS), 500, p=BS)]; dv.transform = t0; D = [k for k in D if k is not None]; F_ = [k for k in D if fits(k)]; print(n, '| all', q(D), '| fits on 0211', q(F_), 'share', round(len(F_) / len(D), 2), flush=True)
A0 = json.load(open(f'{H}/loop_r2/dials/DIALS_A_r2parent.json'))['dials']['SP']
run('version 2', A0, 0); run('stock size classes', bins, 0)
for m in (1, 1.5, 2, 2.5): run(f'version 2, stroke moved by +{m} px a side', A0, m)
