"""lab why T1 (candidate a): what each D2 cell trained on, from item METADATA only (no voxel, no papyrus mask).
D2 = dose4.py: cell 0B keeps the items whose source window is PHerc0139, cell 1B those of PHerc0814 (ink.sc == scroll), hosts asserted to be windows of that scroll's training half.
Per cell: training windows / places of the scroll (SPLIT3 train list), painted items per bin, distinct source letters (pack component) per bin, source / host windows, places,
items per host window and per place, and a re-use proxy: for each item, how many OTHER items' 160-px host tiles cover its tile's pixels on average.
"""
import json, sys
import numpy as np
import os as _os; sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from why_common import md5f, SCROLL
PACK = 'LABS/first_painters/data/cgen5/pack/MANIFEST_V5.json'; SPLIT = 'LABS/first_painters/data/a3speed/kit_real_v3/SPLIT3.json'
ITEMS = {c: f'DISK/prizes_renders/PAINTERS/a3main/ink_{c}/ITEMS3_{c}.npz' for c in SCROLL}
PIN = {PACK: 'd5f670278f7ac87e060b37027d1c19a0', SPLIT: '9a50c243ad3e181ed336c78768dbcb63', ITEMS['0B']: '20ef670e92f6610e1d28415e17d125c2', ITEMS['1B']: '1b04424d6b9ffa253406ce24f7fb8584'}
BINS = ('faint', 'mid', 'strong')


def main(out):
    for p, m in PIN.items(): assert md5f(p) == m, f'{p}: md5 differs'
    W = json.load(open(PACK))['windows']; sp = json.load(open(SPLIT)); O = dict(inputs={p: m for p, m in PIN.items()}, code=md5f(__file__), cells={})
    for c, sc in SCROLL.items():
        f = int(c[0]); names = [q['win'] for q in W if q['fold'] == f and q['part'] == 'train']; Q = {q['win']: q for q in W if q['fold'] == f and q['part'] == 'train'}
        train = [n for n in sp['cells'][c]['train'] if Q[n]['sample'] == sc]; places = sorted({Q[n]['comp'] for n in train})
        z = np.load(ITEMS[c]); I = z['items']; cols = [str(x) for x in z['cols']]; col = {k: i for i, k in enumerate(cols)}
        src = np.array([names[i] for i in I[:, col['win']]]); hst = np.array([names[i] for i in I[:, col['host']]]); keep = np.array([Q[n]['sample'] == sc for n in src])
        assert set(hst[keep]) <= set(train), 'a host outside the scroll training half'; J = I[keep]; s, h = src[keep], hst[keep]
        cov = {}
        for r, hn in zip(J, h):
            m = cov.setdefault(hn, np.zeros((1024, 1024), np.uint16)); m[r[col['hy0']]:r[col['hy0']] + 160, r[col['hx0']]:r[col['hx0']] + 160] += 1
        over = np.array([cov[hn][r[col['hy0']]:r[col['hy0']] + 160, r[col['hx0']]:r[col['hx0']] + 160].mean() - 1 for r, hn in zip(J, h)])
        tiles_px = sum(int((m > 0).sum()) for m in cov.values())
        d = dict(scroll=sc, train_windows=len(train), train_places=len(places), items=int(len(J)), items_of_cell=int(len(I)), source_windows=len(set(s)), host_windows=len(set(h)),
                 source_places=len({Q[n]['comp'] for n in s}), host_places=len({Q[n]['comp'] for n in h}),
                 items_per_host_window=float(len(J) / len(set(h))), items_per_host_place=float(len(J) / len({Q[n]['comp'] for n in h})),
                 tile_overlap_mean=float(over.mean()), tile_overlap_p95=float(np.percentile(over, 95)), host_tile_area_mpx=round(tiles_px / 1e6, 2),
                 npx_ink_median=float(np.median(J[:, col['npx_ink']])), npx_halo_median=float(np.median(J[:, col['npx_halo']])), bins={})
        for b, bn in enumerate(BINS):
            k = J[:, col['bin']] == b; d['bins'][bn] = dict(items=int(k.sum()), letters=int(len(set(map(tuple, J[k][:, [col['win'], col['comp']]].tolist())))), uses_per_letter=float(k.sum() / max(len(set(map(tuple, J[k][:, [col['win'], col['comp']]].tolist()))), 1)),
                                                     npx_ink_median=float(np.median(J[k, col['npx_ink']])) if k.any() else None, tile_overlap_mean=float(over[k].mean()) if k.any() else None)
        O['cells'][c] = d
        print(f"{c} {sc}: training half {d['train_windows']} windows / {d['train_places']} places | painted items {d['items']} of the cell's {d['items_of_cell']} | source windows {d['source_windows']} ({d['source_places']} places), "
              f"host windows {d['host_windows']} ({d['host_places']} places) | items per host window {d['items_per_host_window']:.1f}, per host place {d['items_per_host_place']:.1f} | host tiles cover {d['host_tile_area_mpx']} Mpx, "
              f"other tiles over a tile px: mean {d['tile_overlap_mean']:.2f} (p95 {d['tile_overlap_p95']:.1f}) | ink px median {d['npx_ink_median']:.0f}, halo {d['npx_halo_median']:.0f}")
        for bn, q in d['bins'].items(): print(f"    {bn:6s}: items {q['items']:5d}, distinct letters {q['letters']:4d}, uses a letter {q['uses_per_letter']:5.1f}, ink px median {q['npx_ink_median']}, tile overlap {q['tile_overlap_mean']:.2f}")
    a, b = O['cells']['1B'], O['cells']['0B']; O['ratio_1B_0B'] = dict(places=a['train_places'] / b['train_places'], letters_mid_strong=(a['bins']['mid']['letters'] + a['bins']['strong']['letters']) / (b['bins']['mid']['letters'] + b['bins']['strong']['letters']), tile_overlap=a['tile_overlap_mean'] / b['tile_overlap_mean'])
    print('ratios 1B / 0B:', {k: round(v, 3) for k, v in O['ratio_1B_0B'].items()}, '| T1 rule: spots re-used more on 0814 if tile-overlap ratio >= 1.5 ->', 'YES' if O['ratio_1B_0B']['tile_overlap'] >= 1.5 else 'NO')
    json.dump(O, open(out, 'w'), indent=1)


if __name__ == '__main__': main(sys.argv[1])
