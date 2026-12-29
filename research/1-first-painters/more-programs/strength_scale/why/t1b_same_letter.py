"""lab why T1b (DESCRIPTIVE, added after T1's result, not pre-registered, no rule): same-letter re-use of host spots per D2 cell.
For each painted item: how many OTHER items of the SAME letter (source window + comp) cover its 160-px host tile (mean over the tile's px), and the number of distinct
host tile positions (32-px grid) per letter. Item metadata only (ITEMS3, same filter as t1_counts.py); no voxels.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t1_counts import PIN, PACK, SPLIT, ITEMS, SCROLL
from why_common import md5f


def main(out):
    for p, m in PIN.items(): assert md5f(p) == m, f'{p}: md5 differs'
    W = json.load(open(PACK))['windows']; sp = json.load(open(SPLIT)); O = dict(code=md5f(__file__), note='descriptive, added after T1, not pre-registered', cells={})
    for c, sc in SCROLL.items():
        f = int(c[0]); names = [q['win'] for q in W if q['fold'] == f and q['part'] == 'train']; Q = {q['win']: q for q in W if q['fold'] == f and q['part'] == 'train'}
        z = np.load(ITEMS[c]); I = z['items']; col = {str(k): i for i, k in enumerate(z['cols'])}
        src = np.array([names[i] for i in I[:, col['win']]]); keep = np.array([Q[n]['sample'] == sc for n in src]); J = I[keep]
        let = [(int(r[col['win']]), int(r[col['comp']])) for r in J]; host_is_own = float(np.mean(J[:, col['host']] == J[:, col['win']]))
        same = np.zeros(len(J)); groups = {}
        for i, k in enumerate(let): groups.setdefault(k, []).append(i)
        npos = []
        for k, ix in groups.items():
            npos.append(len({(int(J[i, col['host']]), int(J[i, col['hy0']]) // 32, int(J[i, col['hx0']]) // 32) for i in ix}))
            if len(ix) == 1: continue
            m = {}
            for i in ix: h = int(J[i, col['host']]); a = m.setdefault(h, np.zeros((1024, 1024), np.uint16)); a[J[i, col['hy0']]:J[i, col['hy0']] + 160, J[i, col['hx0']]:J[i, col['hx0']] + 160] += 1
            for i in ix: h = int(J[i, col['host']]); same[i] = m[h][J[i, col['hy0']]:J[i, col['hy0']] + 160, J[i, col['hx0']]:J[i, col['hx0']] + 160].mean() - 1
        uses = np.array([len(ix) for ix in groups.values()]); npos = np.array(npos)
        d = dict(items=int(len(J)), letters=len(groups), host_is_own_window=host_is_own, same_letter_tile_overlap_mean=float(same.mean()), same_letter_tile_overlap_p95=float(np.percentile(same, 95)),
                 share_items_over_own_letter=float((same > 0.5).mean()), positions_per_letter_mean=float(npos.mean()), uses_per_letter_mean=float(uses.mean()), positions_per_use=float(npos.sum() / uses.sum()))
        O['cells'][c] = d
        print(f"{c} {sc}: {d['items']} items, {d['letters']} letters; host = own window for {100 * host_is_own:.0f} % | same-letter tiles over an item's tile: mean {d['same_letter_tile_overlap_mean']:.2f} (p95 {d['same_letter_tile_overlap_p95']:.1f}); "
              f"items lying > half over the same letter's other tiles {100 * d['share_items_over_own_letter']:.0f} % | distinct host positions (32 px) per letter {d['positions_per_letter_mean']:.1f} for {d['uses_per_letter_mean']:.1f} uses")
    json.dump(O, open(out, 'w'), indent=1)


if __name__ == '__main__': main(sys.argv[1])
