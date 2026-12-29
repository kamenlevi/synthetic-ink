"""A3 painted items by V2's OWN construction (correction of 16 Dec, A3_STEP1_OFFER.md option 1). Positions only, no voxel value.
Same as items3.py: one list of 5,120 per cell, bins .45 / .35 / .20, seeded rounds (no letter is used k + 1 times before all others were used k times), new crop, spot and noise seed at each use, columns, file name.
Changed: (1) letters of PHerc0139 and PHerc0814 only; (2) base spot by v2items.py's rule: the letter's own window if it has room, else another window of the SAME SEGMENT, 1,500 tries each, and always inside the cell's training half. Same segment = same scroll. A letter that finds no place in 3 draws is skipped in that round; after 3 such rounds without any success it is left out.
"""
import os, sys, json, time, collections; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, a3data as A, items3; cg5 = items3.cg5
SEED, SEED0, SC = 20261219, 130_000_000, ('PHerc0139', 'PHerc0814'); QUOTA = [9216, 7168, 4096]; COLS = ['bin', 'rank', 'comp', 'win', 'y0', 'x0', 'host', 'hy0', 'hx0', 'npx_ink', 'npx_halo']
def place(P, j, ok, r):
    """one draw as in v2items.py -> item fields or None"""
    w = int(P.comps[j, 0]); d = P.pos(r, comp=j, r=cg5.R_APPLY, mode='own')
    if d is None: return None
    for i in [w, *r.permutation([i for i in range(P.N) if P.segs[i] == d['seg'] and i != w and P.pw[i] > 0 and ok[i]]).tolist()]:
        h = P.blank_for(d['M'], r, 1500, win=int(i))
        if h: return (j, w, d['y0'], d['x0'], *h, int(d['K'].sum()), int(d['M'].sum()))
    return None
def check(P, I, ok, seeds):
    """everything the filing promises, on the finished list"""
    sc = np.array([w['sample'] for w in P.w]); sg = np.array(P.segs); assert (np.bincount(I[:, 0], minlength=3) == QUOTA).all() and len(set(seeds.tolist())) == len(I) and ok[I[:, 3]].all() and ok[I[:, 6]].all() and set(sc[I[:, 3]]) <= set(SC) and (sg[I[:, 3]] == sg[I[:, 6]]).all() and (sc[I[:, 3]] == sc[I[:, 6]]).all()
    for r in I:
        K, M, T = items3.outline(P, r); b = (slice(r[7], r[7] + 160), slice(r[8], r[8] + 160)); assert K.sum() == r[9] and M.sum() == r[10] and cg5.BINS[r[0]] == str(P.st[r[2]]) and not P.bad[r[6]][b][cg5.dil(M, 8)].any(), 'letter, class or base spot differs from the rule'
if __name__ == '__main__':
    GD, c = sys.argv[1:3]; t0 = time.time(); SP = json.load(open(f'{GD}/SPLIT3.json')); q = SP['cells'][c]; P = cg5.Pack(f'{GD}/pack', int(c[0]), 'train'); ok = np.isin(P.names, q['train']); assert ok.sum() == len(q['train']) and not set(q['train']) & set(q['test']); ci = A.CELLS.index(c); OUT = f'{GD}/v2rule_20480'; os.makedirs(OUT, exist_ok=True); fp = f'{OUT}/ITEMS3_{c}.npz'; assert not os.path.exists(fp); R = []; ST = {}
    for b, bn in enumerate(cg5.BINS):
        L = [int(j) for j in P.by[bn] if ok[int(P.comps[j, 0])] and P.w[int(P.comps[j, 0])]['sample'] in SC]; use = collections.Counter(); bad = collections.Counter(); n = rnd = 0
        while n < QUOTA[b]:
            n_ = n
            for k in np.random.default_rng([SEED, ci, b, rnd]).permutation(len(L)):
                if n == QUOTA[b]: break
                j = L[k]
                if bad[j] >= 3 and not use[j]: continue
                r = np.random.default_rng([SEED, ci, b, rnd, j]); x = next((x for x in (place(P, j, ok, r) for _ in range(3)) if x), None)
                if x is None: bad[j] += 1; continue
                R.append((b, n, *x)); use[j] += 1; n += 1
            rnd += 1; assert n > n_, f'{c} {bn}: a whole round without a place'
        v = np.array(list(use.values())); sc = collections.Counter(P.w[int(P.comps[j, 0])]['sample'] for j in use); ST[bn] = dict(letters=len(L), used=len(use), by_scroll=dict(sc), reuse_mean=round(float(v.mean()), 1), reuse_max=int(v.max()), rounds=rnd)
    I = np.array(R, np.int32); I = I[np.lexsort((I[:, 0], I[:, 1]))]; seeds = (SEED0 + 1_000_000 * ci + np.arange(len(I))).astype(np.int64); check(P, I, ok, seeds); sc = np.array([w['sample'] for w in P.w])[I[:, 3]]; ST['crops'] = {s: np.bincount(I[sc == s, 0], minlength=3).tolist() for s in SC}; ST['own_window'] = float((I[:, 3] == I[:, 6]).mean()); ST['places'] = {s: len({P.unit[i] for i in I[sc == s, 3]}) for s in SC}; ST['distinct_spots'] = len({tuple(r) for r in I[:, 6:9].tolist()})
    np.savez_compressed(fp, items=I, seeds=seeds, family='v5-plain', rule='v2 spot rule', cols=np.array(COLS)); json.dump(dict(cell=c, code=A.md5f(os.path.abspath(__file__)), split=A.md5f(f'{GD}/SPLIT3.json'), items_md5=A.md5f(fp), stats=ST), open(f'{OUT}/STAT_{c}.json', 'w'), indent=1); print(c, f'{time.time() - t0:.0f} s, checks passed |', json.dumps(ST), '|', A.md5f(fp), flush=True)
