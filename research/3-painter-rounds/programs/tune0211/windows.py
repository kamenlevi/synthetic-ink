"""lab tune windows, under the test rulesa9b1f46, (242a) 879c00c0, (242b) e5dd25b5. GEOMETRY ONLY: reads lab kit's geom_kit v2.4 cell maps (all_v24, as ruled, O69 kept;
the checker CHECKED code ad537a4d), READERWORK8's ALLOW.npz 984890ed, and the SPIRAL in_ef px mask and Z map. It never opens a render (CT) array, a reader map, a teacher, a label or a held-out file.
STORES (for the later reads): DISK/prizes_renders/SPIRAL/ink/in_ef/render/T*.zarr '0', level 0, 9.362 um, layers 3-19 of 23 (17 layers, surface layer 11 = stack index 8).
BLANK (protected, per px): a px is blanked if its 4 x 4 cell is refused by ANY of the cell map's flags (the 'as ruled' variant = the OR of every flag; geom_kit count()), OR its cell is not
  'valid' there, OR the px is in ALLOW's excluded set T_x (LIST_070 + LIST_74c, 2-D), OR its turn is absent from ALLOW or from all_v24 (then the whole turn is out).
WINDOW: 448 x 448 px of the turn's render grid, corners on geom_kit's own 32 px lattice (STRIDE 32, cell-aligned), wholly inside the image. A candidate if its papyrus share
  AFTER blanking (mask & ~blank, over all 448^2 px) >= .50. ROW = floor(median Z over its unblanked papyrus / 1024); ROW GROUP = ROW.
ORDER: candidates sorted (turn number, r0, c0), shuffled by random.Random(SEED); walked in that order, a candidate is kept if it overlaps no window already kept and its row group
  holds fewer than CAP kept windows (seeded greedy, so no papyrus px is in two windows).
PLACE: kept windows of one turn are one place if their edge-to-edge gap (Chebyshev, px) is < 267 (KIT_RULE's places 267 px apart), single linkage. PLACE3D (used by every bootstrap and
  pooling, the checker 14:0x): additionally fused if any unblanked papyrus px of the two (stride 8) lie < 267 vox apart in 3-D, single linkage. TAG 'released, not blind' if ANY unblanked papyrus
  px of the window lies in rows 4, 5 or 11-13.
ASSERTS: LIST_b0c (1da6cdbc) and READERWORK8's TEST-OOS list (data_oos/OOS_WINDOWS.json) name no PHerc0211 segment, so no 0211 window can touch them.
OUTPUT: OUT.json (window list, places, rows, md5s of every cell map used) and OUT_blank/<name>.npy (uint8 1 = blanked px of that window), so every later read blanks V and P identically.
"""
import os, sys, json, hashlib, random, argparse
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
import numpy as np
from scipy import ndimage as ndi
ALLOW = 'DISK/prizes_renders/READERWORK8/a1/ALLOW.npz'; ALLOW_MD5 = '984890ed098f89bf36aa107b1PLACE_A9146'; PX = 'DISK/prizes_renders/SPIRAL/ink/in_ef/px'
RENDER = 'DISK/prizes_renders/SPIRAL/ink/in_ef/render'; KIT = 'LABS/LAB_P2_0211/kit0211'; CELLS = f'{KIT}/runs/all_v24'; GEOM_MD5 = 'ad537a4d99df95330763e335f021b58a'
DFR = 'LABS/first_painters/data/d4x/kit/LIST_b0c.json'; DFR_MD5 = '1da6cdbcf57055debbbb2dcf4c488542'; OOS = 'LABS/READERWORK/data_oos/OOS_WINDOWS.json'
W, ST, K, RELEASED = 448, 32, 4, {4, 5, 11, 12, 13}
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def blank_of(n, A):
    """(H, W) bool: px blanked on turn n (refused cell, invalid cell, or ALLOW T_x), plus the px mask"""
    z = np.load(f'{CELLS}/COUNT_S_T{n}_T{n}_cells.npz'); meta = json.loads(str(z['meta'])); assert meta['o69'] == 'keep' and meta['code'] in ([GEOM_MD5], GEOM_MD5), (n, meta['o69'], meta['code'])
    fl = [k for k in z.files if k not in ('valid', 'meta')]; assert len(fl) == len(meta['flags']), n
    ref = np.logical_or.reduce([z[k].astype(bool) for k in fl]) | ~z['valid'].astype(bool)
    m = np.load(f'{PX}/T{n}_mask.npy').astype(bool); H, Wd = m.shape; assert ref.shape == (-(-H // K), -(-Wd // K)), (n, ref.shape, m.shape)
    b = np.repeat(np.repeat(ref, K, 0), K, 1)[:H, :Wd] | A[f'T{n}_x'].astype(bool); return b, m
def main():
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--cap', type=int, required=True); p.add_argument('--seed', required=True); p.add_argument('--count-only', action='store_true'); a = p.parse_args()
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('run at nice >= 15'); a.count_only or not os.path.exists(a.out) or sys.exit('REFUSED: output exists')
    md5f(ALLOW) == ALLOW_MD5 or sys.exit('REFUSED: other ALLOW'); md5f(f'{KIT}/geom_kit.py') == GEOM_MD5 or sys.exit('REFUSED: geom_kit changed'); md5f(DFR) == DFR_MD5 or sys.exit('REFUSED: LIST_b0c md5')
    assert not any('0211' in k for k in json.load(open(DFR))['reserved']), 'LIST_b0c names 0211'
    assert not any('0211' in str(r.get('sample', '')) for r in json.load(open(OOS))['rows']), 'TEST-OOS names 0211'
    A = np.load(ALLOW); allowed = {int(k[1:]) for k in A.files if not k.endswith('_x')}
    kit = {int(f.split('_')[2][1:]) for f in os.listdir(CELLS) if f.endswith('_cells.npz')}; turns = sorted(allowed & kit); C, cmd5 = [], {}
    for n in turns:
        assert os.path.isdir(f'{RENDER}/T{n}.zarr'), n
        b, m = blank_of(n, A); cmd5[f'T{n}'] = md5f(f'{CELLS}/COUNT_S_T{n}_T{n}_cells.npz'); pap = m & ~b; Z = np.load(f'{PX}/T{n}_Z.npy', mmap_mode='r'); H, Wd = m.shape
        for r0 in range(0, H - W + 1, ST):
            for c0 in range(0, Wd - W + 1, ST):
                ps = float(pap[r0:r0 + W, c0:c0 + W].mean())
                if ps < .5: continue
                z = np.asarray(Z[r0:r0 + W, c0:c0 + W]); zv = z[(z >= 0) & pap[r0:r0 + W, c0:c0 + W]]; row = int(np.median(zv) // 1024)
                C.append(dict(turn=n, r0=r0, c0=c0, row=row, papyrus_after_blank=round(ps, 4), blanked_share=round(float(b[r0:r0 + W, c0:c0 + W].mean()), 4), z=[int(zv.min()), int(zv.max())],
                              tag='released, not blind' if np.isin(zv // 1024, list(RELEASED)).any() else ''))
    C.sort(key=lambda w: (w['turn'], w['r0'], w['c0'])); order = list(range(len(C))); random.Random(a.seed).shuffle(order); keep, per = [], {}
    for i in order:
        c, g = C[i], C[i]['row']
        if per.get(g, 0) >= a.cap or any(k['turn'] == c['turn'] and abs(k['r0'] - c['r0']) < W and abs(k['c0'] - c['c0']) < W for k in keep): continue
        per[g] = per.get(g, 0) + 1; keep.append(c)
    for n in turns:                                             # places: single linkage, edge-to-edge gap < 267 px, one turn
        ix = [i for i, k in enumerate(keep) if k['turn'] == n]; par = {i: i for i in ix}
        def f(i):
            while par[i] != i: i = par[i]
            return i
        for i in ix:
            for j in ix:
                if i < j and max(abs(keep[i]['r0'] - keep[j]['r0']), abs(keep[i]['c0'] - keep[j]['c0'])) - W < 267: par[f(j)] = f(i)
        for i in ix: keep[i]['place'] = f'T{n}_p{f(i)}'
    pts = []                                                    # 3-D places (the checker 14:0x): windows whose unblanked papyrus lies within 267 vox in 3-D are one place
    for w in keep:
        b, m = blank_of(w['turn'], A) if not pts or pts[-1][0] != w['turn'] else (pts[-1][2], pts[-1][3]); sl = (slice(w['r0'], w['r0'] + W, 8), slice(w['c0'], w['c0'] + W, 8))
        q = np.stack([np.asarray(np.load(f'{PX}/T{w["turn"]}_{c}.npy', mmap_mode='r')[sl]) for c in 'XYZ'], -1)[(m & ~b)[sl]].reshape(-1, 3).astype(np.float32); pts.append((w['turn'], q, b, m))
    from scipy.spatial import cKDTree
    par = list(range(len(keep)))
    def f3(i):
        while par[i] != i: i = par[i]
        return i
    for i in range(len(keep)):
        for j in range(i + 1, len(keep)):
            if keep[i]['place'] == keep[j]['place'] or float(cKDTree(pts[i][1]).query(pts[j][1], k=1, distance_upper_bound=268)[0].min()) < 267: par[f3(j)] = f3(i)
    for i, w in enumerate(keep): w['place3d'] = f'P3_{f3(i)}'
    del pts
    for k, w in enumerate(keep): w['name'] = f'W{k:04d}_T{w["turn"]}_{w["r0"]}_{w["c0"]}'
    R = dict(code=md5f(os.path.abspath(__file__)), fileds={'242': '7a9b1f46', '242a': '879c00c0', '242b': 'e5dd25b5'}, geom_kit=GEOM_MD5, cell_maps=cmd5, allow=ALLOW_MD5, d_final_reserve=DFR_MD5,
             oos=md5f(OOS), render=RENDER, layers=[3, 19], spacing_um=9.362, window=W, stride=ST, turns=turns, cap_per_row=a.cap, seed=a.seed, candidates=len(C),
             candidates_per_row={str(r): sum(c['row'] == r for c in C) for r in sorted({c['row'] for c in C})}, 
             kept=len(keep), kept_per_row={str(k): v for k, v in sorted(per.items())}, places_kept=len({w['place'] for w in keep}), places3d_kept=len({w['place3d'] for w in keep}), windows=keep)
    print({k: v for k, v in R.items() if k not in ('windows', 'cell_maps')})
    if a.count_only: return
    bd = os.path.splitext(a.out)[0] + '_blank'; os.makedirs(bd)
    for n in sorted({w['turn'] for w in keep}):
        b, _ = blank_of(n, A)
        for w in keep:
            if w['turn'] == n: np.save(f'{bd}/{w["name"]}.npy', b[w['r0']:w['r0'] + W, w['c0']:w['c0'] + W].astype(np.uint8))
    R['blank_md5'] = {w['name']: md5f(f'{bd}/{w["name"]}.npy') for w in keep}; json.dump(R, open(a.out, 'w'), indent=1); print(a.out, md5f(a.out))
if __name__ == '__main__': main()
