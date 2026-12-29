"""lab purity fake.py: a made-up pack (same layout as cgen5/pack) for testing feat.py / est.py end to end. No real data is read.

Truth: letters on horizontal text lines carry a CT bump at layers 6-12 (amplitude by strength); a share PI of the FAINT letters is placed at random
spots instead, with no CT bump (non-ink). Written truth: OUTDIR/TRUTH.json (per window: uid -> ink 0/1)."""
import os, sys, json, pickle
import numpy as np, scipy.ndimage as ndi
HW, GRID = 1024, 192
def units(t, M):
    """unitscore.Win.units + px.truth_units (same statements, re-typed)"""
    ink = (t >= 128) & M; lab, n = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
    edt = ndi.distance_transform_edt(ink); ridge = ink & (edt >= ndi.maximum_filter(edt, 3)) & (edt >= 1)
    cell = (np.arange(HW)[:, None] // GRID) * 1000 + (np.arange(HW)[None, :] // GRID); unit = np.where(lab > 0, lab.astype(np.int64) * 1000000 + cell, 0)
    ids, inv = np.unique(unit[ink], return_inverse=True); nink = np.bincount(inv)
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; blank = (t <= 64) & ~near & M
    pos = np.searchsorted(ids, unit[ridge]); nr = np.bincount(pos, minlength=len(ids)); keep = (ids > 0) & (nink >= 150) & (nr >= 20); new = np.full(len(ids), -1); new[keep] = np.arange(keep.sum()); nk = int(keep.sum())
    ri = np.flatnonzero(ridge); ru = new[pos]; ii = np.flatnonzero(ink); iu = new[np.searchsorted(ids, unit[ink])]; ri, ru, ii, iu = ri[ru >= 0], ru[ru >= 0], ii[iu >= 0], iu[iu >= 0]; tv = t.ravel()[ii]
    return dict(n=nk, ri=ri.astype(np.int32), ru=ru.astype(np.int32), ii=ii.astype(np.int32), iu=iu.astype(np.int32), blank=np.packbits(blank), tmed=np.array([np.median(tv[iu == u]) for u in range(nk)]), uid=ids[keep])
def main():
    out = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 3; PI = float(sys.argv[3]) if len(sys.argv) > 3 else .5; os.makedirs(f'{out}/pack', exist_ok=True); rng = np.random.default_rng(5)
    sv = np.lib.format.open_memmap(f'{out}/pack/sv_0.npy', 'w+', np.uint8, (nw, 17, HW, HW)); T = np.zeros((nw, HW, HW), np.uint8); P = np.zeros((nw, HW, HW // 8), np.uint8); W, U, TR = [], {}, {}
    yy, xx = np.mgrid[:HW, :HW]
    for k in range(nw):
        w = f'a8_FAKE_2025000000000{k}_W00'; t = np.zeros((HW, HW), np.float32); bump = np.zeros((HW, HW), np.float32); truth_ink = np.zeros((HW, HW), np.int32) - 1
        lines = np.arange(200, HW - 150, 260) + rng.integers(-20, 20); lid = 0
        for y0 in lines:
            for x0 in np.arange(120, HW - 120, 70):
                lid += 1; st = rng.choice([175., 215., 240.], p=[.5, .3, .2]); h, wd = rng.integers(14, 22), rng.integers(10, 16)
                ang = rng.uniform(0, np.pi); cap = lambda yc, xc: np.hypot(np.clip((yy - yc) * np.cos(ang) + (xx - xc) * np.sin(ang), -h, h) * np.cos(ang) - (yy - yc), np.clip((yy - yc) * np.cos(ang) + (xx - xc) * np.sin(ang), -h, h) * np.sin(ang) - (xx - xc)) <= wd / 2
                m = cap(y0, x0)
                fp = st < 208 and rng.random() < PI
                if fp:   # non-ink: the same blob at a random spot, no CT bump
                    y1, x1 = rng.integers(100, HW - 100), rng.integers(100, HW - 100); m = cap(y1, x1)
                if (t[m] > 0).any(): continue
                t[m] = st + rng.normal(0, 3, m.sum()); truth_ink[m] = 0 if fp else 1
                if not fp: bump[m] = {175.: 1.5, 215.: 3., 240.: 6.}[st]
        t = np.clip(t, 0, 255).astype(np.uint8); pap = np.ones((HW, HW), bool); pap[:, :40] = False
        base = 100 + 10 * ndi.gaussian_filter(rng.normal(0, 1, (HW, HW)), 20) * 8
        for l in range(17):
            sv[k, l] = np.clip(base + rng.normal(0, 9, (HW, HW)) + (bump if 6 <= l <= 12 else 0), 0, 255).astype(np.uint8)
        inner = np.zeros((HW, HW), bool); inner[72:-72, 72:-72] = True; o = units(t, pap & inner); U[w] = o
        TR[w] = {int(u): int(np.median(truth_ink.ravel()[o['ii'][o['iu'] == j]])) for j, u in enumerate(o['uid'])}
        T[k] = t; P[k] = np.packbits(pap, axis=-1)
        W.append(dict(win=w, seg=w.split('_')[2], sample=('PHerc0139', 'PHerc0814')[k % 2], y0=0, x0=0, fold=0, part='train', comp=f'f0c{k // 2}', mask=[]))
        os.makedirs(f'{out}/maps/{w}', exist_ok=True); mp = np.clip(.1 + .05 * bump + rng.normal(0, .05, (HW, HW)), 0, 1).astype(np.float16); np.save(f'{out}/maps/{w}/p1_k+0.npy', mp)
    sv.flush(); np.save(f'{out}/pack/t_0.npy', T); np.save(f'{out}/pack/pap_0.npy', P)
    json.dump(dict(windows=W), open(f'{out}/pack/MANIFEST_V5.json', 'w')); json.dump(dict(stores={q['win']: ['0', i] for i, q in enumerate(W)}), open(f'{out}/pack/STORES.json', 'w'))
    json.dump(dict(cells={'0B': dict(train=[q['win'] for q in W])}, comp={q['win']: q['comp'] for q in W}), open(f'{out}/SPLIT3.json', 'w'))
    pickle.dump(U, open(f'{out}/units3_f0.pkl', 'wb')); json.dump(dict(map_md5={q['win']: 'fake' for q in W}), open(f'{out}/maps/MD5LIST.json', 'w')); json.dump(TR, open(f'{out}/TRUTH.json', 'w'))
    print('fake pack', out, nw, 'windows; units', {w: U[w]['n'] for w in U})
if __name__ == '__main__': main()
