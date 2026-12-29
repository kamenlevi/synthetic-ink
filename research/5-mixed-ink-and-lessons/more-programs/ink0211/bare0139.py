""""""
import sys; sys.path.insert(0, 'LABS/ink0211/code'); import hostx as X, numpy as np, json, importlib.util as U
F = 'LABS/first_painters/'; d = f'{F}/data/cgen5/pack'; J = json.load(open(f'{F}/data/proxy4/SPLIT3.json'))['cells']['0B']['train']; at = json.load(open(f'{d}/STORES.json'))['stores']; w = sorted(x for x in J if '_0139_' in x)[::max(1, 51 // int(sys.argv[1]))]; R = {}; S = {}
import cv2
for n in w:
    g, i = at[n]; V = np.load(f'{d}/sv_{g}.npy', mmap_mode='r')[i]; t = np.load(f'{d}/t_{g}.npy', mmap_mode='r')[i]; P = np.unpackbits(np.load(f'{d}/pap_{g}.npy', mmap_mode='r')[i], axis=-1).astype(bool); al = (t <= 64) & (cv2.distanceTransform((np.asarray(t) < 64).astype(np.uint8), cv2.DIST_L2, 5) >= 8) & P; best = None
    for y in range(0, 1024, 256):
        for x in range(0, 1024, 256):
            m = al[y:y + 256, x:x + 256]
            if m.mean() < .5: continue
            v = np.array(V[:, y:y + 256, x:x + 256]); r = X.rows(v, m)
            if r['contrast'] < 8 or r['gap'] <= r['top']: continue
            for tag, dz, tx in (('as it is', None, 0), ('A', 1.6, .4), ('B', 1.6, .35), ('C', 1.55, .4)): q = r if dz is None else X.rows(X.hostx(v, r['top'] + .5, dz, tx, .1 if tag == 'A' else .2)[0], m); [R.setdefault((tag, k), []).append(q[k]) for k in q]
T = dict(half_width_gap_side='aim 2.46 (0211 / 0139 = 40 / 58)', next_rise='aim .35 (.50 / .23)', texture='aim .64 (.84 / 1.44)', link='aim .81', contrast='', top='', gap=''); print('tiles', len(R['as it is', 'top']), 'windows', len(w))
for k in T: print(f'{k:20s}', ' | '.join(f"{tag}: {np.nanmedian(R[tag, k]):.2f}" for tag in ('as it is', 'A', 'B', 'C')), '|', T[k])
