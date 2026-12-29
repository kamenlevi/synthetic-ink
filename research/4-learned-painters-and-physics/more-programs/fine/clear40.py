"""lab fine clear40.py: for every letter of FM_<side>: px distance to the nearest CLEAR component (teacher median t >= 208, >= 120 px), LEARNED2's lines2.py definition. Teacher map only."""
import sys, json; sys.path.insert(0, 'LABS/fine/code'); from prep_f import *
for side in 'AB':
    M = np.load(f'{OUT}/FM_{side}.npz'); kit = f'{KITS}/{SIDE[side][0]}'; st = json.load(open(f'{kit}/STORES.json'))['stores']; T = rows(f'{kit}/t_0.npy'); d = np.full(len(M['win']), 999.)
    for w in np.unique(M['win']):
        t = T(st[w][1]); lab, n = ndi.label(t >= 128); ar = np.bincount(lab.ravel(), minlength=n + 1); ids = np.flatnonzero(ar >= 120); ids = ids[ids > 0]; med = ndi.median(t, lab, ids); cl = np.isin(lab, ids[med >= 208])
        if not cl.any(): continue
        dc = ndi.distance_transform_edt(~cl)
        for i in np.flatnonzero(M['win'] == w):
            y, x = M['yx'][i, 0]; d[i] = dc[y - C:y + C, x - C:x + C][M['K'][i]].min()
    np.save(f'{OUT}/CLEAR40_{side}.npy', d); print(side, len(d), 'near clear (<40 px)', int((d < 40).sum()), 'on places', len(set(M['place'][d < 40])), 'lone', int((d >= 40).sum()), len(set(M['place'][d >= 40])), 'any clear in window', int((d < 999).sum()))
