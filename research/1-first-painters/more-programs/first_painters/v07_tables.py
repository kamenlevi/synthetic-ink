"""the painter lab round-6 dev tables for gen_v07dev (report-only dev; label-free at plant time):
 (1) LOWBAND.json: per public TRAIN window, per layer (28), the std of the low-band texture D = G_2(x) - G_12(x) over teacher-blank papyrus px
     (blank = t <= 64, >= 8 px from t >= 64, pap) - the source side of 'lowband_match' (the target side is measured on the target at plant time).
 (2) BS/<component>.npz: per bank component, its source background B_s = sv - R / W (W > .05; else the nearest valid value), downsampled 4x
     (float16), for 'bs_guard' (per-voxel B_t / B_s, clipped to [.5, 1]: a stroke from a brighter source is darkened onto a darker target).
"""
import sys, os, json, hashlib, glob
import numpy as np, cv2
from scipy import ndimage as ndi
A8 = 'LABS/READERWORK/ds'; ROOT, BANK, OUTD = sys.argv[1:4]
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
os.makedirs(f'{OUTD}/BS', exist_ok=True); I = json.load(open(f'{BANK}/INDEX.json')); D = I['npz_dir']; byw = {}
for it in I['items']: byw.setdefault(it['win'], []).append(it)
LB = {}
for wn in sorted(byw):
    j = json.load(open(f'{ROOT}/{wn}/win.json')); assert SPL[j['seg']] == 'TRAIN' and j['seg'] not in RES, wn
    sv = np.load(f'{ROOT}/{wn}/sv.npy'); t = np.load(f'{ROOT}/{wn}/truth.npy'); pap = np.load(f'{ROOT}/{wn}/pap.npy').astype(bool)
    blank = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap
    LB[wn] = [float((cv2.GaussianBlur(x, (0, 0), 2) - cv2.GaussianBlur(x, (0, 0), 12))[blank].std()) if blank.sum() > 1000 else None for x in sv.astype(np.float32)]
    for it in byw[wn]:
        with np.load(f"{D}/{it['name']}.npz") as z: R = z['R'].astype(np.float32); W = z['weight'].astype(np.float32); y0, x0 = int(z['y0']), int(z['x0'])
        h, w = W.shape; s = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32); ok = W > .05
        Bs = s - R / np.maximum(W, 1e-3)[None]
        if not ok.all():
            _, (iy, ix) = ndi.distance_transform_edt(~ok, return_indices=True); Bs = Bs[:, iy, ix]
        np.savez_compressed(f"{OUTD}/BS/{it['name']}.npz", bs=np.stack([cv2.resize(b, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA) for b in Bs]).astype(np.float16))
    print(wn, len(byw[wn]), flush=True)
json.dump(dict(doc=__doc__, bank_index_md5=hashlib.md5(open(f'{BANK}/INDEX.json', 'rb').read()).hexdigest(),
               v07_tables_py_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), lowband=LB), open(f'{OUTD}/LOWBAND.json', 'w'))
