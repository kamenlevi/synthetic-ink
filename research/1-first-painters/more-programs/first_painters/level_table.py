"""the painter lab round-6 dev table for gen_v07dev 'level_match': per bank component, its source halo background LEVEL = median over the halo (W > 0)
of B_s (data/cbank/v07tab/BS, code/v07_tables.py: B_s = sv - R / W of the TRAIN source window, 4x downsampled) over public layers 6..21
"""
import sys, os, json, hashlib
import numpy as np, cv2
BANK, BSD, OUT = sys.argv[1:4]; I = json.load(open(f'{BANK}/INDEX.json')); D = I['npz_dir']; LV = {}
for it in I['items']:
    with np.load(f"{D}/{it['name']}.npz") as z: W = z['weight'].astype(np.float32)
    with np.load(f"{BSD}/BS/{it['name']}.npz") as z: bs = z['bs'].astype(np.float32)
    w4 = cv2.resize(W, (bs.shape[2], bs.shape[1]), interpolation=cv2.INTER_AREA) > 0
    LV[it['name']] = float(np.median(bs[6:22][:, w4])) if w4.any() else float(np.median(bs[6:22]))
json.dump(dict(doc=__doc__, bank_index_md5=hashlib.md5(open(f'{BANK}/INDEX.json', 'rb').read()).hexdigest(),
               level_table_py_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), level=LV), open(OUT, 'w'))
v = np.array(list(LV.values())); print('N', len(v), 'level p10/50/90', np.percentile(v, [10, 50, 90]).round(1))
