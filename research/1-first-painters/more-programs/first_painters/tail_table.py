"""the painter lab v05dev tail_map table (gen_v05dev cfg 'tail_map'): per strength bin, the tail lengths of REAL inked strokes in place. For every --bank
component passing the scorer-unit size rule (>= 150 ink px, >= 20 ridge px; obs 'eligible'), the source TRAIN window's own SV voxels on the
component's ink mask, public layers 6..21 pooled: r_hi = (max - q99) / (q99 - q50), r_lo = (q01 - min) / (q50 - q01) (+ obs empty_bins on the
"""
import sys, os, json, hashlib
import numpy as np
from scipy import ndimage as ndi
A8 = 'LABS/READERWORK/ds'; ROOT, BANK, OUT = sys.argv[1:4]
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
I = json.load(open(f'{BANK}/INDEX.json')); D = I.get('npz_dir', BANK); rows = {s: [] for s in ('faint', 'mid', 'strong')}; cur = (None, None)
def tails(v):
    q01, q50, q99 = np.percentile(v, [1, 50, 99]); return (v.max() - q99) / max(q99 - q50, 1e-3), (q01 - v.min()) / max(q50 - q01, 1e-3)
for it in sorted(I['items'], key=lambda i: i['win']):
    assert it['seg'] not in RES and SPL[it['seg']] == 'TRAIN', it['name']
    with np.load(f"{D}/{it['name']}.npz") as z: m = z['mask']; y0, x0 = int(z['y0']), int(z['x0'])
    mp = np.pad(m, 2); e = ndi.distance_transform_edt(mp)
    if not (mp.sum() >= 150 and (mp & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)).sum() >= 20): continue
    if cur[0] != it['win']: cur = (it['win'], np.load(f"{ROOT}/{it['win']}/sv.npy"))
    v = cur[1][6:22, y0:y0 + m.shape[0], x0:x0 + m.shape[1]][:, m].ravel(); rh, rl = tails(v.astype(np.float64))
    h = np.bincount(v, minlength=256)[int(v.min()):int(v.max()) + 1]
    rows[it['strength']].append(dict(name=it['name'], r_hi=float(rh), r_lo=float(rl), empty_bins=int((h == 0).sum()), n=int(v.size)))
T = {s: dict(n=len(r), r_hi=float(np.median([x['r_hi'] for x in r])), r_lo=float(np.median([x['r_lo'] for x in r])),
             r_hi_q25_75=np.percentile([x['r_hi'] for x in r], [25, 75]).tolist(), r_lo_q25_75=np.percentile([x['r_lo'] for x in r], [25, 75]).tolist(),
             empty_bins_median=float(np.median([x['empty_bins'] for x in r]))) for s, r in rows.items()}
for s in T: print(s, json.dumps(T[s]))
json.dump(dict(doc=__doc__, bank_index_md5=hashlib.md5(open(f'{BANK}/INDEX.json', 'rb').read()).hexdigest(),
               tail_table_py_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), table=T, rows=rows), open(OUT, 'w'), indent=0, sort_keys=True)
