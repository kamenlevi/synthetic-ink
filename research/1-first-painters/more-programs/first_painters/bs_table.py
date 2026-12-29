"""the painter lab v07dev 'ratio_bs' table: per bank component, the SOURCE background level per layer (28) under the stroke: mean over the component's
ink mask px with W > .5 of B_s = sv - R / W (R = (sv - B_s) W as stored by the bank, c3all: B_s = the halo-excluded low-pass), from the bank's
"""
import sys, os, json, hashlib
import numpy as np
A8 = 'LABS/READERWORK/ds'; ROOT, BANK, OUT = sys.argv[1:4]
rb = open(f'{A8}/LIST_b0c.json', 'rb').read(); assert hashlib.md5(rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; SPL = {s['seg']: s['split'] for s in json.load(open(f'{A8}/SPLIT.json'))['segments']}
I = json.load(open(f'{BANK}/INDEX.json')); D = I.get('npz_dir', BANK); T = {}; cur = (None, None)
for it in sorted(I['items'], key=lambda i: i['win']):
    assert it['seg'] not in RES and SPL[it['seg']] == 'TRAIN', it['name']
    with np.load(f"{D}/{it['name']}.npz") as z: R = z['R'].astype(np.float32); W = z['weight'].astype(np.float32); m = z['mask']; y0, x0 = int(z['y0']), int(z['x0'])
    if cur[0] != it['win']: cur = (it['win'], np.load(f"{ROOT}/{it['win']}/sv.npy"))
    sel = m & (W > .5)
    if sel.sum() < 20: sel = W > .5
    sv = cur[1][:, y0:y0 + m.shape[0], x0:x0 + m.shape[1]].astype(np.float32)
    T[it['name']] = [float(x) for x in (sv[:, sel] - R[:, sel] / W[sel][None]).mean(1)]
json.dump(dict(doc=__doc__, bank_index_md5=hashlib.md5(open(f'{BANK}/INDEX.json', 'rb').read()).hexdigest(),
               bs_table_py_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(), bs=T), open(OUT, 'w'))
print('N', len(T), 'median B_s layer 6..21', np.round(np.median([v[6:22] for v in T.values()], 0), 1))
