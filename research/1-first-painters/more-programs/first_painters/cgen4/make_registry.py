""""""
import hashlib, json, os, numpy as np
S = 'LABS/first_painters/'; P = 'data/cgen4/pack_v1'; m5 = lambda b: hashlib.md5(b).hexdigest(); M = json.load(open(f'{S}/{P}/MANIFEST.json')); F = json.load(open(f'{S}/{P}/FOLDS.json'))['fold_of_segment']; R = {}
for w in M['windows']:
    d = f"{S}/data/d1merged2/{w['win']}"; sv = np.load(f'{d}/sv.npy'); t = np.load(f'{d}/truth.npy'); assert json.load(open(f'{d}/win.json'))['seg'] == w['seg'] and F[w['seg']] == w['fold']
    assert m5(np.ascontiguousarray(sv[6:23])) == w['md5_sv17'] and m5(t.tobytes()) == w['md5_t'], w['win']; h = m5(np.ascontiguousarray(sv)); assert h not in R; R[h] = dict(win=w['win'], seg=w['seg'], t_md5=w['md5_t'])
assert len(R) == 240; o = dict(root='data/d1merged2', folds_file=f'{P}/FOLDS.json', folds_md5=m5(open(f'{S}/{P}/FOLDS.json', 'rb').read()), manifest_md5=m5(open(f'{S}/{P}/MANIFEST.json', 'rb').read()), fold_of_segment=F, by_sv_md5=R)
json.dump(o, open(f'{S}/data/cgen4/REGISTRY.json', 'w'), indent=1); print('REGISTRY', len(R), m5(open(f'{S}/data/cgen4/REGISTRY.json', 'rb').read()))
