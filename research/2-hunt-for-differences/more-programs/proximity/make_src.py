"""SRC.json = screen2d.sources(D, ink_0B, '0B', train): D = a3data.Data(A3 kit, fold 0).names (fold 0, part 'train', manifest order); src = names indexed by ITEMS3_0B col 3, in D.names order. Read-only."""
import json, hashlib, numpy as np
md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
K, I = 'DISK/prizes_renders/the painter lab/a3main/kit_0B/A3_MANIFEST_V5.json', 'DISK/prizes_renders/the painter lab/a3main/ink_0B/ITEMS3_0B.npz'
SPL = 'LABS/first_painters/data/a3speed/kit_real_v3/SPLIT3.json'
assert md5(K) == 'dae7e62c54a5f9PLACE_A868d4bb54e7f0b3' and md5(I) == '20ef670e92f6610e1d28415e17d125c2' and md5(SPL) == '9a50c243ad3e181ed336c78768dbcb63'
names = [q['win'] for q in json.load(open(K))['windows'] if q['fold'] == 0 and q['part'] == 'train']
it = np.load(I)['items']; w = {names[i] for i in it[:, 3]}; tr = set(json.load(open(SPL))['cells']['0B']['train'])
assert w <= tr, 'an outline from outside the training half'
src = [n for n in names if n in w]
json.dump(dict(src=src, how=__doc__, kit_manifest=md5(K), items=md5(I), split=md5(SPL), d_names=len(names), train_0B=len(tr), excluded_train=sorted(tr - w)), open('SRC.json', 'w'), indent=1)
print(len(names), 'D.names;', len(src), 'src;', len(tr - w), 'training windows not in src:', sorted({x.split('_')[1] for x in tr - w}), '; src scrolls', sorted({x.split('_')[1] for x in src}))
