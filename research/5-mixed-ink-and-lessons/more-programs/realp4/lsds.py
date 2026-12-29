import sys, json; sys.path.insert(0, 'code'); from lsmesh_fn import ls; from concurrent.futures import ThreadPoolExecutor
R = json.load(open('out/LIST_INK.json')); S = sorted(R)
with ThreadPoolExecutor(8) as ex: D = dict(zip(S, ex.map(lambda s: ls(f'PHercParis4/segments/{s}/ink-detection/downsampled/')[1], S)))
json.dump(D, open('out/LIST_DS.json', 'w'))
for s in ('PLACE-PLACE-068', 'PLACE-PLACE-068', 'PLACE'): print(s, *[f"\n   {k.split('downsampled/')[1]} {z/1e6:.2f} MB" for k, z in D[s]])
c = lambda q: [z for v in D.values() for k, z in v if q in k]
for q in ('new_canon', 'mrg20736', 'ink3d', 'ink_3d'): print(q, len(c(q)), 'files', round(sum(c(q)) / 1e6), 'MB'); 
print('all', sum(z for v in D.values() for _, z in v) / 1e6, 'MB')
