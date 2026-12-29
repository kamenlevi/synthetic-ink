import sys; sys.path.insert(0, 'code'); import json, re
from lsmesh_fn import ls
from tifhead import head, rng
from concurrent.futures import ThreadPoolExecutor
J = json.load(open('out/LIST_P4.json')); S = sorted(J)
with ThreadPoolExecutor(8) as ex: R = dict(zip(S, ex.map(lambda s: ls(f'PHercParis4/segments/{s}/ink-detection/', '/'), S)))
json.dump(R, open('out/LIST_INK.json', 'w'))
from collections import Counter
print(Counter(re.sub(r'.*volume-', '', k.split('/')[-1])[15:] if 0 else k.split('.')[-1] for v in R.values() for k, _ in v[1]))
for s in ('PLACE-PLACE-068', 'PLACE-PLACE-068', 'PLACE-PLACE-100'):
    print(s); [print('   ', k.split('/')[-1], round(z / 1e6, 1)) for k, z in R[s][1]]; print('   dirs', [p.split('/')[-2] for p in R[s][0]])
names = {256: 'W', 257: 'H', 258: 'bits', 259: 'comp', 322: 'tw', 323: 'th', 278: 'rps', 324: 'toff', 273: 'soff', 279: 'scnt', 325: 'tcnt', 317: 'pred', 339: 'fmt', 330: 'sub'}
for s in ('PLACE-PLACE-068', 'PLACE-PLACE-068'):
    for k, z in R[s][1]:
        if k.endswith('.tif'): e, g, T = head(k); print(k.split('volume-')[-1][:50], 'big' if g else '', {names.get(t, t): v[2] for t, v in T.items()})
