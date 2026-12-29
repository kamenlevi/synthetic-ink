import sys; sys.path.insert(0, 'code'); import json
from tifhead import *
J = json.load(open('out/LIST_P4.json')); names = {256: 'W', 257: 'H', 258: 'bits', 259: 'comp', 322: 'tw', 323: 'th', 278: 'rps', 324: 'toff', 273: 'soff', 279: 'scnt', 325: 'tcnt', 317: 'pred', 339: 'fmt'}
S = [s for s in J if not __import__('os').path.exists(f'out/mesh/{s}.npz')]
def f(s):
    k = [k for k, z in J[s]['mesh'] if 'PLACE' in k and k.endswith('/x.tif')][0]
    try: b = rng(k, 0, 16); e, g, T = head(k); return s, b[:8], {names[t]: v for t, v in T.items() if t in names}
    except Exception as x: return s, repr(x)[:80]
with ThreadPoolExecutor(12) as ex: [print(*r) for r in ex.map(f, S)]
