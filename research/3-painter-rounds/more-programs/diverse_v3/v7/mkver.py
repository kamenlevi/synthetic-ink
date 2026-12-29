""""""
import json, hashlib, os; H = os.path.dirname(os.path.abspath(__file__)); md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); V = {n: dict(name=n, dir=H, dv_md5=md5f(f'{H}/dv.py'), dials={}, dials_md5={}) for n in ('v7new', 'v7wt', 'v7turn')}
for s in 'AB':
    J = json.load(open(f'{H}/../v6/dials/DIALS_{s}_v6apart.json')); pin = lambda f: dict(path=f, md5=md5f(f)); ch = dict(Nd=pin(f'{H}/out/NEW.npz'))
    for n, add in (('v7new', {}), ('v7wt', dict(Wd=pin(f'{H}/out/WEIGHTS_{s}.npz'))), ('v7turn', dict(SR=0.0))):
        ch = {**ch, **add}; f = f'{H}/dials/DIALS_{s}_{n}.json'; os.path.exists(f) and exit('exists ' + f); json.dump(dict(J, dials={**J['dials'], **ch}, note=f'{n}: v6apart + {sorted(ch)}'), open(f, 'w'), indent=1); V[n]['dials'][s] = f; V[n]['dials_md5'][s] = md5f(f)
for n, v in V.items(): json.dump(v, open(f'{H}/VERSION_{n}.json', 'w'), indent=1); print(n, md5f(f'{H}/VERSION_{n}.json'), v['dials_md5'])
