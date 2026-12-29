""""""
import json, hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); NX = 'LABS/first_painters/code/proxy4/next'
PAR = dict(A='b469c5abc7c577083c1fed5d83afa273', B='0f1fcec316c68ca871155a6fbaf182a6')
C = dict(r2parent={}, r2deep1=dict(Js=1), r2deep2=dict(Js=2), r2jit=dict(Dq=2 / 3), r2even=dict(Sc=.5))
for n, ch in C.items():
    v = dict(name=n, dir=H, dv_md5=md5f(f'{H}/dv.py'), dials={}, dials_md5={})
    for s in 'AB':
        p = f'{NX}/DIALS_{s}_c2off.json'; md5f(p) == PAR[s] or exit('parent dials md5'); J = json.load(open(p)); f = f'{H}/dials/DIALS_{s}_{n}.json'
        json.dump(dict(J, dials={**J['dials'], 'DT': 0.0, **ch}, note=f'{n}: version 2 dials {PAR[s][:8]} + DT 0.0 (its OFF value; the file is older than that key and dv_run.py asks for it) + {ch}'), open(f, 'w'), indent=1); v['dials'][s] = f; v['dials_md5'][s] = md5f(f)
    json.dump(v, open(f'{H}/VERSION_{n}.json', 'w'), indent=1); print(n, ch, md5f(f'{H}/VERSION_{n}.json'), v['dials_md5'])
