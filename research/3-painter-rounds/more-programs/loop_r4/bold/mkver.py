"""mkver.py: dials and VERSION files of round 4's bold slots. Parent = version 2 (DVA4 / DVB4) as loop_r2 wrote it (r2parent); each candidate = those dials + ONE dial."""
import json, hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); L = 'LABS/'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); PAR = dict(A='53d66d08d4afa54d7f852647faff8f1f', B='b8341bef894715a33514eddfd60aa4cb')
for n, ch in dict(r4parentb={}, r4fibre=dict(Gf=1.0), r4sink=dict(Dz=1.0)).items():
    v = dict(name=n, dir=H, dv_md5=md5f(f'{H}/dv.py'), dials={}, dials_md5={})
    for s in 'AB':
        p = f'{L}/loop_r2/dials/DIALS_{s}_r2parent.json'; md5f(p) == PAR[s] or exit('parent dials md5'); J = json.load(open(p)); f = f'{H}/dials/DIALS_{s}_{n}.json'; json.dump(dict(J, dials={**J['dials'], **ch}, note=f'{n}: version 2 dials {PAR[s][:8]} + {ch}'), open(f, 'w'), indent=1); v['dials'][s] = f; v['dials_md5'][s] = md5f(f)
    json.dump(v, open(f'{H}/VERSION_{n}.json', 'w'), indent=1); print(n, md5f(f'{H}/VERSION_{n}.json'), v['dials_md5'])
