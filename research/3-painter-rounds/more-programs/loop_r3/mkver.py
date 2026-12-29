""""""
import json, hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); R2 = 'LABS/loop_r2/dials'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); PAR = dict(A='53d66d08d4afa54d7f852647faff8f1f', B='b8341bef894715a33514eddfd60aa4cb')
K = 'LABS/first_painters/data/teach/paris4/prep0211/kit_0211_297W2F/q0211'
HO = dict(path=K, side=448, windows=['PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE'],          # places 1, 2 and 3; W01 (place 0, 828 bare px) is left out so that places 0 and 4 stay unseen for the 0211 check
          md5={'STORES.json': '9ab2ad3f8c08270164d11232e4916ded', 'sv_0.npy': 'b7e1cae42bc645b477ae182a8fa7b76a', 't_0.npy': '54bb533137b904410ab4667252025aa3', 'pap_0.npy': '20e9fa5af5e9b816aee9858f238cafa5'})
C = dict(r3parent={}, r3host=dict(Ho=HO), r3bare=dict(Ho=HO, Bg=1), r3wide=dict(Ho=HO, Sm=2.0), r3deep=dict(Ho=HO, Js=0), r3sign=dict(Ho=HO, Pm=1.0, Pw=0.0))          # r3deep and r3sign hold their Paris 4 (off) value until a 0211 measurement passes its placebo
for n, ch in C.items():
    v = dict(name=n, dir=H, dv_md5=md5f(f'{H}/dv.py'), dials={}, dials_md5={})
    for s in 'AB':
        p = f'{R2}/DIALS_{s}_r2parent.json'; md5f(p) == PAR[s] or exit('parent dials md5'); J = json.load(open(p)); f = f'{H}/dials/DIALS_{s}_{n}.json'
        json.dump(dict(J, dials={**J['dials'], **ch}, note=f'{n}: version 2 dials {PAR[s][:8]} + {sorted(ch)}'), open(f, 'w'), indent=1); v['dials'][s] = f; v['dials_md5'][s] = md5f(f)
    json.dump(v, open(f'{H}/VERSION_{n}.json', 'w'), indent=1); print(n, md5f(f'{H}/VERSION_{n}.json'), v['dials_md5'])
