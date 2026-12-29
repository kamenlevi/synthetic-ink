""""""
import csv, json, hashlib, os
H = os.path.dirname(os.path.abspath(__file__)); L = 'LABS/'; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); PAR = dict(A='53d66d08d4afa54d7f852647faff8f1f', B='b8341bef894715a33514eddfd60aa4cb')
A = (0.0647, 0.1040, 0.1243, 0.1040); T = sum(A); C = sum(o * a for o, a in zip((-1, 0, 1, 2), A)) / T          # the parent's amounts (train3arms15 A_FE3), total and centre
soak = [[o, sum(a / 5 for q, a in zip((-1, 0, 1, 2), A) if abs(o - q) <= 2)] for o in range(-3, 5)]; film = [[0, T * (1 - C)], [1, T * C]]
for n, v in (('soak', soak), ('film', film)): t = sum(a for _, a in v); assert abs(t - T) < 1e-12 and abs(sum(o * a for o, a in v) / t - C) < 1e-12, n; print(n, [(o, round(a, 4)) for o, a in v], 'total', round(t, 4), 'centre', round(C, 3))
WIN = {s: [[r['window'], int(r['area']), int(r['y']), int(r['x'])] for r in csv.DictReader(open(f'{H}/DONORS_{s}.tsv'), delimiter='\t')] for s in 'AB'}          # mk_donors.py: each side's own training half, even places only
C_ = dict(r4parent={}, r4real=dict(Rp='real'), r4prof=dict(Rp='prof'), r4sham=dict(Rp='sham'), r4soak=dict(Ap=soak))
for n, ch in C_.items():
    v = dict(name=n, dir=H, dv_md5=md5f(f'{H}/dv.py'), dials={}, dials_md5={})
    for s in 'AB':
        p = f'{L}/loop_r2/dials/DIALS_{s}_r2parent.json'; md5f(p) == PAR[s] or exit('parent dials md5'); J = json.load(open(p)); f = f'{H}/dials/DIALS_{s}_{n}.json'; c = {k: (dict(ink=q, letters=WIN[s]) if k == 'Rp' else q) for k, q in ch.items()}
        json.dump(dict(J, dials={**J['dials'], **c}, note=f'{n}: version 2 dials {PAR[s][:8]} + {sorted(ch)}'), open(f, 'w'), indent=1); v['dials'][s] = f; v['dials_md5'][s] = md5f(f)
    json.dump(v, open(f'{H}/VERSION_{n}.json', 'w'), indent=1); print(n, md5f(f'{H}/VERSION_{n}.json'), v['dials_md5'])
