"""lab p4method, the test rules and (255c) the test rules f6e2a3fd, the judge 17:2x line: PUBF-C's frozen sample (40 faint P4A TEACHER letters) and targets C. PUB40 uses the same 40 letters.
Input: methodB.py's VC targets file for P4A (the identical chain as T: teacher t >= 128, cg5 L75 closing, >= 100 px, faint by px.CUTS bin 0, 8 px guards, pinned basics / depth rows; P4A only, P4B never read).
Eligible letters = the file's rows (basics and depth aligned row by row: asserted). Eligible places = places with >= 1 row.
Sample: rng0 = default_rng(int(md5('PUBF-C|40').hexdigest(), 16)); places sorted, then permuted by rng0; WHOLE places taken in that order until the cumulative rows reach >= 40; the LAST place only is trimmed
to exactly 40 by rng1 = default_rng(int(md5('PUBF-C|40|trim').hexdigest(), 16)): rng1.permutation of that place's rows (in file order), the first k kept (k = 40 - rows already taken).
Targets: G5 / G6 / G8 = meas_targets.py a041169f targets() (unchanged) on the 40 rows; G9 = M0 (TARGETS_REPRODUCED 5a5cb67b).
"""
import os, sys, json, hashlib
HERE = 'LABS/fe3host'; sys.path.insert(0, HERE)
import numpy as np
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
md5f(f'{HERE}/meas_targets.py') == 'a041169f267119a30e0a7c1dbb9e1fe3' or sys.exit('meas_targets.py is not a041169f')
import meas_targets as M
from host_p4 import M0
src, out = sys.argv[1:3]; os.path.exists(out) and sys.exit('REFUSED: output exists')
J = json.load(open(src)); J.get('src') == 'VC' and J.get('half') == 'P4B' or sys.exit('not a VC / P4B targets file')
B, D = J['basics'], J['depth']; len(B) == len(D) and all(b['w'] == d['w'] and b['place'] == d['place'] for b, d in zip(B, D)) or sys.exit('basics / depth rows not aligned')
seed = lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16)
places = sorted({b['place'] for b in B}); order = [places[i] for i in np.random.default_rng(seed('PUBF-C-M|40')).permutation(len(places))]
rows = {p: [i for i, b in enumerate(B) if b['place'] == p] for p in places}; take, used = [], []
for p in order:
    if len(take) >= 40: break
    r = rows[p]; need = 40 - len(take)
    if len(r) > need: r = sorted(r[i] for i in np.random.default_rng(seed('PUBF-C-M|40|trim')).permutation(len(r))[:need]); trimmed = dict(place=p, rows=len(rows[p]), kept=need)
    take += r; used.append(p)
len(take) == 40 or sys.exit(f'only {len(take)} eligible letters')
ordinal = {}; ids = []
for i, b in enumerate(B): ordinal[i] = sum(1 for j in range(i) if B[j]['w'] == b['w'])
for i in take: ids.append(dict(row=i, window=J['windows'][B[i]['w']], ordinal_in_window=ordinal[i], place=B[i]['place'], area=B[i]['shape'][0], s=B[i]['s']))
r = M.targets(dict(basics=[B[i] for i in take], depth=[D[i] for i in take]))
C = dict(G5=r['G5']['v'], G6=r['G6']['v'], G8=r['G8']['v'], **{k: M0[k] for k in ('G9-1', 'G9+0', 'G9+1', 'G9+2')})
R = dict(C=C, filed='(255) 2 / (255c) f6e2a3fd', source=dict(file=src, md5=md5f(src), code=J.get('code'), eligible_letters=len(B), eligible_places=len(places), selection=J.get('selection')),
         sample=dict(n=40, places=used, n_places=len(used), last_place_trim=locals().get('trimmed'), seeds=['PUBF-C-M|40', 'PUBF-C-M|40|trim'], letters=ids), level=dict(G5=r['G5'], G6=r['G6'], G8=r['G8']),
         depth_from='M0 (TARGETS_REPRODUCED 5a5cb67b)', mkC=md5f(os.path.abspath(__file__)))
json.dump(R, open(out, 'w'), indent=1); print('sample:', len(used), 'places', used, 'trim', locals().get('trimmed')); print(out, md5f(out))
