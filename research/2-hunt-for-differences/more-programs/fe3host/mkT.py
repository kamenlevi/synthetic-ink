"""lab p4method, the test rules the test rules: PUBF-T's frozen targets T. G5 / G6 / G8 = meas_targets.py a041169f targets() (pinned, unchanged) on
methodB's B targets file for P4A (MB s511 0B 01eca415, t' >= 128, cg5 L75 components, pinned basics / depth; P4A only); G9 (o = -1, 0, +1, +2) = M0 (FE3's filed fold-0 targets, TARGETS_REPRODUCED 5a5cb67b).
"""
import os, sys, json, hashlib
HERE = 'LABS/fe3host'; sys.path.insert(0, HERE)
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
md5f(f'{HERE}/meas_targets.py') == 'a041169f267119a30e0a7c1dbb9e1fe3' or sys.exit('meas_targets.py is not a041169f')
import meas_targets as M
from host_p4 import M0
src, out = sys.argv[1:3]; os.path.exists(out) and sys.exit('REFUSED: output exists')
J = json.load(open(src)); J.get('src') == 'B' and J.get('half') == 'P4A' or sys.exit('not a B / P4A targets file'); r = M.targets(J)
T = dict(G5=r['G5']['v'], G6=r['G6']['v'], G8=r['G8']['v'], **{k: M0[k] for k in ('G9-1', 'G9+0', 'G9+1', 'G9+2')})
R = dict(T=T, filed='(250b) the test rules', level_from=dict(file=src, md5=md5f(src), code=J.get('code'), letters=len(J['basics']), places=len({o['place'] for o in J['basics']}), selection=J.get('selection'), G5=r['G5'], G6=r['G6'], G8=r['G8']),
         depth_from='M0 (TARGETS_REPRODUCED 5a5cb67b)', mkT=md5f(os.path.abspath(__file__)))
json.dump(R, open(out, 'w'), indent=1); print(json.dumps(T)); print(out, md5f(out))
