""""""
import sys, json, os, numpy as np
O = os.path.dirname(os.path.abspath(__file__)) + '/out'; LB = 'LABS/'
for side, rf in (('A', 'p4mirror/big/T_P4_VC_P4B.json'), ('B', 'fe3host/out/T_P4_VC_P4A.json')):
    J = json.load(open(f'{LB}/{rf}')); L = next(v for v in J.values() if isinstance(v, list) and len(v) > 500); print(f'== {side}: rise at o -3..+8')
    for nm, lo, hi in (('s < 6', -99, 6), ('s >= 6', 6, 99)):
        X = [o['depth'] for o in L if lo <= o['s'] < hi]; print(f'  {nm:7s} real   n {len(X):4d}', np.nanmean(np.array(X, float), 0).round(3))
        for c in sys.argv[2:]:
            V = [v for v in json.load(open(f'{O}/VIEWS_{sys.argv[1]}_{side}_{c}.json'))['views'] if v['arm'] == 'D' and v['par']['s'] is not None and lo <= v['par']['s'] < hi]; print(f'  {nm:7s} {c:7s}n {len(V):4d}', np.nanmean([v['E3']['depth'] for v in V], 0).round(3))
