"""lab diverse views_eq.py: are two calib_views / dv_measure VIEWS files equal per arm? (v3's DT 0.0 control vs diverse's c2off: the view-level no-op check of PF0_V3 3 / 5)
"""
import sys, json, numpy as np
def load(f):
    J = json.load(open(f)); import os; C = np.load(f[:-5] + '_canon.npy') if os.path.exists(f[:-5] + '_canon.npy') else None; return J, C
(A, CA), (B, CB) = load(sys.argv[1]), load(sys.argv[2]); res = {}
for arm in ('U', 'D'):
    ia = [i for i, v in enumerate(A['views']) if v.get('arm') == arm]; ib = [i for i, v in enumerate(B['views']) if v.get('arm') == arm]
    if not ia or not ib: res[arm] = f'no {arm} views ({len(ia)} / {len(ib)})'; continue
    strip = lambda v: {k: x for k, x in v.items() if k not in ('sec', 't')}
    nd = sum(strip(A['views'][i]) != strip(B['views'][j]) for i, j in zip(ia, ib)); ce = (bool(np.array_equal(CA[ia], CB[ib])) if len(ia) == len(ib) else False) if CA is not None and CB is not None else 'n/a (no canon file)'
    res[arm] = dict(n=(len(ia), len(ib)), views_differing=int(nd), canon_equal=ce, word='MATCH' if len(ia) == len(ib) and nd == 0 and ce is not False else 'DIFF')
print(json.dumps(res)); print('ALL', 'MATCH' if all(isinstance(r, dict) and r['word'] == 'MATCH' for r in res.values()) else 'DIFF')
