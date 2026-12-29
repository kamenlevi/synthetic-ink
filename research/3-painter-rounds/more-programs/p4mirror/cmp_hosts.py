""""""
import sys, json, hashlib, numpy as np
a, b, o = sys.argv[1:4]; A, B = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False); R = {}
for k in sorted(set(A.files) | set(B.files)):
    if k == 'rec': continue
    x, y = A[k], B[k]; R[k] = dict(equal=bool(x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()), md5_a=hashlib.md5(x.tobytes()).hexdigest(), md5_b=hashlib.md5(y.tobytes()).hexdigest(), dtype=str(x.dtype), shape=list(x.shape))
ra, rb = json.loads(str(A['rec'])), json.loads(str(B['rec'])); R['rec_fields_differing'] = {k: [ra.get(k), rb.get(k)] for k in sorted(set(ra) | set(rb)) if ra.get(k) != rb.get(k)}
R['PASS'] = all(v['equal'] for k, v in R.items() if isinstance(v, dict) and 'equal' in v) and set(R['rec_fields_differing']) <= {'code', 'when', 'host_half', 'rule'}
json.dump(R, open(o, 'w'), indent=1); print('PASS' if R['PASS'] else 'FAIL', {k: v['equal'] for k, v in R.items() if isinstance(v, dict) and 'equal' in v}, 'rec diff', list(R['rec_fields_differing']))
