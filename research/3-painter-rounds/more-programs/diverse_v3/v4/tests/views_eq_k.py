"""views_eq_k.py SAVED.json NEW.json: every view of NEW (both arms) against the same (arm, k, pair, view) of SAVED: all keys except timing, and the canon rows bitwise. Prints counts and MATCH / DIFF."""
import sys, json, numpy as np
def load(f): J = json.load(open(f)); C = np.load(f[:-5] + '_canon.npy', mmap_mode='r'); return J, C, {(v['arm'], v['k'], v['pair'], v['view']): i for i, v in enumerate(J['views'])}
(A, CA, ia), (B, CB, ib) = load(sys.argv[1]), load(sys.argv[2]); st = lambda v: {k: x for k, x in v.items() if k not in ('sec', 't')}
for arm in ('U', 'D'):
    q = [k for k in ib if k[0] == arm]; miss = [k for k in q if k not in ia]; nd = sum(st(A['views'][ia[k]]) != st(B['views'][ib[k]]) for k in q if k in ia); cd = sum(not np.array_equal(CA[ia[k]], CB[ib[k]]) for k in q if k in ia)
    print(arm, 'views', len(q), 'missing', len(miss), 'differing', nd, 'canon differing', cd, 'MATCH' if q and not miss and nd == cd == 0 else 'DIFF', flush=True)
print('dv', A['code'].get('dv.py'), '->', B['code'].get('dv.py'), '| dials file', A['dials_file'], B['dials_file'])
