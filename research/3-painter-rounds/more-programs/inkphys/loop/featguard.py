"""lab inkphys loop/featguard.py: the judge 11:32:31 (3), the bias guard for the FEATURE cells, before the round's read. Opens only the real-against-real tasks of the gradient boosting (12 repeats per cell). Below .485 -> that cell cannot say REACHED; above .515 -> it cannot say NOT REACHED; CANNOT TELL instead. ON minus OFF is not affected.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import glob
rd, v1 = sys.argv[1:3]; D = f'{HERE}/{rd}'; fo = f'{D}/FEATGUARD.json'; os.path.exists(fo) and stop('exists: one reading'); out = dict(round=rd, code=md5f(os.path.abspath(__file__)), cells={})
for h in ('P4A', 'P4B'):
    f = f'{D}/TASKS_{h}_{v1}.json'; T = {t['id']: t for t in json.load(open(f))['tasks'] if t['id'].startswith('RR|') and 'gbm' in t['fam']}; A = {}
    for g in sorted(glob.glob(f'{D}/P_gbm_{h}_{v1}_?.npz')):
        z = np.load(g); str(z['tasks_md5']) == md5f(f) or stop('scores of other tasks')
        for k in set(z.files) & set(T): t = T[k]; t['A'] == t['B'] and os.path.basename(t['A']) == f'F_REAL_{h}.npz' or stop('not real against real'); y = np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))]; k in A and stop('double'); A[k] = float(wauc(y, z[k], np.ones((1, len(y))))[0])
    set(A) == set(T) and len(A) == 24 or stop(f'{h}: 12 repeats per cell expected, {len(A)} found in all')
    for fr in ('crop', 'window'): a = np.array([A[f'RR|{fr}|{s}'] for s in range(12)]); m = a.mean(); g = 'REACHED' if m < .485 else 'NOT REACHED' if m > .515 else None; out['cells'][f'{h} gbm {fr}'] = dict(mean12=round(m, 4), se12=round(float(a.std(ddof=1) / 12 ** .5), 4), blocked_word=g); print(f'{h} gbm {fr:6s} 12 repeats {m:.4f} (+-{a.std(ddof=1) / 12 ** .5:.4f}) | word blocked in this cell:', g or 'none')
json.dump(out, open(fo, 'w'), indent=1); print(fo, md5f(fo))
