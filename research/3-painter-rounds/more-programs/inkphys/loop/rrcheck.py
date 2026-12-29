"""lab inkphys loop/rrcheck.py: runs before 'round.py read' (the judge 11:26:05 and 11:26:53). Real letters only: it opens the CNN's real-against-real tasks and nothing else.
Per CNN cell: the mean of all 12 repeats and of the 8 new ones (repeats 4 to 11). PASS = both within .47 to .53 in every cell; else no CNN word and no number, and round.py is not read.
Bias guard, on the 12-repeat mean, that cell only: below .485 -> it cannot say REACHED; above .515 -> it cannot say NOT REACHED; either way it says CANNOT TELL instead. ON minus OFF is not affected.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *
rd, v1 = sys.argv[1:3]; D = f'{HERE}/{rd}'; fo = f'{D}/RRCHECK.json'; os.path.exists(fo) and stop('exists: one reading'); out = dict(round=rd, code=md5f(os.path.abspath(__file__)), cells={}); ok = True
for h in ('P4A', 'P4B'):
    A = {}; pl = np.load(f'{D}/F_REAL_{h}.npz')['place']
    for v in (v1, 'RRX'):
        f = f'{D}/TASKS_{h}_{v}.json'; z = np.load(f'{D}/P_cnn_{h}_{v}_0.npz'); str(z['tasks_md5']) == md5f(f) or stop('scores of other tasks')
        for t in json.load(open(f))['tasks']:
            n, fr, s = t['id'].split('|')
            if n == 'RR' and 'cnn' in t['fam']: (os.path.basename(t['A']), os.path.basename(t['B'])) == (f'F_REAL_{h}.npz',) * 2 and not set(t['ia']) & set(t['ib']) or stop('not a real-against-real task'); y = np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))]; A[fr, int(s)] = float(wauc(y, z[t['id']], np.ones((1, len(y))))[0])
    for fr in ('crop', 'window'):
        a = np.array([A[fr, s] for s in range(12)]); m, new = a.mean(), a[4:].mean(); p = abs(m - .5) <= .03 and abs(new - .5) <= .03; ok &= bool(p); g = 'REACHED' if m < .485 else 'NOT REACHED' if m > .515 else None
        out['cells'][f'{h} cnn {fr}'] = dict(mean12=round(m, 4), new8=round(new, 4), old4=round(a[:4].mean(), 4), se12=round(float(a.std(ddof=1) / 12 ** .5), 4), seeds=[round(x, 3) for x in a.tolist()], PASS=bool(p), blocked_word=g); print(f'{h} cnn {fr:6s} 12 repeats {m:.4f} (+-{a.std(ddof=1) / 12 ** .5:.4f}), 8 new {new:.4f}, first 4 {a[:4].mean():.4f}', 'PASS' if p else 'FAIL', '| word blocked in this cell:', g or 'none')
q = [c['mean12'] for c in out['cells'].values()]; out['mean_of_cells'] = round(float(np.mean(q)), 4); out['PASS'] = bool(ok); json.dump(out, open(fo, 'w'), indent=1); print('mean over the 4 cells', out['mean_of_cells'], '| RRCHECK', 'PASS' if ok else 'FAIL: no CNN word and no number', fo, md5f(fo)); sys.exit(not ok)
