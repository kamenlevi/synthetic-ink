"""lab inkphys loop/provenance.py: run after the scoring and before 'round.py read' (the checker's note (a)). Does every score file of the round come from the filed code, the filed start weights and the right device? PASS / FAIL only; no score is opened.
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *; import glob, re
rd, vs = sys.argv[1], sys.argv[2].split(','); D = f'{HERE}/{rd}'; bad = []; n = 0
def need(x, t): x or bad.append(t)
for m in re.finditer(r'^- (\S+) ([0-9a-f]{32})$', open(f'{HERE}/FILED_LOOP.md').read(), re.M): n += 1; need(md5f(f'{HERE}/{m[1]}') == m[2], f'{m[1]} is not the filed file')
need(n == 15, f'{n} files listed in the rule, 15 expected'); need('CNN_PRE' not in os.environ, 'CNN_PRE is set'); PLAN = (md5f(f'{HERE}/round.py'), 'e49a3190d0c093f5141992c4dd2647f9')          # plan() is the same text in revisions 2 to 4; e49a3190 made the first task files
cnn = dict(code=md5f(f'{HERE}/fitcnn.py'), cnn3=md5f(f'{HERE}/cnn3.py'), pre=md5f(f'{HERE}/PRE.pt')); seen = 0
for h in ('P4A', 'P4B'):
    for v in vs + ['RRX']:
        t = md5f(f'{D}/TASKS_{h}_{v}.json'); J = json.load(open(f'{D}/TASKS_{h}_{v}.json')); need(J['code'] in PLAN, f'{h} {v}: task file made by another round.py')
        for pat, k, want in ((f'P_gbm_{h}_{v}_?.npz', 4, dict(code=md5f(f'{HERE}/fit.py'))), (f'P_cnn_{h}_{v}_0.npz', 1, cnn | dict(dev='mps')), (f'D_rep_{h}_{v}.npz', 1, cnn | dict(dev='mps')), (f'D_cpu_{h}_{v}_?.npz', None, cnn | dict(dev='cpu')), (f'D_res_{h}_{v}.npz', 1, cnn | dict(dev='cpu'))):
            if v == 'RRX': k = 1 if pat.startswith('P_cnn') else 0
            fs = glob.glob(f'{D}/{pat}'); k is None or need(len(fs) == k, f'{pat}: {len(fs)} files, {k} expected')
            for f in fs:
                z = np.load(f); seen += 1; need(str(z['tasks_md5']) == t, f'{os.path.basename(f)}: other tasks'); [need(str(z[q]) == w, f'{os.path.basename(f)}: {q} differs') for q, w in want.items()]
if not rd.startswith('mock'):          # device check 1 is taken over from the rehearsal: only while its letters, its code and its reading are the same
    M = f'{HERE}/mock1'; q = f'{M}/READ_near_same.json'; pin = open(f'{M}/READ_PIN.txt').read().split()[0] if os.path.exists(f'{M}/READ_PIN.txt') else ''; need(os.path.exists(q) and md5f(q) == pin, 'takeover: the rehearsal reading is missing or not the posted one')
    for h in ('P4A', 'P4B'):
        for k in ('REAL', 'PLANT'):
            a, b = f'{M}/F_{k}_{h}.npz', f'{D}/F_{k}_{h}.npz'
            if md5f(a) == md5f(b): print(f'takeover: F_{k}_{h}.npz same md5'); continue
            x, y = np.load(a), np.load(b); same = set(x.files) == set(y.files) and all(np.array_equal(x[c], y[c], equal_nan=x[c].dtype.kind == 'f') for c in x.files); print(f'takeover: F_{k}_{h}.npz other container, arrays', 'equal' if same else 'DIFFER'); need(same, f'takeover: F_{k}_{h}.npz differs from the rehearsal')
        z = np.load(f'{D}/F_REAL_{h}.npz'); need(md5f(f'{HERE}/crops/REAL_{h}_LOOP.npz') == str(z['src_md5']) == str(np.load(f'{M}/F_REAL_{h}.npz')['src_md5']), f'takeover: crops/REAL_{h}_LOOP.npz is not the file both were made from')
print('\n'.join(bad)); print('PROVENANCE', rd, ','.join(vs), 'PASS' if not bad else 'FAIL', '|', seen, 'score files,', n, 'filed code files'); sys.exit(bool(bad))
