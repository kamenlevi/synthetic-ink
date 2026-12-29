"""reads the mock: does every control pass when nothing is wrong and fail when something is? Real P4A loop letters only."""
import sys; sys.path.insert(0, '.'); from read import *; from sklearn.metrics import roc_auc_score as A
r = np.random.default_rng(0); y = (r.random(400) < .4).astype(float); p = np.round(r.normal(size=400) + y * .5, 1); w = r.integers(0, 4, 400).astype(float); print('weighted AUC = sklearn:', abs(wauc(y, p, w[None])[0] - A(y, p, sample_weight=w)) < 1e-12)
fams = sys.argv[1].split(','); T = 'mock/TASKS.json'; J = json.load(open(T))
if fams == ['gbm']:
    for t in J['tasks']: t['fam'] = ['gbm']
    json.dump(J, open(T, 'w')) if False else None
preds = {f: [q for q in ([f'mock/P_gbm{i}.npz' for i in range(4)] if f == 'gbm' else ['mock/P_cnn.npz'])] for f in fams}
out = {}; J0 = [t for t in J['tasks']]; P = {}
for f, fs in preds.items():
    for q in fs:
        z = np.load(q); [P.__setitem__((f, k), z[k]) for k in z.files if '|' in k]
pl = np.load('mock/m0.npz')['place']; B = Boot(np.unique(pl)); L = {}
for t in J0:
    for f in t['fam']:
        if f in fams: n, fr, s = t['id'].split('|'); L.setdefault((f, fr, n), []).append((np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))], P[f, t['id']], np.r_[pl[t['ia']], pl[t['ib']]]))
for (f, fr, n), l in sorted(L.items()): print(f, fr, n, len(l), rr(l, B) if n == 'm0' else Cell(l, B).d())
for f in fams:
    for fr in ('crop', 'window'):
        c = {n: Cell(L[f, fr, n], B) for n in ('m0', 'g4b3', 'b5', 'g8') if (f, fr, n) in L}; print(f, fr, 'ON-OFF: g4b3 minus g8', diff(c['g4b3'], c['g8']), '| b5 minus itself on other splits', diff(Cell(L[f, fr, 'b5'][:1], B), Cell(L[f, fr, 'b5'][1:2], B)))
