"""identity_v5.py SIDE: ONE build, two painters installed in turn on it. (a) v5's dv.py with v4's dials (Nb, Tm absent) = v4's dv.py 668b7bfe, bitwise, on SPENT draws k 100000-100029: every array and number of the logged pair. (b) Nb 1 and Tm 0 switched on one at a time: runs, letters painted, counts only.
Pairs on odd (reserved) hosts are dropped before anything is compared. Nothing is measured, graded or saved."""
import sys, os, csv, hashlib, importlib.util as iu; s = sys.argv[1]; T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np
sp = iu.spec_from_file_location('dv4', f'{T}/dv_668b7bfe.py'); v4 = iu.module_from_spec(sp); sp.loader.exec_module(v4); v5 = DM.dv
pl = {r['win']: r['place'] for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; even = lambda w: w in pl and int(hashlib.md5((pl[w] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
P = DM.Painter(s, f'{H}/dials/DIALS_{s}_v4ro1.json'); D = dict(P.Don); P.Don['Ro'] == 1 or sys.exit('dials'); D4 = {k: v for k, v in D.items() if k not in ('Nb', 'Ct', 'Tm')}
def run(M, d): i = M.install(P.pool, P.ink, P.px, P.X15, d); return i, [P.pair(k, j) for k in range(100000, 100030) for j in (0, 1)]
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
    return np.array_equal(np.asarray(x), np.asarray(y)) if not (x is None or y is None) else x is y
(_, A), (_, B) = run(v4, D4), run(v5, D); keep = [i for i, (x, y) in enumerate(zip(A, B)) if even(str(x['w'])) and even(str(y['w']))]; same = sum(eq({k: v for k, v in A[i].items()}, B[i]) for i in keep); print(f'{s} (a) v5 off = v4: {same} of {len(keep)} pairs identical ({len(A[0])} logged fields each; {len(A) - len(keep)} pairs on odd / unlisted hosts dropped)', 'PASS' if same == len(keep) else 'FAIL', flush=True)
for nm, d in (('Nb 1', dict(D, Nb=1)), ('Ct 1', dict(D, Ct=1)), ('Tm 0', dict(D, Tm=0.))):
    i, Q = run(v5, d); q = [e for e in Q if even(str(e['w']))]; print(f'{s} (b) {nm}: {len(q)} pairs, letters painted', sum(int((np.asarray(e[u]).astype(int) != np.asarray(e['B']).astype(int)).any()) for e in q for u in ('ua', 'ub')), 'of', 2 * len(q), '| donor counts', i.get('donor'), '| components per class', i['class_components'], flush=True)
_, CUT, c = v5.donor_only(P.ink.lab, P.ink.I[:, 9]); ok = v5.usable(np.asarray(P.ink.lab), int(P.X15.L.MIN)); BI, BS = v5.bin_items(np.asarray(P.ink.lab), ok, D['SP'], P.ink.I[:, 2]); sh = [np.mean([CUT[x].mean() for x in g]) if len(g) else 0. for g in BI]
print(s, '(c) share of painted letters whose donor is cut off by its window / tile edge, by the painter\'s own draw weights:', round(float(np.dot(sh, BS)), 4), '| per area class', np.round(sh, 3).tolist(), flush=True)
