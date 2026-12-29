"""lab inkphys loop5/diag/balance.py, report-only (the judge 12:35:07 B): does the class balance per fold line up with the real-against-real deviations? Real letters only. The full round's CNN score files (f1/P_cnn_*) are NOT opened: its repeats' AUCs come from RRCHECK.json (already posted).
x = the mechanical term: sum over folds of (share of class B among the scored letters - share overall) x (share of class B in training - share overall), weighted by letters; it is negative when a fold rich in B is scored by a classifier that saw less B.
Beside, on the real-letter rehearsals only (mock1 CNN, mock5 features): AUC over all folds together against the mean of the AUCs inside each fold."""
import sys, os, re, json; import numpy as np; H = 'LABS/inkphys'; sys.path.insert(0, H + '/loop5'); import fit as FT; from read import wauc; import glob
A1 = lambda y, p: float(wauc(y, p, np.ones((1, len(y))))[0]); pc = {}
def pl(f): return pc.setdefault(f, np.load(f)['place'])
def bal(t):
    p = np.r_[pl(t['A'])[t['ia']], pl(t['B'])[t['ib']]]; y = np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))]; fo = FT.folds(p, t['seed']); m = y.mean(); return y, fo, float(sum((fo == k).mean() * (y[fo == k].mean() - m) * (y[fo != k].mean() - m) for k in np.unique(fo))) * 1e4, float(np.ptp([y[fo == k].mean() for k in np.unique(fo)]))
X, Y, C = [], [], []
for rd, v1 in (('mock1', 'near'), ('f1', 'v2')):
    R = json.load(open(glob.glob(f'{H}/loop/{rd}/RRCHECK*.json')[0]))['cells']
    for h in ('P4A', 'P4B'):
        for v in (v1, 'RRX'):
            for t in json.load(open(f'{H}/loop/{rd}/TASKS_{h}_{v}.json'))['tasks']:
                n, fr, s = t['id'].split('|')
                if n != 'RR' or 'cnn' not in t['fam']: continue
                y, fo, x, rg = bal(t); X.append((x, rg)); Y.append(R[f'{h} cnn {fr}']['seeds'][int(s)] - .5); C.append((rd, h, fr))
X, Y = np.array(X), np.array(Y); print('CNN repeats', len(Y), 'mean deviation %+.4f, sd %.4f' % (Y.mean(), Y.std(ddof=1)))
print('fold balance: mean spread of the B share over the 5 folds (max - min) %.3f' % X[:, 1].mean()); 
for i, n in ((0, 'mechanical term'), (1, 'spread')): r = np.corrcoef(X[:, i], Y)[0, 1]; b = np.polyfit(X[:, i], Y, 1); print(f'{n}: correlation with the deviation {r:+.2f} (chance: +-{1.96 / len(Y) ** .5:.2f}); fitted deviation at perfect balance {b[1]:+.4f}')
for c in sorted(set(C)): q = [i for i, z in enumerate(C) if z == c]; print('  ', *c, f'deviation {Y[q].mean():+.4f}  term {X[q, 0].mean():+.2f}  spread {X[q, 1].mean():.3f}')
for nm, rd, fam in (('mock1 CNN', f'{H}/loop/mock1', 'cnn'), ('mock5 features', f'{H}/loop5/mock5', 'gbm')):
    a = []
    for h in ('P4A', 'P4B'):
        for tf in sorted(glob.glob(f'{rd}/TASKS_{h}_near.json') + glob.glob(f'{rd}/TASKS_{h}_RRX.json')):
            v = tf.split('_')[-1][:-5]; P = {}
            for f in glob.glob(f'{rd}/P_{fam}_{h}_{v}_*.npz'): z = np.load(f); P |= {k: z[k] for k in z.files if k.startswith('RR|')}
            for t in json.load(open(tf))['tasks']:
                if t['id'] in P: y, fo, x, _ = bal(t); p = P[t['id']]; g = np.isfinite(p); a.append((A1(y[g], p[g]), np.mean([A1(y[g & (fo == k)], p[g & (fo == k)]) for k in np.unique(fo)]), h, t['frame']))
    for h in ('P4A', 'P4B'):
        for fr in ('crop', 'window'): q = np.array([z[:2] for z in a if z[2:] == (h, fr)]); print(f'{nm} {h} {fr}: {len(q)} repeats, folds pooled {q[:, 0].mean():.4f}, inside folds {q[:, 1].mean():.4f} (+-{q[:, 1].std(ddof=1) / len(q) ** .5:.4f})')
    q = np.array([z[:2] for z in a]); print(f'{nm} ALL: pooled {q[:, 0].mean():.4f} (+-{q[:, 0].std(ddof=1) / len(q) ** .5:.4f}), inside folds {q[:, 1].mean():.4f} (+-{q[:, 1].std(ddof=1) / len(q) ** .5:.4f})')
