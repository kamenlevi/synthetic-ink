"""lab inkphys loop/device.py: is the CNN on the Mac's GPU (MPS) the same instrument as on the CPU? the judge 08:57:31 as amended 09:14:18. PASS / FAIL only: no painted AUC, difference or correlation is printed or saved.
d1 real-only cells (RR, PLANT): trained on MPS and on CPU, |difference in the cell's AUC| <= .02.   d2 every painted task trained twice on MPS: Spearman >= .90 and |dAUC| <= .02.   d3 the painted cell drawn by seed 1221 also trained on CPU: |difference in the cell's AUC| <= .02.   d4 every task's saved MPS weights score the held-out letters on MPS and CPU: Spearman >= .99.
A round takes d1 from the full-size rehearsal (mock1: the same code, the same real letters, other seeds) and does not train those CPU copies again; the rehearsal runs d1 to d4 itself.
A cell's AUC = the mean over its seeds, the number the round reads; for d1 the first 4 repeats of each real-only cell, on both devices.

files: P_cnn_H_V_0.npz (MPS), D_rep_H_V.npz (MPS again), D_cpu_H_V_i.npz (CPU training), D_res_H_V.npz (saved weights on CPU)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from read import *; import glob, random
REH = f'{HERE}/mock5/READ_near_same.json'; mock = lambda D: os.path.basename(os.path.normpath(D)).startswith('mock'); CELL = random.Random(1221).choice([(h, f) for h in ('P4A', 'P4B') for f in ('crop', 'window')]); REAL = ('RR', 'PLANT')
def ids(tasks, half, which, part='0/1'):
    i, n = map(int, part.split('/')); T = [t for t in json.load(open(tasks))['tasks'] if 'cnn' in t['fam']]; real = lambda t: t['id'].split('|')[0] in REAL
    T = [t['id'] for t in T if (not real(t) if which == 'painted' else mock(os.path.dirname(os.path.abspath(tasks))) and int(t['id'].split('|')[2]) < 4 if real(t) else (half, t['frame']) == CELL)]; return T[i::n]
def scores(fs, md, dev):
    P = {}
    for f in fs:
        z = np.load(f); str(z['tasks_md5']) == md or stop('scores of other tasks: ' + f); str(z['dev']) == dev or stop('device: ' + f)
        for k in z.files:
            if k not in META: k in P and stop('double score ' + k); P[k] = z[k]
    return P
def rho(a, b): from scipy.stats import rankdata; return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
def check(D, vs, halves):
    out = {}; auc = lambda t, p: float(wauc(np.r_[np.zeros(len(t['ia'])), np.ones(len(t['ib']))], p, np.ones((1, len(p))))[0])
    for h in halves:
        for v in vs:
            f = f'{D}/TASKS_{h}_{v}.json'; md = md5f(f); T = {t['id']: t for t in json.load(open(f))['tasks'] if 'cnn' in t['fam']}; g = lambda pat, dev: scores(sorted(glob.glob(f'{D}/{pat}')), md, dev); M, R, U, S = g(f'P_cnn_{h}_{v}_0.npz', 'mps'), g(f'D_rep_{h}_{v}.npz', 'mps'), g(f'D_cpu_{h}_{v}_*.npz', 'cpu'), g(f'D_res_{h}_{v}.npz', 'cpu')
            for w, P, need in (('MPS', M, list(T)), ('MPS again', R, ids(f, h, 'painted')), ('CPU', U, ids(f, h, 'cpu')), ('weights on CPU', S, list(T))): set(P) == set(need) or stop(f'{h} {v} {w}: tasks missing or extra')
            cells = {}; [cells.setdefault(i.rsplit('|', 1)[0], []).append(i) for i in U]
            for c, q in cells.items(): name, fr = c.split('|'); out[f'{"d1 real-only" if name in REAL else "d3 painted cell"} MPS / CPU | {h} {c}'] = abs(np.mean([auc(T[i], M[i]) - auc(T[i], U[i]) for i in q])) <= .02
            if R: out[f'd2 painted twice on MPS | {h} {v}'] = all(rho(M[i], R[i]) >= .90 and abs(auc(T[i], M[i]) - auc(T[i], R[i])) <= .02 for i in R)
            out[f'd4 same weights MPS / CPU | {h} {v}'] = all(rho(M[i], S[i]) >= .99 for i in T)
    if not mock(D):          # d1 of the rehearsal: all 8 real-only cells, on this same network and training code
        R = json.load(open(REH)); d1 = {k: x for k, x in R['device'].items() if k.startswith('d1')}; len(d1) == 8 and all(R['code'][q] == md5f(f'{HERE}/{q}.py') for q in ('cnn3', 'fitcnn', 'common')) or stop('no d1 from the rehearsal on this code'); out |= {k.replace('d1', 'd1 (rehearsal)', 1): x == 'PASS' for k, x in d1.items()}
    return {k: 'PASS' if x else 'FAIL' for k, x in out.items()}
if __name__ == '__main__': a = sys.argv[1:]; a[0] == 'ids' or stop('ids'); print(','.join(ids(*a[1:])))
