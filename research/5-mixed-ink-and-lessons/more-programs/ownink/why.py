"""why.py: what does moved ink show a learner, against ink in place? mean difference ink less bare, 68 numbers in units of their spread; cosine with the judge's own difference (real strokes, other heights)"""
import numpy as np; from lin import *
def one(n): X = cached(n); return X, blocks(np.load(f'{D}/{n}_l.npy')).reshape(-1, 144)
J, G = cached('judge'), blocks(np.load(f'{D}/judge_l.npy')).reshape(-1, 144); s = J.reshape(-1, 68).std(0)
def inside(X, Y): r = [X[i][Y[i] == 1].mean(0) - X[i][Y[i] == 0].mean(0) for i in range(len(X)) if (Y[i] == 1).sum() > 2 and (Y[i] == 0).sum() > 10]; return np.array(r) / s
def say(n, a): m = a.mean(0); t = m / (a.std(0) / len(a) ** .5); print(f'{n:34s} {len(a):4d} crops  cos {m @ j / np.linalg.norm(m) / np.linalg.norm(j):+.2f}  size {np.linalg.norm(m):.2f}  by kind (grey, wide grey, 1.5-3 px, 3-6 px):', *(f'{m[k:k + 17].mean():+.2f}' for k in range(0, 68, 17)), ' grey by layer', *(f'{v:+.1f}' for v in m[:17]))
q = inside(J, G); j = q.mean(0); say('judge, real, inside a crop', q)
import sys
for n in sys.argv[1:]:
    X, Y = one(n)
    say(n + ' inside', inside(X[::2], Y[::2]))
    if n.startswith('made'): say(n + ' less its twin', np.array([(X[i][Y[i] == 1] - X[i + 1][Y[i] == 1]).mean(0) for i in range(0, len(X), 2) if (Y[i] == 1).sum() > 2]) / s)
