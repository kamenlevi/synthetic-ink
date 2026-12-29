"""lab ink0211 follow.py: at which depth does 0139's ink sit: at a fixed CT layer, or where each segment's own sheet is? Clear 0139 letters, lab fine patches; brightness letter - near bare (core px) by layer, averaged per segment.
Model FIX: one profile for all segments. Model SHEET: a * (the segment's own bare profile above its darkest layer). Model SHIFT: the common profile moved by the segment's own sheet height. Each segment is predicted from the OTHERS (a, common profile), so no model profits from more freedom. Exploratory, unchecked."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import numpy as np
F = 'LABS/fine/big'; M = np.load(f'{F}/FM_clearS.npz'); A = np.load(f'{F}/F_clearS.npy', mmap_mode='r'); w = M['win'].astype(str); I = np.flatnonzero([x.split('_')[1] == '0139' for x in w]); BOX = np.zeros((128, 128), bool); BOX[32:96, 32:96] = True
def one(i): sd = M['sd'][i]; k = (sd <= -2) & BOX; k = k if k.sum() >= 40 else (sd <= 0) & BOX; r = (sd > 5) & (sd <= 16) & ~M['bad'][i]; X = np.array(A[i]).astype(np.float32); c = X[:, :, k].mean(-1); q = X[:, :, r].mean(-1) if r.sum() >= 40 else np.full_like(c, np.nan); return c[0] - c[1], (c[0] - q[0]) - np.nanmean(c[1:] - q[1:], 0), c[1:].mean(0)
R = [one(i) for i in I]; near, ring, bare = (np.array([r[j] for r in R]) for j in range(3)); seg = np.array([w[i].split('_')[2] for i in I]); S = [s for s in np.unique(seg)]; n = np.array([(seg == s).sum() for s in S]); L = np.arange(17.)
P = np.array([bare[seg == s].mean(0) for s in S]); top = []
for p in P: j = int(np.clip(p[2:14].argmax() + 2, 1, 15)); a, b, c = p[j - 1:j + 2]; top.append(j + .5 * (a - c) / (a - 2 * b + c))
top = np.array(top); print('segment | letters | brightest layer of the bare sheet | bare grey range | letter - near at layers 0..16')
for tag, D in (('against near bare', near), ('against own ring, minus the same on bare', ring)):
    Y = np.array([np.nanmean(D[seg == s], 0) for s in S]); print('##', tag)
    for s, m, t, p, y in zip(S, n, top, P, Y): print(s, '|', m, '|', round(t, 1), '|', p.min().round(0), p.max().round(0), '|', ' '.join(f'{v:+.0f}' for v in y))
    e = {k: [] for k in ('NOTHING', 'FIX', 'SHEET', 'SHIFT')}; q = P - P.min(1, keepdims=True); al = []
    for j in range(len(S)):
        o = np.arange(len(S)) != j; W = n[o] / n[o].sum(); com = (W[:, None] * Y[o]).sum(0); a = (n[o, None] * q[o] * Y[o]).sum() / (n[o, None] * q[o] ** 2).sum(); al.append(a); mv = np.array([np.interp(L - (6. - t), L, y) for t, y in zip(top[o], Y[o])]); cs = (W[:, None] * mv).sum(0); pr = dict(NOTHING=0 * L, FIX=com, SHEET=a * q[j], SHIFT=np.interp(L - (top[j] - 6.), L, cs))
        for k in e: e[k].append(((Y[j] - pr[k]) ** 2).mean())
    print('left-out error (mean square, grey), weighted by letters:', {k: round(float((np.array(v) * n).sum() / n.sum()), 1) for k, v in e.items()}, '| letter brightness as a share of the sheet above its darkest layer: a =', round(float(np.mean(al)), 3)); r = [np.corrcoef(Y[j], q[j])[0, 1] for j in range(len(S))]; r2 = [np.mean([np.corrcoef(Y[j], q[k])[0, 1] for k in range(len(S)) if k != j]) for j in range(len(S))]; print('correlation of the letter profile with its OWN bare profile, by segment', np.round(r, 2).tolist(), 'mean', round(float(np.average(r, weights=n)), 2), '| with the OTHER segments\' profiles', round(float(np.average(r2, weights=n)), 2))
