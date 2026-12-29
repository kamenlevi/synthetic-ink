"""lab inkspec statread.py: table of stats.py. Units: spread between bare spots (sd of far - near and own_t - near, TUNE half). First table on TUNE; which property parts own from each fake: share of pairs (same letter), TUNE | CHECK."""
import numpy as np, glob; ME = 'LABS/inkspec'
def load(h): p = [np.load(f'{ME}/out/STATS_{h}_{i}.npz') for i in range(6)]; return np.concatenate([q['r'] for q in p]), [str(a) for a in p[0]['arms']], [str(c) for c in p[0]['cols']], np.concatenate([q['place'] for q in p])
A = [load(h) for h in (0, 1)]; arms, cols = A[0][1:3]; ix = {a: j for j, a in enumerate(arms)}; r0 = A[0][0]; sp = np.sqrt(((r0[:, ix['far']] ** 2 + r0[:, ix['own_t']] ** 2) / 2).mean(0)); sp = np.maximum(sp, 1e-3); show = [a for a in arms if a not in ('far', 'far2', 'letter')]
print('mean of (arm - near) / bare spread, TUNE', len(r0), 'letters'); print(f'{"":24s}' + ''.join(f'{a:>8s}' for a in show))
for c, n in enumerate(cols): print(f'{n:24s}' + ''.join(f'{(r0[:, ix[a], c].mean() / (1 if n in ("LINKNEAR", "SIZE") else sp[c])):8.2f}' for a in show))
print('\nshare of letters whose OWN lies above the arm on the same spot, TUNE / CHECK (.5 = no difference)'); print(f'{"":24s}' + ''.join(f'{a:>10s}' for a in show if a != 'own'))
for c, n in enumerate(cols): print(f'{n:24s}' + ''.join('%10s' % '/'.join('%.2f' % ((q[0][:, ix['own'], c] > q[0][:, ix[a], c]) + .5 * (q[0][:, ix['own'], c] == q[0][:, ix[a], c])).mean() for q in A).replace('0.', '.') for a in show if a != 'own'))
def lda(a, b, use):
    """linear rule on all named properties, learned on one half, tested on the other"""
    o = []
    for tr, te in ((0, 1), (1, 0)): d = (A[tr][0][:, ix[a]] - A[tr][0][:, ix[b]])[:, use] / sp[use]; w = np.linalg.solve(np.cov(d.T) + 1. * np.eye(len(use)), d.mean(0)); o.append(((A[te][0][:, ix[a]] - A[te][0][:, ix[b]])[:, use] / sp[use] @ w > 0).mean())
    return o
u = [c for c, n in enumerate(cols) if n not in ('LINKNEAR', 'SIZE')]; print('\nall', len(u), 'properties together, linear rule, own above arm on the half it did not learn from (check, tune):'); [print(f'  {b:8s}', ' '.join('%.2f' % v for v in lda('own', b, u))) for b in show if b != 'own']
