"""lab fine quick.py: headline rows of read_clear.py (brightness, FINE, MID in the core, letter / near / far) in one light pass, same crops, same definitions, same place redraws. A first number, replaced by read_clear.py."""
import sys; sys.path.insert(0, 'LABS/fine/code'); import numpy as np, time
from meas import G
import cv2; cv2.setNumThreads(1)
O = 'LABS/fine/big'
import importlib; sys.argv = ['x']; from read_clear import Boot
def run(side, step):
    M = np.load(f'{O}/FM_clear{side}.npz'); sd, bad = M['sd'], M['bad']; A = np.load(f'{O}/F_clear{side}.npy', mmap_mode='r'); h = A.shape[-1] // 2; box = np.zeros(sd.shape[1:], bool); box[h - 32:h + 32, h - 32:h + 32] = True; I = np.arange(len(sd))[::step]; o = np.full((len(I), 4, 3, 17), np.nan)
    for n, i in enumerate(I):
        X = np.array(A[i]); m = (sd[i] <= -2) & box; m = m if m.sum() >= 40 else (sd[i] <= 0) & box
        for a in range(4): x = np.moveaxis(X[a], 0, -1).astype(np.float32); g2, g4 = G(x, 2.), G(x, 4.); f, d = x - g2, g2 - g4; o[n, a] = x[m].mean(0), (f[m] ** 2).mean(0), (d[m] ** 2).mean(0)
    return o, M['place'][I]
if __name__ == '__main__':
    t0 = time.time(); D = {s: run(s, 1) for s in 'AB'}; t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'; pl = np.concatenate([D[s][1] for s in 'AB']); al = np.concatenate([D[s][0] for s in 'AB']); B = {'AB': Boot(pl), 'A': Boot(D['A'][1]), 'B': Boot(D['B'][1])}; V = {'AB': al, 'A': D['A'][0], 'B': D['B'][0]}
    lg = lambda v, a, b: .5 * np.log(v[..., a:b].mean(-1)); print('patches', {k: len(v) for k, v in V.items()}, 'places', len(set(pl)), f'{time.time() - t0:.0f} s')
    for g in ((0, 4), (4, 8), (8, 13), (13, 17)):
        for nm, f in (('brightness', lambda v: v[:, :, 0, g[0]:g[1]].mean(-1)), ('FINE log ratio', lambda v: lg(v[:, :, 1], *g)), ('MID log ratio', lambda v: lg(v[:, :, 2], *g))):
            q = {k: f(v) for k, v in V.items()}; print(f'layers {g[0]}-{g[1] - 1} {nm:15s} near:', ' | '.join(k + ' ' + t(B[k](q[k][:, 0] - q[k][:, 1])) for k in q), '| far', t(B['AB'](q['AB'][:, 0] - q['AB'][:, 2:4].mean(1))), '| placebo near-far', t(B['AB'](q['AB'][:, 1] - q['AB'][:, 2:4].mean(1))))
    print('per layer: brightness | FINE log ratio, letter - near')
    for l in range(17): print(l, t(B['AB'](al[:, 0, 0, l] - al[:, 1, 0, l])), '|', t(B['AB'](.5 * np.log(al[:, 0, 1, l] / al[:, 1, 1, l]))))
