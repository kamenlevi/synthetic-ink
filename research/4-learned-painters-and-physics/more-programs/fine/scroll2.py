"""lab fine scroll2.py: Paris 4 against 0139, layer by layer, with intervals; the bare papyrus' own spectrum (is the finest band alive there at all?); by depth inside the stroke; and the size of an effect 0139's sample could have missed."""
import sys; sys.argv = ['x']; sys.path.insert(0, 'LABS/fine/code'); import read_clear as R, numpy as np; t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'
S = R.load('S'); sc = np.load(R.O.replace('/out', '/big') + '/FM_clearS.npz')['scroll'].astype(str); m = sc == 'PHerc0139'; D = {'0139': {k: v[m] for k, v in S.items()}}; A, B = R.load('A'), R.load('B'); D['Paris 4'] = {k: np.concatenate([A[k], B[k]]) for k in S}
print('bare FINE rms per layer (grey):'); [print(' ', n, np.sqrt(z['fine'][:, 1:4, 0].mean((0, 1))).round(1).tolist()) for n, z in D.items()]
print('bare rms per band, layers 8-12:'); [print(' ', n, np.sqrt(z['band'][:, 1:4, :, 8:13].mean((0, 1, 3))).round(2).tolist()) for n, z in D.items()]
print('layer | brightness 0139 | Paris 4 || FINE 0139 | Paris 4 || MID 0139')
b = {n: R.Boot(z['place']) for n, z in D.items()}; lr = lambda z, k, l: .5 * np.log(z[k][:, 0, 0, l] / z[k][:, 1, 0, l])
for l in range(17): print(f'{l:2d} | ' + ' | '.join(t(b[n](D[n]['mean'][:, 0, 0, l] - D[n]['mean'][:, 1, 0, l])) for n in D) + ' || ' + ' | '.join(t(b[n](lr(D[n], 'fine', l))) for n in D) + f" || {t(b['0139'](lr(D['0139'], 'mid', l)))}")
for g in ((3, 9), (8, 13)):
    for n, z in D.items():
        v = z['sdfine'][:, :, 0, g[0]:g[1]].mean(-1); f = .5 * np.log(v[:, 0] / v[:, 1]); w = z['sdfine'][:, :, 0, g[0]:g[1]].mean(-1); print(f'6 px or more inside, layers {g[0]}-{g[1] - 1}, FINE {n}: {t(b[n](f))} | far-far placebo {t(b[n](.5 * np.log(w[:, 2] / w[:, 3])))}')
