"""clean4.py SEED N: fit1 (make4.py's way, 0841's learn half mapped on 0139 and grey fitted) laid on OWNINK's clean grounds only (y139a 220, 75, 85, 114), dressed.py's labels -> teach/clean_SEED.npy, _l.npy"""
import sys; sys.path.insert(0, '.'); import dress as D, own as O, maker as M, make as K_, numpy as np
seed, n = int(sys.argv[1]), int(sys.argv[2]); S = K_.side('learn', 'full', seed); S.ground = [O.Win('y139a', i) for i in (220, 75, 85, 114)]; V = np.zeros((2 * n, 17, 128, 128), np.uint8); L = np.full((2 * n, 128, 128), 255, np.uint8); R = []
for i in range(n):
    q = M.make(S, dict(w='soft', tries=300, best=3), i, seed); a, G = q['a'], q['ground']; near = (a > .3) & (O.edt(~q['K']) >= 6) & (G > 0).all(0)
    if near.sum() < 150: near = (a > .1) & ~q['K'] & (G > 0).all(0)
    fit = lambda v: np.clip(v.astype(np.float32) + (O.prof(G, near) - O.prof(v, near))[:, None, None], 1, 255); V[2 * i], V[2 * i + 1] = O.mix(G, fit(q['home']), a), O.mix(G, fit(q['bare']), a); one = a >= 1; L[2 * i][one & q['K'] & (a >= 1)] = 1; L[2 * i + 1][one] = 0; R.append(q['rec'])
L[(V == 0).all(1)] = 255; np.save(f'teach/clean_{seed}.npy', V); np.save(f'teach/clean_{seed}_l.npy', L); np.save(f'teach/clean_{seed}_rec.npy', R); print(n, 'pairs', len({r[0] for r in R}), 'strokes, grounds', np.bincount([r[3] for r in R]).tolist(), 'ink px', int((L == 1).sum()), 'bare', int((L == 0).sum()), 'CLEAN DONE')
