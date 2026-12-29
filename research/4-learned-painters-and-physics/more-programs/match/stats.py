"""per letter, spot and layer: mean, FINE power, MID power in the core (quick.py's definitions). -> out/ST_<side>.npz"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *
side = sys.argv[1]; D = Side(side); o = np.zeros((D.n, 4, 3, 17), np.float32)
for i in range(D.n):
    X = D.x(i); m = core(D.sd[i])
    for a in range(4): x = np.moveaxis(X[a], 0, -1).astype(np.float32); g2, g4 = G(x, 2.), G(x, 4.); o[i, a] = x[m].mean(0), ((x - g2)[m] ** 2).mean(0), ((g2 - g4)[m] ** 2).mean(0)
np.savez(f'{HERE}/out/ST_{side}.npz', o=o, s=D.s, known=D.known, place=D.place, fit=D.fit); print(side, D.n, 'fit', int(D.fit.sum()), 'surface known', int(D.known.sum()))
