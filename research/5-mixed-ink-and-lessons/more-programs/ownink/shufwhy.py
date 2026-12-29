"""why 'shuffled' lies under .50: labels permuted over places still say 'this crop holds ink' against 'this crop is bare'. Repair tried: permute only among the judged blocks of ink crops that hold both, bare crops left out"""
import numpy as np, ntcount as C
J, G, p = C.arm('judge'); r = np.random.default_rng(5)
for d in (1, 2, 3):
    X, Y, _ = C.arm(f'place_x_38_{d}'); a = []
    for t in range(3):
        Z = np.full_like(Y, 255)
        for i in range(len(Y)):
            k = np.flatnonzero(Y[i] < 2)
            if (Y[i] == 1).any() and (Y[i] == 0).any(): Z[i, k] = r.permutation(Y[i, k])
        a.append([round(float(np.nanmean(C.score(C.fit(X[Z < 2], Z[Z < 2], l), J, G))), 3) for l in (1., 300.)])
    print(d, 'strength 1 and 300:', a, flush=True)
