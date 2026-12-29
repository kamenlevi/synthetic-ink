"""Does cg4.generate's Euler scheme shrink texture also with OUR starting noise (papyrus-coloured, masked by M) and WITH conditioning on the visible px? No network, no checkpoint: a Gaussian field with the mean
per-layer spectrum of fold 0's blank papyrus (cg4.prior_fit on 8 windows), a hidden stroke in a 64 x 64 torus, the EXACT conditional velocity.
For y | visible ~ N(mu, Sc) and noise N(0, P): v(x, t) = mu + (t Sc - (1 - t) P)(t^2 Sc + (1 - t)^2 P)^-1 (x - t mu). The mean follows t mu, so any solver returns it exactly; only the conditional spread is hit.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2, cg4; from scipy.linalg import eigh
def gain(l, N, mid):
    v = lambda t: (t * l - (1 - t)) / (t * t * l + (1 - t) ** 2); g = np.ones_like(l)
    for k in range(N): t, h = k / N, 1 / N; g = g * (1 + h * v(t + h / 2) * (1 + h / 2 * v(t))) if mid else g * (1 + h * v(t))
    return g ** 2                                                                            # generated variance of the mode (true: l)
P = cg4.Pack(f'{H}/../../data/cgen4/pack_v1', 0, 8); pr = cg4.prior_fit(P); L = pr['L']; sp = np.einsum('bij,bij->b', L, L) / 17; n = 64; S2 = sp[cg4.rbin(n, n)]; cov = np.fft.ifft2(S2).real
yy, xx = np.mgrid[0:n, 0:n]; py, px = yy.ravel(), xx.ravel(); C = cov[(py[:, None] - py[None]) % n, (px[:, None] - px[None]) % n]
def dog(a, b):
    E = np.zeros((n, n), np.float64); E[0, 0] = 1; f = [np.exp(-2 * (np.pi * s) ** 2 * (np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None] ** 2)) for s in (a, b)]; k = np.fft.ifft2(np.fft.fft2(E) * (f[0] - f[1])).real
    return k[(py[:, None] - py[None]) % n, (px[:, None] - px[None]) % n], (f[0] - f[1]) ** 2
print('mode alone (data variance = noise variance): Euler 32', round(float(gain(np.ones(1), 32, False)[0]), 4), '| midpoint 16', round(float(gain(np.ones(1), 16, True)[0]), 4))
for hw in (6, 10, 14):                                                                       # half width of the hidden stroke: pen stroke + 8 px halo on each side
    M = (np.abs(yy - 32) <= hw) & (np.abs(xx - 32) <= 24); h, v = np.nonzero(M.ravel())[0], np.nonzero(~M.ravel())[0]; Pn = C[np.ix_(h, h)]; B = C[np.ix_(h, v)]; jit = 1e-8 * C[0, 0]
    Sc = Pn - B @ np.linalg.solve(C[np.ix_(v, v)] + jit * np.eye(len(v)), B.T); Sc = (Sc + Sc.T) / 2; l, V = eigh(Sc, Pn + jit * np.eye(len(h))); l = np.clip(l, 1e-9, None); PV = Pn @ V; o = {}
    for nm, N, mid in (('Euler 32', 32, False), ('midpoint 16', 16, True), ('Euler 256', 256, False)):
        dC = (PV * (gain(l, N, mid) - l)) @ PV.T; r = []
        for a, b in cg4.__dict__.get('BANDS', [(.5, 1), (1, 2), (2, 4), (4, 8)]): D, k2 = dog(a, b); D = D[np.ix_(h, h)]; r.append(1 + float(((D @ dC) * D).sum()) / (len(h) * float((S2 * k2).sum()) / n ** 2))
        o[nm] = [round(float(q), 3) for q in r] + [round(float(1 + np.trace(dC) / np.trace(Pn)), 3)]
    print(f'hidden stroke {2 * hw + 1} px wide: share of the hidden variance not fixed by the visible px {np.trace(Sc) / np.trace(Pn):.2f}, median mode {np.median(l):.2f} | power generated / true, bands .5-1, 1-2, 2-4, 4-8, then variance:', o, flush=True)
for r in (.5, .7, 1.4, 2): print(f'window papyrus with {r} x the power of the prior (no conditioning): Euler 32 power', round(float(gain(np.array([r]), 32, False)[0] / r), 3), '| midpoint 16', round(float(gain(np.array([r]), 16, True)[0] / r), 3))
