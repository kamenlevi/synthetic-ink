"""lab inkspec build2.py (the test page): arms from R1's passed tools, build.py unchanged"""
from build import *
RG = np.array([1 / 40, 1 / 12, 1 / 7, 1 / 4.5, 1 / 3, 1 / 2.4, .75])          # rings of fineness, cycles per px
F_R = np.hypot(np.fft.fftfreq(128)[:, None], np.fft.fftfreq(128)[None]); MID = (RG[:-1] + RG[1:]) / 2
def power(X, u): w = np.where(u[..., None], X - HB_(X, 20.), 0); w = np.where(u[..., None], w - w[u].mean(0), 0); P = np.abs(np.fft.fft2(w, axes=(0, 1))) ** 2; return np.stack([P[(F_R >= a) & (F_R < b)].mean(0) for a, b in zip(RG[:-1], RG[1:])]) + 1e-6          # rings x 17 layers
def moved(X, u, Y):
    """X with its own arrangement; every layer and every ring of fineness turned louder or quieter until its strength on the px u (here the scored ones) is Y's"""
    want = power(Y, u); Z = X.astype(np.float64)
    for _ in range(12):
        g = np.sqrt(want / power(Z.astype(np.float32), u)); g = np.clip(g, .5, 2.); G = np.stack([np.interp(F_R, MID, g[:, l], left=1.) for l in range(NL)], -1); Z = np.real(np.fft.ifft2(np.fft.fft2(Z, axes=(0, 1)) * G, axes=(0, 1)))
    return Z.astype(np.float32)
SC = dict(s50=.5, s70=.7, s140=1.4, s200=2.)
def arms_r2(S, i):
    L, N, F, G2 = get(S, i); sd = S.sd[i]; k = (sd <= 0) & BOX; w = fadew(sd); u = sd <= 0; O = dict(near=N, far1=F, far2=G2, own=put(N, L, w), own_t=put(N, F, w)); O['ar'] = put(N, moved(L, k, F), w); O['ba'] = put(N, moved(F, k, L), w); O['ar_t'] = O['ba_t'] = put(N, moved(F, k, G2), w)
    for a, s in SC.items():
        for X, e in ((L, ''), (F, '_t')): h = HB_(X, 8.); O[a + e] = put(N, np.clip(h + s * (X - h), 1, 255), w)
    for X, e in ((L, ''), (F, '_t')): O['lv' + e] = put(N, X - X[k].mean(0) + N[k].mean(0), w); O['am' + e] = put(N, amounts(X, u, N, k) + HB_(N, 8.), w)          # R1's two known answers as controls
    return O, k
