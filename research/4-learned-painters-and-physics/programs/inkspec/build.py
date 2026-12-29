"""lab inkspec build.py (the test page): the arms of one letter. Host = its near bare spot; everything lies under the letter's own outline (full inside, 0 at 6 px outside). Each arm x has a twin x_t made in the same way with bare papyrus where x has ink.
pieces pB: B px pieces of OTHER letters' ink from other places, all 17 layers as one, neighbours blended over 4 px with weights whose squares add up to 1 (strength kept in the seam), each piece's own mean per layer taken off (no brightness steps).
patterns vK / dK: 8 x 8 px x 17 layers patterns learned from the OTHER half's strokes; only the first K of them are set to what the ink has, all the rest stays the host's papyrus. v = strongest in ink first, d = strongest difference between ink and bare first.
amounts: gs = Gaussian texture with the stroke's own strengths and links (every fineness, direction and pair of layers), places random; am = the HOST's own papyrus, filtered so that it gets the stroke's strengths and links, places the papyrus's own."""
from arms import *
PS = (4, 8, 16, 32, 64); KS = (10, 30, 100, 300); Q = 8; m_ = 4; NL = 17; HB_ = lambda x, s: cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)
def rescale(S, j, i, Z): (a, b), (aj, bj) = S.st[S.win[i]], S.st[S.win[j]]; return np.where(Z == 0, 0, (Z - aj) / bj * b + a).astype(np.float32)
class Lib:
    def __init__(s, S, J): s.S, s.J, s.c, s.e = S, list(J), {}, {}
    def crop(s, j):
        if j not in s.c: len(s.c) > 60 and s.c.pop(next(iter(s.c))); z = s.S.x(j); s.c[j] = (z[0], z[2])
        return s.c[j]
    def spots(s, j, W):
        """corners of W x W px windows lying wholly in letter j's ink (first choice), no empty px in ink or bare source"""
        if (j, W) not in s.e:
            L, F = s.crop(j); good = (s.S.sd[j] <= 0) & (L > 0).all(0) & (F > 0).all(0); I = np.pad(good.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); n = I[W:, W:] - I[:-W, W:] - I[W:, :-W] + I[:-W, :-W]; s.e[j, W] = n.astype(np.float32) / W ** 2
        return s.e[j, W]
def pieces(S, lib, i, B, g):
    """-> ink field, bare field (128, 128, 17) without piece means, share of scored px filled with ink"""
    W = B + m_; sd = S.sd[i]; k = (sd <= 0) & BOX; D = [j for j in lib.J if S.place[j] != S.place[i]]; r = np.ones(W, np.float32); t = (np.arange(m_) + .5) / m_ * np.pi / 2; r[:m_] = np.sin(t); r[-m_:] = np.cos(t); wt = np.outer(r, r).astype(np.float32); O = np.zeros((2, 128, 128, NL), np.float32); cov = np.zeros((128, 128), np.float32); oy, ox = g.integers(0, B, 2)
    for y in range(-oy, 128, B):
        for x in range(-ox, 128, B):
            q = (slice(max(y, 0), min(y + W, 128)), slice(max(x, 0), min(x + W, 128))); u = (slice(q[0].start - y, q[0].stop - y), slice(q[1].start - x, q[1].stop - x))
            if q[0].start >= q[0].stop or q[1].start >= q[1].stop or not (sd[q] < 6).any(): continue
            need = sd[q] <= 0; best = (-1,)
            for j in g.choice(D, 6, replace=False):
                n = lib.spots(j, W); full = np.argwhere(n >= .999)
                if len(full): a, b = full[g.integers(len(full))]; best = (1., int(j), int(a), int(b)); break
                gd = S.sd[j] <= 0; c_ = np.stack([g.integers(0, 129 - W, 40), g.integers(0, 129 - W, 40)], 1)
                for a, b in c_:
                    v = gd[a:a + W, b:b + W][u][need].mean() if need.any() else 1.
                    if v > best[0]: best = (float(v), int(j), int(a), int(b))
            _, j, a, b = best; gd = (S.sd[j] <= 0)[a:a + W, b:b + W]
            for e in (0, 1): Z = rescale(S, j, i, np.moveaxis(lib.crop(j)[e][:, a:a + W, b:b + W].astype(np.float32), 0, -1)); Z = Z - Z[gd].mean(0) if gd.sum() > 8 else Z - Z.mean((0, 1)); O[(e,) + q] += (wt[..., None] * Z)[u]
            cov[q] += (wt ** 2 * gd)[u]
    return O[0], O[1], float(cov[k].mean())
def patchset(X, use, step=2):
    """all Q x Q x 17 patches lying wholly in use -> (n, Q*Q*17)"""
    I = np.pad(use.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); n = I[Q:, Q:] - I[:-Q, Q:] - I[Q:, :-Q] + I[:-Q, :-Q]; c_ = np.argwhere(n == Q * Q); c_ = c_[(c_.sum(1) % step) == 0]; v = np.lib.stride_tricks.sliding_window_view(X, (Q, Q), (0, 1)); return v[c_[:, 0], c_[:, 1]].reshape(len(c_), -1)          # order: layer, y, x
def learn(S, J, half):
    """patterns for letters of 'half', learned from the other half's moved ink and bare papyrus"""
    D = Q * Q * NL; C = np.zeros((2, D, D)); n = [0, 0]
    for j in J:
        if S.tune[j] == half: continue
        L, N, F, G2 = get(S, j); a, b = S.st[S.win[j]]
        for e, Z in ((0, L), (1, F)): use = (S.sd[j] <= 0) & (Z > 0).all(-1); P = patchset((Z - HB_(Z, 8.)) / b, use).astype(np.float64); C[e] += P.T @ P; n[e] += len(P)
    C = [c / k for c, k in zip(C, n)]; lam, U = np.linalg.eigh(C[0]); v = U[:, ::-1][:, :max(KS)]; R = C[1] + .02 * np.trace(C[1]) / D * np.eye(D); W = np.linalg.cholesky(R); Wi = np.linalg.inv(W); l2, U2 = np.linalg.eigh(Wi @ (C[0] + .02 * np.trace(C[1]) / D * np.eye(D)) @ Wi.T); o = np.argsort(-(l2 - 1 - np.log(l2)))[:max(KS)]; return dict(v=(v.astype(np.float32), v.astype(np.float32)), d=((Wi.T @ U2[:, o]).astype(np.float32), (W @ U2[:, o]).astype(np.float32)), lam_v=lam[::-1], lam_d=l2[o], n=n)
def setk(T, X, H, K):
    """host H with the first K patterns set to X's, every patch position, mean of all patches over a px"""
    A, B = T[0][:, :K], T[1][:, :K]; E = (X - HB_(X, 8.)) - (H - HB_(H, 8.)); v = np.lib.stride_tricks.sliding_window_view(E, (Q, Q), (0, 1)); n = v.shape[0]; O = np.zeros((128, 128, NL), np.float32); w = np.zeros((128, 128, 1), np.float32)
    for y in range(8, n - 8):          # the scored box and 14 px round it are inside
        P = (v[y].reshape(n, -1) @ A) @ B.T; P = P.reshape(n, NL, Q, Q)
        for b in range(Q): O[y:y + Q, b:b + n] += P[:, :, :, b].transpose(2, 0, 1)
        w[y:y + Q] += np.convolve(np.ones(n), np.ones(Q))[None, :, None]
    return H + O / np.maximum(w, 1)
def links(X, use, R=10):
    """strengths and links of a texture measured on the px 'use' only: 17 x 17 per frequency (128 x 65), from masked two-point sums with lags up to R px, tapered"""
    p = 256; M = use[..., None]; Z = np.where(M, X - HB_(X, 8.), 0); Z = np.where(M, Z - Z[use].mean(0), 0); fM = np.fft.rfft2(use.astype(np.float64), (p, p)); n = np.fft.irfft2(abs(fM) ** 2, (p, p)); f = np.fft.rfft2(Z.astype(np.float64), (p, p), axes=(0, 1)); y = np.fft.fftfreq(p, 1 / p); near = np.abs(y) <= R; ix = np.flatnonzero(near); tp = np.cos(np.pi * y[ix] / (2 * (R + 1))) ** 2; tp = np.outer(tp, tp); A = np.zeros((128, 128, NL, NL)); pos = (y[ix].astype(int)) % 128
    for l in range(NL):
        c_ = np.fft.irfft2(f[..., l:l + 1].conj() * f[..., l:], (p, p), axes=(0, 1))[np.ix_(ix, ix)] / np.maximum(n[np.ix_(ix, ix)], 50)[..., None] * tp[..., None]; A[np.ix_(pos, pos, [l], np.arange(l, NL))] = c_[:, :, None]
        neg = (-pos) % 128; A[np.ix_(neg, neg, np.arange(l, NL), [l])] = c_[..., None]
    F_ = np.fft.fft2(A, axes=(0, 1))[:, :65]; F_ = F_.conj(); F_ = (F_ + F_.conj().swapaxes(-1, -2)) / 2; return F_          # conj: A holds conj(f_l) f_m, the covariance is f_l conj(f_m)
def root(F_, inv=False, eps=1e-3):
    v, U = np.linalg.eigh(F_); v = np.maximum(v, eps * v.max()); return (U * (1 / np.sqrt(v) if inv else np.sqrt(v))[..., None, :]) @ U.conj().swapaxes(-1, -2)
def apply(T, Z): f = np.fft.rfft2(Z, axes=(0, 1)); return np.fft.irfft2(np.einsum('...ab,...b->...a', T, f), (128, 128), axes=(0, 1)).astype(np.float32)
def strength(O, X, k): s = lambda Z: (lambda f: f[k].std(0) + 1e-3)(Z - HB_(Z, 2.)); return O * (s(X) / s(O))
def gsynth(X, use, k, g): d = (X - HB_(X, 8.))[use].std(0) + 1e-3; Z = apply(root(links(X / d, use), eps=0.), g.standard_normal((128, 128, NL))) * d; return strength(Z, X, k)          # every layer in its own units first
def amounts(X, use, H, k, rho=.02):
    """the host's own pattern, moved by the smallest linear filter (optimal transport between two Gaussians) that gives it X's strengths and links. Every layer first in units of the host's; the same small white floor under both sides, so where neither has a pattern the filter is 1"""
    d = (H - HB_(H, 8.)).std((0, 1)) + 1e-3; full = np.ones((128, 128), bool); sq = lambda F_: root(F_, eps=0.); fl = rho * np.eye(NL)
    psd_ = lambda F_: (lambda r: r @ r)(sq(F_)) + fl; a, b = psd_(links(H / d, full)), psd_(links(X / d, use)); r, ri = root(a, eps=1e-9), root(a, True, 1e-9); T = ri @ sq(r @ b @ r) @ ri; return strength(apply(T, (H - HB_(H, 8.)) / d) * d, X, k)
def arms_r1(S, lib, i, T):
    L, N, F, G2 = get(S, i); sd = S.sd[i]; k = (sd <= 0) & BOX; w = fadew(sd); lev = N[k].mean(0); O = dict(real=L, near=N, far1=F, far2=G2, own=put(N, L, w), own_t=put(N, F, w)); info = {}
    for B in PS: a, b, c_ = pieces(S, lib, i, B, np.random.default_rng([911000, int(i), B])); O[f'p{B}'], O[f'p{B}_t'] = put(N, a + lev, w), put(N, b + lev, w); info[f'p{B}'] = c_
    for t in 'vd':
        for K in KS: O[f'{t}{K}'], O[f'{t}{K}_t'] = put(N, setk(T[t], L, N, K), w), put(N, setk(T[t], F, N, K), w)
    ins = sd <= 0
    for e, X in (('', L), ('_t', F)): O['gs' + e] = put(N, gsynth(X, ins, k, np.random.default_rng([911001, int(i)])) + lev, w); O['am' + e] = put(N, amounts(X, ins, N, k) + HB_(N, 8.), w)
    for X, e in ((L, ''), (F, '_t')): O['lv' + e], O['all' + e] = put(N, X - X[k].mean(0) + lev, w), put(N, N + (X - HB_(X, 8.)) - (N - HB_(N, 8.)), w)          # controls (the checker 09:36:47): the whole letter without its own brightness; all patterns under 8 px at once
    return O, k, info
