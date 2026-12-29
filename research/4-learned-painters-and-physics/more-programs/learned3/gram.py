"""lab learned3 gram.py: one pass over the clear letters, after which any link / filter setting is scored without touching a picture.
Version 8's change is linear in its filter numbers: Y[l] = M_l( sum over band b, step k of C[b, l, k] * X_b[l + k] ), M_l = version 8's own modulation of that layer (direction q, evenness p, tail b, letter r), which doesn't depend on C. So the FINE and MID pattern of the painted spot is host + a linear sum of 21 basis pictures a layer, and every variance and link is a quadratic form in C. Stored per letter: those products over the stroke's core for layers up to 3 apart. Rounding to whole grey values and clipping are left out (checked by dialfast.py against the painted pictures).
prep SIDE CHUNK NCHUNK -> big/GR_<side>_<chunk>of<n>.npz.  basis order a layer: 0 host, 1 + 7 b + (k + 3), 22 = the brightness edge curve (times d of the layer, put in later)"""
import sys; av = sys.argv[1:]; sys.argv = ['x']; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink as I, cpaint as P, time
O = 'LABS/learned3/big'; NB = 23; NL = 17; G = P.G
def tab(s, half): return json.load(open(f'{HERE}/out/T8_{s}_{half}.json'))
def arr(T): return {k: np.asarray(T[k], np.float32) for k in ('g', 'h', 's', 'd', 'ref0', 'wf_px', 'wf_w')}
def basis(x, sd, T, q, F=1., fd=1.):
    """x (H, W, 17) -> host + 22 pictures a layer, (H, W, 17, 23). dz (the letter's depth shift) is left at 0"""
    ok = (x > 0).astype(np.float32); full = bool(ok.all()); B = G if full else (lambda a, z: G(a, z) / np.maximum(G(ok, z), .02)); g1, g2, g4 = B(x, 1.), B(x, 2.), B(x, 4.); wf = np.interp(sd, q['wf_px'], q['wf_w']).astype(np.float32); wb = P.weight(sd); m = wf > 0
    f = (x - g2) * ok; ref = np.sqrt((f[m] ** 2).mean(0) + 1e-3); Z = np.zeros(x.shape + (NB,), np.float32); Z[..., 0] = x; J = [(cv2.Sobel(f, cv2.CV_32F, a, 1 - a, ksize=3)[m] ** 2).mean(0) for a in (1, 0)]; r = np.clip((J[0] / np.maximum(J[1], 1e-6)) ** (T['q'] / 2), .25, 4)
    mod = np.clip((ref / np.sqrt(B(f * f, 3.) + 1e-3)) ** T['p'], .2, 4.) * (1 + T['b'] * np.clip(f / ref, -2.5, 2.5)) * np.clip((q['ref0'] / ref) ** T['r'], .4, 2.5) * wf[..., None] * F
    for b, X in enumerate((x - g1, g1 - g2, g2 - g4)):
        X = X * ok; Xx, Xy = I.sep(X, 1.4, 0), I.sep(X, 0, 1.4)
        for k in range(-3, 4):          # layer l takes the host's pattern of layer l + k, turned by LAYER l's own direction r[l]
            t = np.arange(max(0, -k), min(NL, NL - k)); o = t + k; a = X[..., o]; Y = a * ok[..., t]; Y = Y + (Y - Xx[..., o]) * (1 / np.sqrt(r[t]) - 1) + (Y - Xy[..., o]) * (np.sqrt(r[t]) - 1); Z[..., t, 1 + 7 * b + k + 3] = Y * mod[..., t]
    Z[..., 22] = wb[..., None] * fd * ok; return Z
def grams(Z, m, U=16):
    """products over the core, layer means removed: FINE and MID, layers 4..16, 0..3 apart (layer 0 is never needed) -> (2, 4, 13, 23, 23); px more than 13 from the core can't reach it"""
    ys, xs = np.nonzero(m); y0, y1, x0, x1 = max(ys.min() - 13, 0), ys.max() + 14, max(xs.min() - 13, 0), xs.max() + 14; Z = Z[y0:y1, x0:x1]; m = m[y0:y1, x0:x1]; H, W = m.shape; A = np.ascontiguousarray(Z[:, :, 1:]).reshape(H, W, -1); g2 = np.concatenate([G(A[..., i:i + 64], 2.).reshape(H, W, -1) for i in range(0, A.shape[2], 64)], 2); g4 = np.concatenate([G(A[..., i:i + 64], 4.).reshape(H, W, -1) for i in range(0, A.shape[2], 64)], 2); R = np.zeros((2, 4, 13, NB, NB), np.float32)
    for j, f in enumerate(((A - g2)[m], (g2 - g4)[m])):
        f = f - f.mean(0); f = np.concatenate([np.zeros((len(f), NB), np.float32), f], 1).reshape(-1, NL, NB); n = len(f)
        for d in range(4):
            for l in range(4, 17):
                if l - d >= 0: R[j, d, l - 4] = f[:, l].T @ f[:, l - d] / n
    return R
def prep(s, c, n, few=0):
    S = Side(s); t0 = time.time(); T = {h: tab(s, h) for h in '01'}; Q = {h: arr(T[h]) for h in '01'}; e = slice(8, 120); J = np.arange(S.n)[c::n][:few or None]; R, V = [], []
    for i in J:
        X = S.x(i); h = '0' if S.fit[i] else '1'; sd = S.sd[i][e, e]; m = core(S.sd[i])[e, e]; x = np.moveaxis(X[1][:, e, e], 0, -1).astype(np.float32); R.append(grams(basis(x, sd, T[h], Q[h]), m)); o = []
        for a in (0, 2, 3):          # the letter and two far bare spots: only their own products are needed
            y = np.moveaxis(X[a][:, e, e], 0, -1).astype(np.float32); g2, g4 = G(y, 2.), G(y, 4.); u = []
            for f in ((y - g2)[m], (g2 - g4)[m]): f = f - f.mean(0); C = f.T @ f / len(f); u.append([[C[l, l - d] for l in range(4, 17)] for d in range(4)])
            o.append(u)
        V.append(o)
    out = dict(idx=J, R=np.stack(R), V=np.array(V, np.float32), fit=S.fit[J], place=S.place[J])
    if few: return out
    np.savez(f'{O}/GR_{s}_{c}of{n}.npz', **out); print(s, 'chunk', c, 'of', n, '|', len(J), 'letters |', f'{time.time() - t0:.0f} s', flush=True)
if __name__ == '__main__' and av[0] == 'prep':
    for c in av[2].split(','): prep(av[1], int(c), int(av[3]))
if __name__ == '__main__' and av[0] == 'same':          # the trimmed code against the first version's stored numbers
    t0, c0 = time.time(), time.process_time(); z = prep('A', 0, 24, 5); o = np.load(f'{O}/OLD_GR_A_0of24.npz'); d = np.abs(z['R'] - o['R'][:5]) / (np.abs(o['R'][:5]).max((-1, -2), keepdims=True) + 1e-6); print('letters equal', (z['idx'] == o['idx'][:5]).all(), '| products: largest relative difference %.1e' % d.max(), '| letters and far spots equal', np.allclose(z['V'], o['V'][:5], rtol=1e-4), '| %.2f s of CPU a letter, %.1f s on the clock a letter' % ((time.process_time() - c0) / 5, (time.time() - t0) / 5))
