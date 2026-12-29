"""lab seen cuts.py (the test page, the test page): take real clear letters apart, side B, readers 511-513 (never trained on that half).

Crops are lab fine's: 0 letter L, 1 near bare N (the host), 2 far bare F (the twin's source), 3 far bare G. D = ink of another clear letter from another place, brought to this window's own scale.
Every arm is host + mask * (part of source - the same part of host). The twin is the same line with a source that has no ink (insert arms) or other ink (remove arms)."""
import sys; mode = sys.argv[1]; sys.path.insert(0, 'LABS/match/code'); from base import *; import clearink9 as I, hashlib, time
ROOT = 'LABS/seen'; c = slice(16, 112); fn = lambda f: f'{HERE}/out/T11_B_{f}.json'; QS = np.linspace(.005, .995, 100); g_ = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)
DEP = dict(d0_3=(0, 4), d4_7=(4, 8), d8_10=(8, 11), d11_13=(11, 14), d14_16=(14, 17)); SIZ = dict(b0_2=(0, 2), b2_4=(2, 4), b4_8=(4, 8), b8_16=(8, 16), b16up=(16, 0)); PARTS = [*DEP, *SIZ, 'flat']
def part(X, name, k):
    """one part of a crop X (128, 128, 17): a depth range, a size band (Gaussian blurs, px), or the stroke's mean per layer"""
    if name in DEP: a, b = DEP[name]; o = np.zeros_like(X); o[..., a:b] = X[..., a:b]; return o
    if name in SIZ: a, b = SIZ[name]; return (g_(X, a) if a else X) - (g_(X, b) if b else 0)
    if name == 'flat': return np.broadcast_to(X[k].mean(0), X.shape)
    return X
_im = np.zeros((128, 128), np.float32); _im[64, 64] = 1; HB = {}          # each size band's own filter as a frequency response
for _b, (_p, _q) in SIZ.items(): _z = (cv2.GaussianBlur(_im, (0, 0), _p) if _p else _im) - (cv2.GaussianBlur(_im, (0, 0), _q) if _q else 0); HB[_b] = np.abs(np.fft.rfft2(_z))
HA = np.stack(list(HB.values())); PH = (HA == HA.max(0)).astype(float); PH[:, 0, 0] = 0; _w = np.full((128, 65), 2.); _w[:, 0] = _w[:, 64] = 1; WM = np.array([[(h * h * f * _w).sum() / 128 ** 2 for f in PH] for h in HA])          # WM[b, c] = what a texture of kind c gives in band b
def psd(C): v, U = np.linalg.eigh((C + C.T) / 2); return (U * np.maximum(v, 0)) @ U.T
def gauss(X, k, seed):
    """texture with X's own mean, strength per layer at every size, and links between layers (its 17 x 17 covariance per size band, measured inside the stroke k), but no pattern of X: Gaussian noise. The bands overlap, so each gets the frequencies where it is the strongest, and the five covariances are solved together"""
    mu = X[k].mean(0); T = np.stack([(lambda q: (q - q.mean(0)).T @ (q - q.mean(0)) / len(q))(part(X, b, k)[k].astype(np.float64)) for b in SIZ]); M = T / WM.sum(1)[:, None, None]
    for _ in range(60): M = np.stack([psd(m) for m in M + .8 * (T - np.tensordot(WM, M, 1)) / np.diag(WM)[:, None, None]])
    g = np.random.default_rng(seed); O = 0
    for f, m in zip(PH, M): v, U = np.linalg.eigh(m); O = O + (np.fft.rfft2(g.standard_normal(X.shape), axes=(0, 1)) * np.sqrt(f)[..., None]) @ ((U * np.sqrt(np.maximum(v, 0))) @ U.T)
    return (np.fft.irfft2(O, s=(128, 128), axes=(0, 1)) + mu).astype(np.float32)
def shuffle(X, ins, t, seed):
    """tiles of t px that lie wholly inside the stroke change places, all layers together"""
    T = [(y, x) for y in range(16, 112, t) for x in range(16, 112, t) if ins[y:y + t, x:x + t].all()]; o = X.copy(); p = np.random.default_rng(seed).permutation(len(T))
    for (y, x), j in zip(T, p): a, b = T[j]; o[y:y + t, x:x + t] = X[a:a + t, b:b + t]
    return o
def deep(X, d): return X[..., ::-1] if d == 'rev' else X[..., np.clip(np.arange(17) - d, 0, 16)]
def donor(S, i):
    K = (S.sd[i] <= 0) & BOX; J = [j for j in sorted(S.J[:120]) if S.place[j] != S.place[i]]; v = [((S.sd[j] <= 0) & K).sum() / K.sum() for j in J]; b = int(np.argmax(v)); return J[b], v[b]
def change9(S, i, H, q):
    """version 9's change, byte for byte as in glass.py"""
    sd = S.sd[i]; t, d = q['0' if S.fit[i] else '1']; sp = t['spread']; z = np.random.default_rng([900060, ord('B'), int(i)]).standard_normal(4); ln = lambda n, v: float(np.exp(sp.get(n, 0.) * v - .5 * sp.get(n, 0.) ** 2))
    return I.look(H, np.interp(sd, d['wf_px'], d['wf_w']).astype(np.float32), np.interp(sd, t['wb_px'], t['wb_w']).astype(np.float32), d, t['p'], t['q'], t['r'], np.asarray(t['b'], np.float32) + sp.get('b', 0.) * z[3], ln('F', z[0]), ln('d', z[1]), sp.get('z', 0.) * z[2])
def crops(S, i, q, rnd):
    """-> names, crops (n, 17, 128, 128) as whole grey levels 0..255, which are read at 128 px, K (scored px), Kc (scored px also covered by D's ink)"""
    X = np.moveaxis(S.x(i).astype(np.float32), 1, -1); L, N, F, G2 = X; sd = S.sd[i]; ins = sd <= 0; k = ins & BOX; j, cov = donor(S, i); (a, b), (aj, bj) = S.st[S.win[i]], S.st[S.win[j]]; Y = np.moveaxis(S.x(j).astype(np.float32), 1, -1); sc = lambda Z: np.where(Z == 0, 0, np.clip((Z - aj) / bj * b + a, 1, 255)).astype(np.float32); D, DF = sc(Y[0]), sc(Y[2]); sm = np.maximum(sd, S.sd[j]); Kc = k & (S.sd[j] <= 0); kc = Kc if Kc.sum() >= 40 else k
    fade = lambda s, lo=0, hi=6: np.interp(s, (lo, hi), (1, 0)).astype(np.float32)[..., None]; w, wo = fade(sd), fade(sm); core, coreo = fade(sd, -8, -4), fade(sm, -8, -4); put = lambda H, Z, m, n=None, kk=k: H + m * (part(Z, n, kk) - part(H, n, kk)); O = dict(real=L, near=N, far1=F, far2=G2); full = []
    if rnd == 1:
        ch = change9(S, i, N, q); O.update({f'paint{m}': N + m * ch for m in (1, 3, 10, 30)}); O.update({f'minus{m}': N - m * ch for m in (3, 10, 30)}); O.update(own=put(N, L, w), own_t=put(N, F, w), own2=put(G2, L, w), own2_t=put(G2, F, w), other=put(N, D, wo), other_t=put(N, DF, wo), hole=put(L, N, w), hole_c=put(L, N, wo), hole_ink=put(L, D, wo)); O.update(real128=L, near128=N, own128=O['own'], own_t128=O['own_t'], paint128=O['paint1'], paint10_128=O['paint10']); full = [n for n in O if n.endswith('128')]
    else:
        for n in PARTS: O[f'in_{n}'], O[f'in_{n}_t'] = put(N, L, w, n), put(N, F, w, n); O[f'out_{n}'], O[f'out_{n}_t'] = put(L, N, wo, n, kc), put(L, D, wo, n, kc)
        for n, m, mo in (('core', core, coreo), ('rim', w - core, wo - coreo)): O[f'in_{n}'], O[f'in_{n}_t'] = put(N, L, m), put(N, F, m); O[f'out_{n}'], O[f'out_{n}_t'] = put(L, N, mo), put(L, D, mo)
        for n, f in (('gauss', lambda Z: gauss(Z, k, [910000, int(i)])), ('tiles8', lambda Z: shuffle(Z, ins, 8, [910001, int(i)])), ('tiles16', lambda Z: shuffle(Z, ins, 16, [910002, int(i)])), ('deeper2', lambda Z: deep(Z, 2)), ('higher2', lambda Z: deep(Z, -2)), ('reversed', lambda Z: deep(Z, 'rev'))): O[f'in_{n}'], O[f'in_{n}_t'] = put(N, f(L), w), put(N, f(F), w)
        O['own'], O['own_t'] = put(N, L, w), put(N, F, w)
    V = np.stack(list(O.values())); host = np.stack([L if n.startswith(('out_', 'hole', 'real')) else G2 if n.startswith(('own2', 'far2')) else F if n == 'far1' else N for n in O]); V = np.where(host == 0, 0, V); return list(O), np.moveaxis(np.clip(np.rint(V), 0, 255), -1, 1), full, k, Kc, cov
def side():
    S = Side('B'); Z = np.load(f'{C2.OUT}/FM_B.npz'); S.st = dict(zip(Z['win'].astype(str), [(float(a), float(b)) for a, b in Z['st']])); S.J = np.random.default_rng(900080).permutation([i for i in range(S.n) if S.win[i] in S.st]); return S
def tabs(): return {f: I.table(fn(f), hashlib.md5(open(fn(f), 'rb').read()).hexdigest()) for f in '01'}
def score(m, smooth, V, names, full, st, k, Kc):
    """same path as glass.py: (grey - window median) / window IQR, 96 px crop, sigmoid, 1.5 px smoothing; the full ones at 128 px. -> quantiles of p on k and on Kc, mean logit on k"""
    import torch; R, RC, LG = [None] * len(V), [None] * len(V), np.zeros(len(V), np.float32); a, b = st
    for grp, s in (([j for j, n in enumerate(names) if n not in full], c), ([j for j, n in enumerate(names) if n in full], slice(0, 128))):
        for q in range(0, len(grp), 2):
            with torch.no_grad(): z = m((torch.from_numpy(V[grp[q:q + 2]][:, :, s, s].copy()).float() - a) / b)
            for j, zz in zip(grp[q:q + 2], z.numpy()): p = smooth(1 / (1 + np.exp(-zz))).astype(np.float32); kk, kc = k[s, s], Kc[s, s]; R[j] = np.quantile(p[kk], QS); RC[j] = np.quantile(p[kc], QS) if kc.sum() >= 40 else np.full(100, np.nan); LG[j] = zz[kk].mean()
    return R, RC, LG
def run(rnd, ch):
    """one chunk of 40 letters: crops are made once and shown to all three readers"""
    import torch, proof as P, resource; torch.set_num_threads(1); t0 = time.time(); ms = {e: P.reader(e) for e in (511, 512, 513)}; S = side(); q = tabs(); J = S.J[40 * ch:40 * ch + 40]; A = {e: [] for e in ms}; cv = []; tc = 0
    for i in J:
        t1 = time.time(); names, V, full, k, Kc, cov = crops(S, i, q, rnd); tc += time.time() - t1; cv.append(cov); [A[e].append(score(m, px.smooth, V, names, full, S.st[S.win[i]], k, Kc)) for e, (m, px) in ms.items()]
    for e in ms: np.savez(f'{ROOT}/out/tmp_{rnd}_{e}_{ch}.npz', names=np.array(names), r=np.array([a[0] for a in A[e]], np.float32), rc=np.array([a[1] for a in A[e]], np.float32), logit=np.array([a[2] for a in A[e]]), cov=np.array(cv), idx=J, place=S.place[J]); os.replace(f'{ROOT}/out/tmp_{rnd}_{e}_{ch}.npz', f'{ROOT}/out/R{rnd}_{e}_{ch}.npz')
    print('round', rnd, 'chunk', ch, len(J), 'letters', len(names), 'arms', f'{time.time() - t0:.0f} s, of it {tc:.0f} s making crops, peak GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), flush=True)
def test(which):
    import json as js; S = side(); q = tabs(); r = []; info = []; ok = lambda n, b: r.append((n, bool(b))); G0 = None
    kit = f'{C2.KITS}/{C2.SIDE["B"][0]}'; st = js.load(open(f'{kit}/STORES.json'))['stores']; sv = C2.rows(f'{kit}/sv_0.npy'); PB = C2.rows(f'{kit}/pap_0.npy'); M = np.load(f'{C2.OUT}/FM_clearB.npz'); yx = M['yx']; cv = []
    for i in S.J[:3]:
        v = sv(st[S.win[i]][1]); A = S.x(i); P = np.unpackbits(PB(st[S.win[i]][1]), axis=-1).astype(bool)[:, :v.shape[2]]; lo, md, hi = np.percentile(v[:, ::8, ::8][:, P[::8, ::8]], [25, 50, 75])
        ok('all 4 crops are the kit window itself, same layer order', all(np.array_equal(A[e], v[:, y - 64:y + 64, x - 64:x + 64]) for e, (y, x) in enumerate(yx[i]))); ok('scale = the training rule (median, IQR of the window\'s papyrus)', S.st[S.win[i]] == (float(md), float(hi - lo)))
        for rnd in (which,):
            n, V, full, k, Kc, cov = crops(S, i, q, rnd); D = dict(zip(n, V)); sd = S.sd[i]; far = sd >= 6; deepin = sd <= 0; cv.append(cov); ok(f'round {rnd}: untouched crops are the stored bytes', all(np.array_equal(D[a].astype(np.uint8), A[e]) for e, a in enumerate(('real', 'near', 'far1', 'far2')))); z = A[1] == 0
            if rnd == 1: ok('own = letter inside, host 6 px outside', np.array_equal(D['own'][:, deepin], np.where(z, 0, A[0])[:, deepin]) and np.array_equal(D['own'][:, far], A[1][:, far])); ok('hole = bare inside, letter crop outside', np.array_equal(D['hole'][:, far], A[0][:, far]) and np.array_equal(D['hole'][:, deepin], np.where(A[0] == 0, 0, A[1])[:, deepin])); ok('paint x10 = 10 x paint x1 where nothing clips', abs((D['paint10'] - A[1]) - 10 * (D['paint1'] - A[1]))[(D['paint10'] > 0) & (D['paint10'] < 255)].max() <= 5.6); ok('paint + minus = twice the host', abs(D['paint3'] + D['minus3'] - 2. * A[1])[(D['paint3'] > 0) & (D['minus3'] > 0) & (D['paint3'] < 255) & (D['minus3'] < 255)].max() <= 1)
            else:
                far2 = sd >= 6; ok('insert arms keep the host outside', all(np.array_equal(D[a][:, far2], A[1][:, far2]) for a in n if a.startswith('in_'))); ok('remove arms keep the letter crop outside', all(np.array_equal(D[a][:, far2], A[0][:, far2]) for a in n if a.startswith('out_')))
                f = lambda s: sum(D[s + a].astype(float) - A[1] for a in DEP); ok('the 5 depth parts add up to own', abs(f('in_') - (D['own'] - A[1].astype(float))).max() <= 2.5); f = sum(D['in_' + a].astype(float) - A[1] for a in SIZ); g = D['own'] - A[1].astype(float); free = np.all([(D['in_' + a] > 0) & (D['in_' + a] < 255) for a in SIZ], 0); ok('the 5 size parts add up to own where nothing clips (over 99 % of px)', abs(f - g)[free].max() <= 3 and (free | (A[1] == 0)).mean() > .99); ok('core + rim = own', abs((D['in_core'] - A[1].astype(float)) + (D['in_rim'] - A[1]) - g).max() <= 1.5)
                L = np.moveaxis(A[0].astype(np.float32), 0, -1); GS = [gauss(L, k, e) for e in range(12)]
                for b_, tol, lt in (('b0_2', .05, .08), ('b2_4', .2, .2), ('b4_8', .3, .35)): c1, c2 = np.cov(part(L, b_, k)[k].T), np.mean([np.cov(part(z_, b_, k)[k].T) for z_ in GS], 0); rat = np.sqrt(np.diag(c2) / np.diag(c1)); cr = lambda C: C / np.sqrt(np.outer(np.diag(C), np.diag(C))); info.append(f'{b_} strength x{rat.min():.2f}-{rat.max():.2f}, worst link gap {abs(cr(c1) - cr(c2)).max():.2f}'); ok(f'gauss (12 draws): strength within {tol}, links within {lt}, band {b_}', abs(rat - 1).max() < tol and abs(cr(c1) - cr(c2)).max() < lt)
                ok('gauss: no pattern copied', max(abs(np.corrcoef(part(L, 'b0_2', k)[k].ravel(), part(z_, 'b0_2', k)[k].ravel())[0, 1]) for z_ in GS) < .05)
                h = shuffle(L, sd <= 0, 8, 1); ok('tiles: same px values, other places', np.array_equal(np.sort(h[sd <= 0], 0), np.sort(L[sd <= 0], 0)) and (h != L).any())
    import torch; m = lambda x: x[:, 9]; nm, V, full, k, Kc, cov = crops(S, S.J[0], q, which); R, RC, LG = score(m, lambda p: p, V, nm, full, S.st[S.win[S.J[0]]], k, Kc); a, b = S.st[S.win[S.J[0]]]; ok('path: a reader that returns layer 9 gives back layer 9 of each crop, at 96 and at 128 px', all(abs(LG[j] - ((V[j][9][k] - a) / b).mean()) < 1e-4 for j in range(len(nm))))
    ag = {}; [ag.setdefault(n, []).append(b) for n, b in r]; [print('PASS' if all(b) else 'FAIL', n, len(b)) for n, b in ag.items()]; print('donor cover', np.round(cv, 2), *info, sep='\n'); sys.exit(0 if all(b for _, b in r) else 1)
if __name__ == '__main__': test(int(sys.argv[2])) if mode == 'test' else run(int(sys.argv[2]), int(sys.argv[3]))
