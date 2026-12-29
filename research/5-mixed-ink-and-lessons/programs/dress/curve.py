"""curve.py SIDE N SEED (version 7, way 'curv3'; version 5 = curve_v5.py bent the fine greys too and broke the links between layers: seat .93 for 'layers'): the linear map gives bare papyrus the host's strengths and links, but not the SHAPE of its grey values (dressed crops hold darker lowest places than real ones, learn side). So after the map one rising curve a layer for the slow part (blur 4 px) and one for the fine rest, both read from BARE papyrus of the same side only, laid on every px alike; then the piece's grey fitted to the ground as in make4.py (1 number a layer). No px is moved. Prints the shape's gap before and after on bare patches the curves weren't read from"""
import sys, time, json; sys.path.insert(0, '.'); import dress as D, own as O, maker as M, make as K_, numpy as np, cv2
Q = np.r_[.0005, .002, .005, .01, .02, np.linspace(.04, .96, 24), .98, .99, .995, .998, .9995]
def parts(v): f = v.astype(np.float32); l = np.stack([cv2.GaussianBlur(q, (0, 0), 4., borderType=cv2.BORDER_REFLECT) for q in f]); return l, f - l
def bare(wins, r, most=24):
    """slow and fine parts of bare open patches of 64 px, brightest layer 4 to 9 (as dress.stats), odd and even patches apart"""
    o = ([], [])
    for q in wins:
        k4 = q.bare4 & q.open4; box = cv2.boxFilter(k4.astype(np.float32), -1, (16, 16), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT); at = np.argwhere(box[:241, :241] > .9999); n = 0
        for y, x in at[r.permutation(len(at))[:most * 3]] * 4:
            v = np.asarray(q.v[:, y:y + 64, x:x + 64]); t = v.mean((1, 2)).argmax()
            if 4 <= t <= 9 and n < most: l, h = parts(v); o[n % 2].append((l[:, ::4, ::4].reshape(17, -1), h[:, ::2, ::2].reshape(17, -1))); n += 1
    return [[np.concatenate([p[k] for p in s], 1) for k in (0, 1)] for s in o]
qu = lambda x: np.quantile(x, Q, axis=1).T
def ride(x, a, b): return np.stack([np.interp(p, u, w) + np.where(p < u[0], p - u[0], np.where(p > u[-1], p - u[-1], 0)) for p, u, w in zip(x, a, b)]).astype(np.float32)          # beyond the last known grey the curve goes on with slope 1
gap = lambda x, y: round(float(np.abs(qu(x) - qu(y)).mean()), 2)
cv_ = lambda x: np.stack([cv2.GaussianBlur(q, (0, 0), 6., borderType=cv2.BORDER_REFLECT) for q in x])
def grain_(v): return cv_(parts(v)[1] ** 2)
def whole(wins, _):
    """for each window its bare open px in patches of 64, the brightest layer 4 to 9 -> one array (17, 64, 64 * n)"""
    for q in wins:
        k4 = q.bare4 & q.open4; box = cv2.boxFilter(k4.astype(np.float32), -1, (16, 16), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT); at = np.argwhere(box[:241:8, :241:8] > .9999) * 32; o = [v for y, x in at for v in [np.asarray(q.v[:, y:y + 64, x:x + 64])] if 4 <= v.mean((1, 2)).argmax() <= 9][:60]
        if len(o) >= 4: yield np.concatenate(o, 2)
def dressed_side(s, seed, out=print):
    S = K_.side(s, 'full', seed); r = np.random.default_rng([seed, 5]); J = json.load(open('pinned/sides.json'))[s]; h = bare((O.Win(*q) for k in ('ground', 'bank', 'real') for q in J[k][:6]), r); d = bare(S.bank, r); C = [(qu(d[0][k]), qu(h[0][k])) for k in (0, 1)]
    out('CURVE', s, {n: dict(before=gap(d[1][k], h[1][k]), after=gap(ride(d[1][k], *C[k]), h[1][k]), host_halves=gap(h[0][k], h[1][k])) for k, n in ((0, 'slow'), (1, 'fine'))}, 'patches px', d[1][0].shape, h[1][0].shape)
    ix = np.searchsorted(Q, (.02, .12, .28, .5, .72, .88, .98)); u, w = (c[:, ix] for c in C[0]); st = np.diff(w) / np.maximum(np.diff(u), .5); al = np.diff(C[0][1]) / np.maximum(np.diff(C[0][0]), 1e-3); lim = np.clip(st, .6, 1.6); w = w[:, 3:4] + np.concatenate([-np.cumsum((lim * np.diff(u))[:, 2::-1], 1)[:, ::-1], np.zeros((17, 1)), np.cumsum((lim * np.diff(u))[:, 3:], 1)], 1); C[0] = (u, w); out('SLOPES of the slow curve, version 6: steepest by layer', al.max(1).round(1).tolist(), 'now', lim.max(1).round(2).tolist(), 'least', lim.min(1).round(2).tolist(), 'gap now', gap(ride(d[1][0], u, w), h[1][0]))          # version 7: seven smooth steps, no slope above 1.6 or under .6
    g = [np.stack([qu(np.log(grain_(v) + 1.)[:, ::4, ::4].reshape(17, -1)) for v in vs]).mean(0) for vs in (whole(S.bank, 1), whole([O.Win(*q) for k in ('ground', 'bank', 'real') for q in J[k][:4]], 0))]          # local strength of the fine grain, log, mean curve of the windows; closed px and ink stay out
    for w in S.bank:
        l, f = parts(w.v); shut = (w.v == 0).any(0); e = np.log(cv_(f * f) + 1.); u = ride(e.reshape(17, -1), *g).reshape(e.shape); f *= np.exp(np.clip(.5 * (u - e), -1., 1.)); w.v = np.clip(np.rint(ride(l, *C[0]) + f), 1, 255).astype(np.uint8); w.v[:, shut] = 0; w.low = np.rint(O.quarter(w.v).mean((2, 4), dtype=np.float32)).astype(np.uint8)
    return S
if __name__ == '__main__':
    s, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); t = time.time(); S = dressed_side(s, seed); X = {k: np.zeros((n, 17, 128, 128), np.uint8) for k in ('ink', 'twin', 'ground')}; E, K, R, B, WN = [], [], [], [], []
    for i in range(n):
        q = M.make(S, dict(w='soft', tries=300, best=3), i, seed); a, G = q['a'], q['ground']; near = (a > .3) & (O.edt(~q['K']) >= 6) & (G > 0).all(0)
        if near.sum() < 150: near = (a > .1) & ~q['K'] & (G > 0).all(0)
        fit = lambda v: np.clip(v.astype(np.float32) + (O.prof(G, near) - O.prof(v, near))[:, None, None], 1, 255); X['ink'][i], X['twin'][i], X['ground'][i] = O.mix(G, fit(q['home']), a), O.mix(G, fit(q['bare']), a), G; E.append(np.where(a >= 1, 2, np.where(a > 0, 3, 0))); K.append(q['K']); R.append(q['rec']); WN.append(S.P[q['rec'][0]].w.id[1])
    p = f'{K_.T9}/{s}_%s_curv3_{seed}'; [np.save(p % k + '.npy', v) for k, v in X.items()]; np.savez_compressed(p % 'm' + '.npz', e=np.array(E, np.uint8), K=np.array(K), rec=np.array(R), win=np.array(WN)); print(s, n, 'pairs', len({r[0] for r in R}), 'strokes', len(set(WN)), 'donor windows', f'{time.time() - t:.0f} s CURV MADE', flush=True)
