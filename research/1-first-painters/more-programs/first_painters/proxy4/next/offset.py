"""Why does real ink reach further past its outline than paint does? BROAD (the ink is wider than its label) or BESIDE (the label sits a few px off the ink, another way for each letter)? FIT places of fit_dials.py only; only letters that stand FREE (at least 70 % of the px within 14 px of the outline are away from other ink); training halves of A; no reader, no score. Tuning and diagnosis, never a result.
Per letter: contrast c(dy,dx) = mean ink-depth map under the outline moved by (dy,dx), minus nearby blank; other ink is left out. Kinds: REAL | BLANK (bare spot) | RAW (paint scaled to real's mean contrast at 0) | BROAD s (the same paint blurred by s px) | BESIDE s (the same paint moved by a random normal step of s px in y and x). All paint sits on the BLANK spot, so its noise is the spot's.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, f'{H}/..']; import cv2, numpy as np, dials as L, fit_dials as F; from multiprocessing import get_context
R = 14; BI = (0, 1.5, 3, 5, 7, 9, 11, 14.01); KINDS = ['REAL', 'BLANK', 'RAW', 'BROAD3', 'BROAD5', 'BROAD8', 'BESIDE3', 'BESIDE5', 'BESIDE8']; yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; rad = np.hypot(yy, xx)
def cmap(m, K, ok, base):
    """(29,29) contrast of the outline moved by every step; px that aren't ok count for nothing"""
    k = K.astype(np.float32)[R:-R, R:-R]; f = lambda a: cv2.matchTemplate(a.astype(np.float32), k, cv2.TM_CCORR); return f(np.where(ok, m - base, 0)) / np.maximum(f(ok), 1)
def alone(a):
    x, d = a; z = np.load(f"{d}/{x['f']}"); K = z['K']; sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); n = (sd > 0) & (sd <= 14); e = np.zeros(K.shape, bool); e[R:-R, R:-R] = True; return float(z['free'][n].mean()) >= .7 and (K & e).sum() > .9 * K.sum()
def one(a):
    x, d, q, g = a; cv2.setNumThreads(1); z = np.load(f"{d}/{x['f']}"); K, M, st = z['K'], z['M'], z['st']; ok = z['free'] | K; f = lambda X, s: np.tensordot(q, (X.astype(np.float32) - np.float32(s[0])) / np.float32(s[1]), 1).astype(np.float32); real, host = f(z['V'], st[0]), f(z['B'], st[1]); e = f(L.crop(z['B'], M, z['D'] / 128.), st[1]) - host; r = np.random.default_rng([1620, x['id']]); o = {}
    for k in KINDS:
        if k == 'REAL': m, b = real, real[z['N']].mean()
        else:
            p = np.zeros_like(e) if k == 'BLANK' else e
            if k.startswith('BROAD'): p = cv2.GaussianBlur(e, (0, 0), float(k[5:]))
            if k.startswith('BESIDE'): t = r.normal(0, float(k[6:]), 2); p = cv2.warpAffine(e, np.float32([[1, 0, t[1]], [0, 1, t[0]]]), e.shape[::-1])
            m = host + g[k] * p; b = host[z['Nh']].mean()
        o[k] = cmap(m, K, ok, b)
    return o
def main():
    d, out = sys.argv[1:3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 3200; J = json.load(open(f'{d}/LETTERS.json'))['letters']; h = F.halves(J); J = [x for x in J if h[x['place']] == 0]; J = [J[i] for i in np.random.default_rng(3).permutation(len(J))[:n]]; q = F.Q1.lean(np.load(f'{d}/unit.npy'))[0].astype(np.float32); O = {}
    with get_context('spawn').Pool(5) as P:
        ok = P.map(alone, [(x, d) for x in J], chunksize=16); print(f'{sum(ok)} of {len(J)} letters stand free'); J = [x for x, y in zip(J, ok) if y]
        for s in F.SC:
            S = [x for x in J if x['sc'] == s]; g = {k: 1. for k in KINDS}; c0 = lambda T, k: np.mean([t[k][R, R] for t in T]); pl = np.array([x['place'] for x in S]); u = np.unique(pl)
            T = P.map(one, [(x, d, q, g) for x in S], chunksize=8); real = c0(T, 'REAL'); blank = c0(T, 'BLANK'); ring = lambda t, k, a, b: t[k][(rad >= a) & (rad < b)].mean()
            g = {k: float(max(real - blank, .02) / max(c0(T, k) - blank, 1e-3)) if k not in ('REAL', 'BLANK') else 1. for k in KINDS}; T = P.map(one, [(x, d, q, g) for x in S], chunksize=8); rr = np.random.default_rng(4); idx = [np.concatenate([np.flatnonzero(pl == p) for p in u[rr.integers(len(u), size=len(u))]]) for _ in range(400)]; ci = lambda v: [float(v.mean()), *map(float, np.percentile([v[i].mean() for i in idx], [2.5, 97.5]))]
            print(f'\n{s}: {len(S)} letters, {len(u)} places. Paint scaled by', {k: round(v, 2) for k, v in g.items() if v != 1}); print('  mean contrast with the outline moved by ' + ' | '.join(f'{a:g}-{b:g}' for a, b in zip(BI[:-1], BI[1:])) + ' px;  best minus unmoved;  distance of the best, px;  contrast at 0: spread between letters')
            for k in KINDS: M_ = np.array([[ring(t, k, a, b) for a, b in zip(BI[:-1], BI[1:])] for t in T]); best = np.array([t[k].max() - t[k][R, R] for t in T]); far = np.array([rad.ravel()[t[k].argmax()] for t in T]); z0 = np.array([t[k][R, R] for t in T]); O[f'{s} {k}'] = dict(by_distance=M_.mean(0).tolist(), best=ci(best), far=ci(far), at0=ci(z0), sd0=float(z0.std())); f = lambda v: f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'; print(f'  {k:8s}', M_.mean(0).round(3).tolist(), ' best', f(ci(best)), ' far', f(ci(far)), f' sd0 {z0.std():.3f}', flush=True)
    json.dump(O, open(out, 'w'))
if __name__ == '__main__': main()
