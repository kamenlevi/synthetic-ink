"""POST HOC (after OUTLINE_PARTS fd71668a): which painter step lowers solidity? Each step alone on the stored donor outlines of the 1 200 saved views and on the real letters. A turn cannot change true convexity, so whatever the turn alone does is the pixel statistic's error.
"""
import sys, json; sys.path.insert(0, 'LABS/inkphys/unit0421'); import outline_unit as O, numpy as np, cv2
def fine(K):
    k = cv2.GaussianBlur(np.pad(K, 6).astype(np.float32), (0, 0), .7); k = cv2.resize(k, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC) >= .5; return O.sol_corner(O.dv.own_comp(k))
def step(A, s, th, d):
    P = np.zeros((160, 160), bool); h, w = A.shape; y, x = (160 - h) // 2, (160 - w) // 2; P[y:y + h, x:x + w] = A; o = O.dv.transform(P, np.zeros((160, 160), bool), s, th, d); return None if o is None else O.dv.own_comp(o[0])
V = [v for v in json.load(open(O.VIEWS))['views'] if v['arm'] == 'D']; U, _ = O.stored(); U = [(u, v['tr']) for u, v in zip(U, V) if max(u['P'].shape) - 1 <= 88]; len(U) == 1078 or sys.exit('set'); g = np.array([u['host'] for u, _ in U]); R, gr = O.load('real'); r = np.random.default_rng(13); tr = [U[i][1] for i in r.integers(0, len(U), len(R))]; out = {}
box = lambda A: A[np.ix_(A.any(1), A.any(0))]
for nm, S, G, T in (('donor outlines', [box(u['A']) for u, _ in U], g, [t for _, t in U]), ('real letters', [box(k) for k in R], gr, tr)):
    for st, f in (('turn 90 (must be 0)', lambda t: (1., 90., 0.)), ('turn only', lambda t: (1., t[1], 0.)), ('scale only', lambda t: (t[0], 0., 0.)), ('stroke only', lambda t: (1., 0., t[2])), ('all', lambda t: tuple(t))):
        Q = [step(A, *f(t)) for A, t in zip(S, T)]; ok = np.array([q is not None and q.sum() >= 50 for q in Q]); o = {}
        for mn, m in (('filed', O.sol), ('fine', fine)): x = np.array([m(q) - m(A) for q, A, y in zip(Q, S, ok) if y]); o[mn] = O.gap(np.zeros(len(x)), G[ok], x, G[ok], n=400)
        out[f'{nm} | {st}'] = o; print(f'{nm:15s} {st:20s} n {ok.sum()} | filed {o["filed"]["gap"]:+.4f} [{o["filed"]["lo"]:+.4f}, {o["filed"]["hi"]:+.4f}] | fine {o["fine"]["gap"]:+.4f} [{o["fine"]["lo"]:+.4f}, {o["fine"]["hi"]:+.4f}]', flush=True)
P, gp = O.load('v2'); a = np.array([fine(k) for k in R])
for nm, K, G in (('crops v2 - real', P, gp), ('views P - real', [u['P'] for u, _ in U], g), ('POOL C - real', [u['C'] for u, _ in U], g)): q = O.gap(a, gr, [fine(k) for k in K], G); out['fine ' + nm] = q; print(f'fine {nm:16s} {q["gap"]:+.4f} [{q["lo"]:+.4f}, {q["hi"]:+.4f}] z {q["z"]:+.1f}', flush=True)
x = np.array([fine(u['A']) - fine(u['C']) for u, _ in U]); q = O.gap(np.zeros(len(x)), g, x, g); out['fine UNIT A - C'] = q; print(f'fine UNIT A - C       {q["gap"]:+.4f} [{q["lo"]:+.4f}, {q["hi"]:+.4f}]'); json.dump(out, open(O.HERE + '/out/POSTHOC_STEPS.json', 'w'), indent=1, default=float); print(O.md5f(O.HERE + '/out/POSTHOC_STEPS.json'))
