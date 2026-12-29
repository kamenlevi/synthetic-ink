"""fit_v2.py CHAIN STEPS: AMEND_V2.md: wear settings fitted to today's STOCK donors (DONORS_A 2680d537), both sides in the painter's size classes. Donors only. Writes out/V2_CHAIN<k>.json. fit_v2.py pick: the chains' best on eight new pages -> WEAR_V2.json"""
import sys, os, json, glob, hashlib, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gen, stats; cv2.setNumThreads(1)
B = 'LABS/'; SP = json.load(open(f'{B}/diverse_v3/v7/dials/DIALS_A_v7new.json'))['dials']['SP']; sh = np.array(SP['share'])
def cw(T): b = np.digitize(T[:, 0], SP['edges']) - 1; c = np.bincount(b[(b >= 0) & (b < len(sh))], minlength=len(sh)); return np.where((b >= 0) & (b < len(sh)), sh[b.clip(0, len(sh) - 1)] / np.maximum(c[b.clip(0, len(sh) - 1)], 1), 0), int((c == 0).sum())
def ms(T, w): m = (w[:, None] * T).sum(0) / w.sum(); return m, np.sqrt((w[:, None] * (T - m) ** 2).sum(0) / w.sum())
def target():
    d = np.load(f'{B}/diverse_v3/v5/out/DONORS_A.npz'); I = d['I']; _, u = np.unique(I[:, 2], return_index=True); u = u[np.isin(I[u, 3], json.load(open('STOCK47_INDEX.json')))]; L = [stats.centre_piece(d['lab'][i] == 1, I[i, 9]) for i in u]; ok = [k for k in L if not (k[[0, -1]].any() or k[:, [0, -1]].any()) and max(np.ptp(np.flatnonzero(k.any(0))), np.ptp(np.flatnonzero(k.any(1)))) < 138]
    T = np.array([stats.measures(k) for k in ok]); print('fit letters', len(T), 'from', len(np.unique(I[u, 3])), 'windows, empty classes', cw(T)[1]); return ms(T, cw(T)[0])
mu, sd = target()
def score(W, seed, n):
    T = []
    for p in range(n):
        r = np.random.default_rng([17, seed, p]); M, ID, nm, S = gen.page(r, size=1536); lab, _, me, _, c = gen.pieces(gen.wear(M, r, W)); T += stats.table(np.array(lab), [m[3] for m in me]).tolist() if lab else []
    if len(T) < 60: return 99., len(T), None
    T = np.array(T); w, empty = cw(T); m, s = ms(T, w); g, q = (m - mu) / sd, np.log(np.maximum(s, 1e-6) / sd); return float((g ** 2).sum() + (np.clip(q, -1.5, 1.5) ** 2).sum() + .2 * empty), len(T), (g, q)
if sys.argv[1] == 'pick':
    C = [json.load(open(f)) for f in sorted(glob.glob('out/V2_CHAIN*.json'))]; R = [(score(c['W'], 900, 8), c['W']) for c in C]; R.sort(key=lambda t: t[0][0]); (s, n, g), W = R[0]; print('all', [round(r[0][0], 3) for r in R], 'best', round(s, 3), n, W); print('gap   ', dict(zip(stats.NAMES, g[0].round(2).tolist()))); print('spread', dict(zip(stats.NAMES, np.exp(g[1]).round(2).tolist()))); json.dump(W, open('WEAR_V2.json', 'x')); print(hashlib.md5(open('WEAR_V2.json', 'rb').read()).hexdigest()); sys.exit()
k, N = int(sys.argv[1]), int(sys.argv[2]); LIM = dict(amp=(.4, 3), ell=(12, 80), sig=(3, 20), tau=(.05, .9), rough=(0, .6), rl=(5, 60)); R = np.random.default_rng([31, k]); P0 = json.load(open('WEAR_FROZEN.json')); best = score(P0, 50 + k, 4)[0]; print('start', round(best, 3), flush=True)
for i in range(N):
    f = .3 if i < N * .6 else .12; W = {a: float(np.clip(v * np.exp(R.normal(0, f)), *LIM[a])) for a, v in P0.items()}; s, n, _ = score(W, 50 + k, 4); print(i, round(s, 3), n, flush=True)
    if s < best: best, P0 = s, W
json.dump(dict(score=best, W=P0), open(f'out/V2_CHAIN{k}.json', 'x'))
