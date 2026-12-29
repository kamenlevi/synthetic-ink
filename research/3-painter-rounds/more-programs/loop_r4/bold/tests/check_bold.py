"""check_bold.py SIDE NID NT0: ONE build. (a) OFF = parent: bold/dv.py with version 2's dials against version 2's own dv.py 62777a9f, every logged array, painted px included. (b) each candidate keeps the parent's spots, outlines and strengths; what changes and where. (c) T0's brightness number through the driver's own crop code, and PAINT_PRESENT.md's number. (d) seconds a pair. SPENT draws k 100000.. only; no reader, no real letter."""
import sys, os, csv, json, time, hashlib, importlib.util as iu; s, NI, NT = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np, cv2
md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); f0 = f'{T}/dv_parent_62777a9f.py'; md(f0) == '62777a9fae4e494b0488f9934cafae56' or sys.exit('parent md5'); sp = iu.spec_from_file_location('dvp', f0); v2 = iu.module_from_spec(sp); sp.loader.exec_module(v2); N = DM.dv; os.path.dirname(os.path.abspath(N.__file__)) == H or sys.exit('wrong dv.py'); print('dv.py', md(N.__file__))
P = DM.Painter(s, f'{H}/dials/DIALS_{s}_r4parentb.json'); dl = lambda n: json.load(open(f'{H}/dials/DIALS_{s}_{n}.json'))['dials']; PF = f'LABS/first_painters/code/proxy4/next/DIALS_{s}_c2off.json'; md(PF) == dict(A='b469c5abc7c577083c1fed5d83afa273', B='0f1fcec316c68ca871155a6fbaf182a6')[s] or sys.exit('parent dials md5')
def run(M, d, n): M.install(P.pool, P.ink, P.px, P.X15, dict(M.OFF, **{q: v for q, v in d.items() if q in M.OFF})); t = time.time(); o = [P.pair(k, j) for k in range(100000, 100000 + n) for j in (0, 1)]; return o, (time.time() - t) / len(o)
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
    return np.array_equal(np.asarray(x), np.asarray(y)) if not (x is None or y is None) else x is y
A, _ = run(v2, json.load(open(PF))['dials'], NI); B, tb = run(N, dl('r4parentb'), NI); q = sum(eq(x, y) for x, y in zip(A, B)); print(f'{s} (a) IDENTITY, off = version 2 dv.py 62777a9f: {q} of {len(A)} pairs equal in all {len(A[0])} fields:', 'PASS' if q == len(A) else 'FAIL', f'| parent {tb:.3f} s a pair', flush=True); f = lambda v: np.asarray(v).astype(float)
def present(E):
    r = []
    for e in E:
        for K, u, o, sf in ((e['Ka'], e['ua'], e['ub'], e['s']), (e['Kb'], e['ub'], e['ua'], e['sb'])): K = np.asarray(K, bool); z = [q for q in range(int(sf) - 1, int(sf) + 3) if 0 <= q < 17]; r.append(np.abs(f(u)[z][:, K] - f(o)[z][:, K]).mean() if sf >= 0 else 0.)
    r = np.array(r); return f'paint-present {r.mean():.2f} grey (bar 2.0), {100 * (r >= .5).mean():.0f} % of {len(r)} letters at .5 or more (bar 90): {"PASS" if r.mean() >= 2 and (r >= .5).mean() >= .9 else "FAIL"}'
def texture(E):
    c = []; g = []
    for e in E:
        K, z = np.asarray(e['Ka'], bool), int(e['s']) + 1
        if not 1 <= z < 17 or e['s'] < 0: continue
        b, u = f(e['B'])[z], f(e['ua'])[z]; h = lambda x: (x - cv2.GaussianBlur(x, (0, 0), 4.0))[K]; d = f(e['Ea'])[z][K]; c.append(np.corrcoef(d, h(b))[0, 1] if d.std() else 0); g.append(h(u).std() / max(h(b).std(), 1e-6))
    return f'at s+1: painted change against the host\'s fine structure r {np.mean(c):+.2f}; fine contrast in the letter, painted / bare {np.mean(g):.3f}'
prof = lambda E: np.mean([f(u)[:, np.asarray(K, bool)].mean(1) - f(o)[:, np.asarray(K, bool)].mean(1) for e in E for K, u, o in ((e['Ka'], e['ua'], e['ub']), (e['Kb'], e['ub'], e['ua']))], 0)
def edges(E):
    c = lambda x, K, i: np.corrcoef(f(x)[i][K], f(x)[i + 1][K])[0, 1]; R = [[[c(x, np.asarray(K, bool), i) for i in (0, 1, 7, 14, 15)] for x in (e['B'], u, o)] for e in E for K, u, o in ((e['Ka'], e['ua'], e['ub']), (e['Kb'], e['ub'], e['ua']))]; m = np.nanmean(np.array(R), 0).round(2).tolist(); return f'neighbouring layers alike, r at 0-1, 1-2, 7-8, 14-15, 15-16: bare {m[0]}, ink {m[1]}, blank {m[2]}'
g = lambda e: (str(e['w']), tuple(e['tyx']), hashlib.md5(np.asarray(e['Ka']).tobytes() + np.asarray(e['Kb']).tobytes()).hexdigest(), float(e['dv']['ka'])); print(f'{s} parent:', texture(B), '|', present(B), '|', edges(B))
for n in ('r4fibre', 'r4sink'):
    C, tc = run(N, dl(n), NI); same = sum(g(x) == g(y) for x, y in zip(B, C)); out = max(float(np.abs(f(e[u]) - f(e['B']))[:, ~(np.asarray(e['Sa'], bool) | np.asarray(e['Sb'], bool))].max()) for e in C for u in ('ua', 'ub')); print(f'{s} (b) {n}: parent\'s spots, outlines, strengths in {same} of {len(B)} pairs; largest change outside the letters\' reach {out:.0f}; total change over K, sum of layers, {prof(C).sum():.1f} grey (parent {prof(B).sum():.1f}); by layer 2..15', prof(C)[2:16].round(1).tolist(), '|', texture(C), '|', present(C), '|', edges(C), f'| {tc:.3f} s a pair', flush=True)
CL = 'LABS/diverse_v3/v4/r1/code'; md(CL + '/crops_loop.py').startswith('9a8d64a3') or sys.exit('crops_loop md5'); sys.path.insert(0, CL); import crops_loop as Q; half = {v: k for k, v in Q.SIDE.items()}[s]
def again(s_, fl): P.Don = dict(N.OFF, **json.load(open(fl))['dials']); return P
DM.Painter = again
for n in ('r4parentb', 'r4fibre', 'r4sink'):
    o = f'{H}/out/T0PRE_{n}_{s}.npz'; os.path.exists(o) and os.remove(o); Q.paint(half, 'LOOP', f'{H}/VERSION_{n}.json', 100000, 100000 + NT, o); z = np.load(o, allow_pickle=False); X, K, W = z['X'], z['K'], z['bare']; d = np.array([X[i][:, K[i]].mean() - X[i][:, W[i]].mean() for i in range(len(X)) if W[i].sum() > 50]); t = d.mean() / (d.std(ddof=1) / len(d) ** .5); print(f'{s} (c) T0 brightness, {n}: {len(d)} crops, {d.mean():+.2f} grey, {t:.1f} standard errors:', 'above 3' if t > 3 else 'BELOW 3', flush=True)
print(f'{s} DONE')
