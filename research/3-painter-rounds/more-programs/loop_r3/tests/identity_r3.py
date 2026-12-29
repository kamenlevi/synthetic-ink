"""identity_r3.py SIDE: one build, painters installed in turn, SPENT draws k 100000-100029, pairs 0 and 1. No real letter is opened, no reader runs, no paint is kept.
(a) OFF: loop_r3/dv.py with the parent's dials = version 2's own dv.py 62777a9f, bitwise (every logged array and the four crops the trainer gets). (b) r3deep and r3sign at their off value = r3host, bitwise.
(c) r3host / r3bare / r3wide: no paint on zeroed px, no label on zeroed px, no letter labelled without paint except by rounding, hosts used, letter sizes, speed. (d) side A only: what a weak or dark strength would do (counts for the design, not candidates)."""
import sys, os, json, time, hashlib, importlib.util as iu; s = sys.argv[1]; T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np, cv2
f0 = f'{T}/dv_parent_62777a9f.py'; hashlib.md5(open(f0, 'rb').read()).hexdigest() == '62777a9fae4e494b0488f9934cafae56' or sys.exit('parent dv md5'); sp = iu.spec_from_file_location('dvp', f0); v2 = iu.module_from_spec(sp); sp.loader.exec_module(v2); N = DM.dv; os.path.dirname(os.path.abspath(N.__file__)) == H or sys.exit('wrong dv.py')
dl = lambda n: json.load(open(f'{H}/dials/DIALS_{s}_{n}.json'))['dials']; P = DM.Painter(s, f'{H}/dials/DIALS_{s}_r3parent.json'); KS = range(100000, 100030); K2 = range(100000, 100020)          # K2: the 0211 arms, about .4 s a pair
def run(M, d, ks=KS):
    M.install(P.pool, P.ink, P.px, P.X15, dict(M.OFF, **{q: v for q, v in d.items() if q in M.OFF})); o = []; t = time.time()
    for k in ks:
        for j in (0, 1):
            P.X15.LOG = []; r = P.pool.duo(np.random.default_rng([P.sm, 8686, k, j])); e = P.X15.LOG[0]; P.X15.LOG = None; e['ret'] = r; o.append(e)
    print(f'   {len(o)} pairs, {(time.time() - t) / len(o):.2f} s a pair', flush=True); return o
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
    return np.array_equal(np.asarray(x), np.asarray(y)) if not (x is None or y is None) else x is y
PF = f'LABS/first_painters/code/proxy4/next/DIALS_{s}_c2off.json'; A = run(v2, json.load(open(PF))['dials']); B = run(N, dl('r3parent')); same = sum(eq(x, y) for x, y in zip(A, B))
print(f'{s} (a) IDENTITY: loop_r3 dv.py with everything off = version 2 dv.py 62777a9f in {same} of {len(A)} pairs, crops and labels included:', 'PASS' if same == len(A) else 'FAIL', flush=True)
def look(n, E):
    q = dict(paint_on_zeroed=0, label_on_zeroed=0, no_px_changed=0, under_1_grey=0, letters=0); W = {}; ar = []; kk = []; lb = []; dep = []; wd = []; rise = []
    for e in E:
        b = np.asarray(e['B']).astype(int); z = (b == 0).all(0); W[str(e['w'])] = W.get(str(e['w']), 0) + 1; r = e['ret']; g = np.asarray(r[4]); zc = (g == g.min()).all(0) if z.any() else np.zeros(g.shape[1:], bool); lb.append(np.mean(np.asarray(r[2]) == 0))
        for K, u, sf, k in ((e['Ka'], e['ua'], e['s'], e['dv']['ka']), (e['Kb'], e['ub'], e['sb'], e['dv']['kb'])):
            K = np.asarray(K, bool); D = np.asarray(u).astype(int) - b; q['letters'] += 1; q['paint_on_zeroed'] += int((D[:, z] != 0).any()); q['no_px_changed'] += not D.any(); m = np.abs(D[:, K].mean(1)).max(); q['under_1_grey'] += bool(m < 1); ar.append(K.sum()); kk.append(k); dep.append(sf); rise.append(D[:, K].mean(1))
            c, _ = cv2.findContours(np.pad(K.astype(np.uint8), 1), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); wd.append(2 * K.sum() / max(sum(cv2.arcLength(x, True) for x in c), 1))
        q['label_on_zeroed'] += int(((np.asarray(r[2]) != 255) & zc).any()) + int(((np.asarray(r[3]) != 255) & zc).any())
    print(f'{s} (c) {n}: {q}; hosts {W if len(W) < 9 else str(len(W)) + " windows"}; strength mean {np.mean(kk):.2f} sd {np.std(kk):.2f}; letter area median {np.median(ar):.0f}, width median {np.median(wd):.1f}; surface layer mean {np.mean(dep):.2f}; mean grey change by layer 6..13 {np.mean(rise, 0)[6:14].round(2).tolist()}; share of the crop labelled blank {np.mean(lb):.3f}', flush=True)
look('r3parent', B); HO = run(N, dl('r3host'), K2); look('r3host', HO)
for n in ('r3deep', 'r3sign') if s == 'A' else (): Q = run(N, dl(n), range(100000, 100005)); same = sum(eq(x, y) for x, y in zip(HO, Q)); print(f'{s} (b) {n} at its off value = r3host in {same} of {len(Q)} pairs:', 'PASS' if same == len(Q) else 'FAIL', flush=True)
Q = run(N, dl('r3bare'), K2); same = sum(eq({k: v for k, v in x.items() if k != 'ret'}, {k: v for k, v in y.items() if k != 'ret'}) and eq(x['ret'][:2], y['ret'][:2]) and all(np.array_equal(p[p != 255], q[p != 255]) for p, q in zip(x['ret'][2:4], y['ret'][2:4])) for x, y in zip(HO, Q)); print(f'{s} (c) r3bare: pictures and letter labels as r3host in {same} of {len(Q)} pairs, only extra blank labels:', 'PASS' if same == len(Q) else 'FAIL', flush=True); look('r3bare', Q)
Q = run(N, dl('r3wide'), K2); look('r3wide', Q)
if s == 'A':
    for tag, d in (('design only: Pm -0.1', dict(Pm=-.1)), ('design only: Pm -0.5', dict(Pm=-.5)), ('design only: Pm 0, Pw .5', dict(Pm=0., Pw=.5)), ('design only: Js 2', dict(Js=2))): look(tag, run(N, dict(dl('r3host'), **d), range(100000, 100010)))
print(f'{s} DONE', flush=True)
