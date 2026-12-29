"""stub.py: the whole pair draw on a small made-up Paris 4 pool (noise papyrus, 60 donors' outlines from the public pack) with the REAL 0211 host windows. Peak memory 2.2 GB (measured afterwards; my first runs of it did not go through the gate, which was wrong): run it behind mem_gate. It finds crashes and rule breaks; it does not replace identity_r3.py (OFF = parent on the full painter)."""
import sys, os, json, time, types, numpy as np
F = 'LABS/first_painters/'; os.environ['LE_DIALS'] = f'{F}/data/teach/dials'
exec(open('LABS/loop_r3/tests/feas.py').read().split("def shape(c)")[0].replace("sys.path.insert(0, f'{H}/loop_r2')", "sys.path.insert(0, f'{H}/loop_r3')"))
sys.path.insert(1, 'LABS/first_painters/code/proxy4/next'); a_ = sys.argv; sys.argv = a_[:1]; import train3arms15 as X; sys.argv = a_; X.MODE = 'FE3'; import dv; assert dv.__file__.endswith('loop_r3/dv.py'), dv.__file__
def allow(t, pap): return (t <= 64) & (cv2.distanceTransform((t < 64).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) >= 8) & pap
px = types.SimpleNamespace(TR=128, NL=17, HW=1024, allow_of=allow); g_ = np.random.default_rng(0); prof = np.array([.52, .64, .76, .87, .96, .97, .94, .81, .60, .37, .16, .05, .02, .05, .15, .24, .31]) * 60 + 90
V = np.stack([np.clip(cv2.GaussianBlur(g_.normal(0, 60, (1024, 1024)).astype(np.float32), (0, 0), 2) + p, 1, 255) for p in prof]).astype(np.uint8); lab = np.zeros((1024, 1024), np.uint8)
it = [int(v) for v in g_.permutation(np.flatnonzero(ok_))[:400]]; n = len(it); I2 = np.zeros((n, 10), int); I2[:, 2] = ids[it]; I2[:, 7:9] = g_.integers(0, 860, (n, 2)); K_ = L[it]; M_ = np.stack([cv2.dilate(k, np.ones((9, 9), np.uint8)) for k in K_]); lb_ = np.where(K_ == 1, 1, 0).astype(np.uint8)
ink = types.SimpleNamespace(I=I2, w=['PW0'] * n, lab=lb_, M=np.stack([np.packbits(m) for m in M_]), sc=np.array(['a'] * n), iqr={'PW0': 40.})
def use(r, mix, cm): i = int(r.integers(n)); m = M_[i].astype(bool); return i, np.full((17, m.sum()), float(r.normal(.76, .64)) * X.KREF_H / X.F_FE3 / 17), 0, 0
ink.use = use
class Pool: pass
def pool(): p = Pool(); p.v, p.lab, p.w, p.ix, p.st, p.ink_, p.reach = [V], [lab], ['PW0'], {'PW0': 0}, np.array([[120., 40.]], np.float32), ink, 40; p.neigh = lambda *a: None; return p
def run(n_, d, N_=40):
    p = pool(); inf = dv.install(p, ink, px, X, dict(dv.OFF, **d)); X.LOG = []; t0 = time.time(); R = [p.duo(np.random.default_rng([9, k])) for k in range(N_)]; E = X.LOG; X.LOG = None; q = dict(paint_on_zeroed=0, label_on_zeroed=0, letters_unpainted=0, letter_px_outside_bare=0); W = {}
    for r, e in zip(R, E):
        b = np.asarray(e['B']).astype(int); z = (b == 0).all(0); W[str(e['w'])] = W.get(str(e['w']), 0) + 1
        for K, u in ((e['Ka'], e['ua']), (e['Kb'], e['ub'])): D = np.asarray(u).astype(int) - b; q['paint_on_zeroed'] += int((D[:, z] != 0).sum()); q['letters_unpainted'] += not D.any(); q['letter_px_outside_bare'] += int((np.asarray(e['box'])[np.asarray(K, bool)] != 0).sum())
        g = np.asarray(r[4]); zc = (np.abs(g - g.min()) < 1e-6).all(0) if z.any() else np.zeros(g.shape[1:], bool); q['label_on_zeroed'] += int(((r[2] != 255) & zc).sum() + ((r[3] != 255) & zc).sum())
    print(n_, q, W, f'{(time.time() - t0) / N_:.2f} s a pair', inf.get('host_windows_0211', ''), flush=True); return R, E
def eq(a, b): return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a[:5], b[:5]))
dl = lambda m: json.load(open(f'LABS/loop_r3/dials/DIALS_A_{m}.json'))['dials']
run('parent', dl('r3parent')); H0, _ = run('r3host', dl('r3host')); H1, _ = run('r3bare', dl('r3bare')); run('r3wide', dl('r3wide')); H2, _ = run('r3deep', dl('r3deep'), 10); H3, _ = run('r3sign', dl('r3sign'), 10); run('Pm -.5', dict(dl('r3host'), Pm=-.5), 15)
print('r3deep = r3host', all(eq(a, b) for a, b in zip(H0, H2)), '| r3sign = r3host', all(eq(a, b) for a, b in zip(H0, H3)), '| r3bare pictures = r3host', all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) for a, b in zip(H0, H1)), '| r3bare letter labels kept', all(np.array_equal(a[j][a[j] != 255], b[j][a[j] != 255]) for a, b in zip(H0, H1) for j in (2, 3)))
print('blank share of a crop: r3host', round(float(np.mean([(r[2] == 0).mean() for r in H0])), 4), 'r3bare', round(float(np.mean([(r[2] == 0).mean() for r in H1])), 4))
for m, d in (('Pm 1 on Paris 4 hosts', dict(dl('r3parent'), Pm=-.5)), ):
    try: dv.install(pool(), ink, px, X, dict(dv.OFF, **d)); print('GUARD MISSING', m)
    except AssertionError as e: print('guard holds:', e)
