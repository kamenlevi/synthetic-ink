"""identity_r4.py SIDE N: ONE build, painters installed in turn on SPENT draws k 100000.. ; nothing is graded, no reader is run.
(a) loop_r4/dv.py with version 2's dials = version 2's own dv.py 62777a9f, every array of the logged pair (painted px included). (b) each candidate runs; soak / film / faint keep the parent's spots, outlines and raw strengths; the ladder's three share every spot, outline and 'blank' px.
(c) ladder checks: donors on even places of the own half only; px outside both supports untouched; r4prof's layer means over K = r4real's; the blank letter's px equal in both kinds of view. (d) counts: letters without visible paint, depth profile, time a pair."""
import sys, os, csv, json, time, hashlib, importlib.util as iu; s = sys.argv[1]; N_ = int(sys.argv[2]); T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np
f0 = f'{T}/dv_parent_62777a9f.py'; hashlib.md5(open(f0, 'rb').read()).hexdigest() == '62777a9fae4e494b0488f9934cafae56' or sys.exit('parent dv md5'); sp = iu.spec_from_file_location('dvp', f0); v2 = iu.module_from_spec(sp); sp.loader.exec_module(v2); N = DM.dv; os.path.dirname(os.path.abspath(N.__file__)) == H or sys.exit('wrong dv.py')
pl = {r['win']: r for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; even = lambda w: int(hashlib.md5((pl[w]['place'] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
dl = lambda n: json.load(open(f'{H}/dials/DIALS_{s}_{n}.json'))['dials']; P = DM.Painter(s, f'{H}/dials/DIALS_{s}_r4parent.json')
import copy; _D, _M = N.Donors, {}
def memo(pool, spec, MIN):
    """test only: the donor list is found once and reused (Donors.__init__ keeps spec['ink'] and never uses it to choose; its random draws are seeded by the donor); the driver finds it anew each time"""
    k = (id(pool), MIN, hashlib.md5(json.dumps(spec['letters']).encode()).hexdigest()); spec['ink'] in ('sham', 'prof', 'real') or sys.exit('ink'); _M.setdefault(k, None); _M[k] = _M[k] or _D(pool, spec, MIN); o = copy.copy(_M[k]); o.ink = spec['ink']; return o
N.Donors = memo
def run(M, d):
    t = time.time(); I = M.install(P.pool, P.ink, P.px, P.X15, dict(M.OFF, **{q: v for q, v in d.items() if q in M.OFF})); t1 = time.time(); o = [P.pair(k, j) for k in range(100000, 100000 + N_) for j in (0, 1)]; print(f'   install {t1 - t:.0f} s, {(time.time() - t1) / len(o):.3f} s a pair; RSS {DM.rss():.1f} GB', I.get('Rp', ''), flush=True); return o
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
    return np.array_equal(np.asarray(x), np.asarray(y)) if not (x is None or y is None) else x is y
PF = f'LABS/first_painters/code/proxy4/next/DIALS_{s}_c2off.json'; hashlib.md5(open(PF, 'rb').read()).hexdigest() == dict(A='b469c5abc7c577083c1fed5d83afa273', B='0f1fcec316c68ca871155a6fbaf182a6')[s] or sys.exit('parent dials md5')
A = run(v2, json.load(open(PF))['dials']); B = run(N, dl('r4parent')); same = sum(eq(x, y) for x, y in zip(A, B)); print(f'{s} (a) IDENTITY: loop_r4 dv.py + version 2 dials = version 2 dv.py 62777a9f in {same} of {len(A)} pairs, {len(A[0])} fields:', 'PASS' if same == len(A) else 'FAIL', flush=True)
def count(n, E):
    r = []; pr = []
    for e in E:
        b0 = np.asarray(e['B']).astype(float); real = 'donor' in e['dv']
        for K, u, o, sf, kk, p in ((e['Ka'], e['ua'], e['ub'], e['s'], e['dv']['ka'], e['dv']['pa']), (e['Kb'], e['ub'], e['ua'], e['sb'], e['dv']['kb'], e['dv']['pb'])):
            K = np.asarray(K, bool); u = np.asarray(u).astype(float); b = np.asarray(o).astype(float); g = u[:, K].mean(1) - b[:, K].mean(1); r.append(((kk * p.get('ks', 1.)) if not real else np.nan, not (u[:, K] != b[:, K]).any(), np.abs(g).max() < 1, sf)); pr.append(np.log(np.maximum(u[:, K].mean(1), 1e-6) / np.maximum(b[:, K].mean(1), 1e-6)))
    k, em, wk, sf = (np.array(v, float) for v in zip(*r)); m = np.mean(pr, 0); print(f'{s} (d) {n}: {len(k)} letters; strength mean {np.nanmean(k):.2f} sd {np.nanstd(k):.2f}, below half the mean letter {np.nanmean(k < .5):.2f}, below 0 {int((k < 0).sum())}; no px changed {int(em.sum())}; every layer changes by < 1 grey level {int(wk.sum())}; ink view minus blank view, log, layers 2..15', m[2:16].round(3).tolist(), f'sum {m.sum():.3f} centre {float((m * np.arange(17)).sum() / m.sum()):.2f}', flush=True)
count('r4parent', B); g = lambda e: (str(e['w']), tuple(e['tyx']), hashlib.md5(np.asarray(e['Ka']).tobytes() + np.asarray(e['Kb']).tobytes()).hexdigest(), float(e['dv']['ka']))
for n in ('r4soak',):
    C = run(N, dl(n)); q = sum(g(x) == g(y) for x, y in zip(B, C)); d = sum(not np.array_equal(x['ua'], y['ua']) for x, y in zip(B, C)); print(f'{s} (b) {n}: spot, outlines and raw strength as the parent in {q} of {len(B)} pairs, paint differs in {d}', 'RUNS' if d else 'CHECK', flush=True); count(n, C)
L = {n: run(N, dl(n)) for n in ('r4sham', 'r4prof', 'r4real')}; ok = lambda x: 'ok' if x else 'CHECK'
S_, Q_, R_ = (L[n] for n in ('r4sham', 'r4prof', 'r4real')); print(f'{s} (b) ladder: spot, outlines, donors the same in all three:', ok(all(g(x) == g(y) == g(z) and eq(x['dv']['donor'], y['dv']['donor']) and eq(x['dv']['donor'], z['dv']['donor']) for x, y, z in zip(S_, Q_, R_))))
dw = {P.pool.w[d[0]] for e in R_ for d in e['dv']['donor']}; h = {'A': 'P4B', 'B': 'P4A'}[s]; print(f'{s} (c) donor windows used {len(dw)}: half {h} and even place only:', ok(all(pl[w]['half'] == h and even(w) for w in dw)))
m0 = m1 = m2 = 0.; far = True; gp = []
for x, y, z in zip(S_, Q_, R_):
    sup = np.asarray(P.X15.supp(z['Ka'])) | np.asarray(P.X15.supp(z['Kb'])); far &= all(np.array_equal(np.asarray(u)[:, ~sup], np.asarray(e['B'])[:, ~sup]) for e in (x, y, z) for u in (e['ua'], e['ub']))
    for K, u in ((np.asarray(z['Ka'], bool), 'ua'), (np.asarray(z['Kb'], bool), 'ub')):
        gp.append(float(np.abs(np.asarray(y[u]).astype(float)[:, K].mean(1) - np.asarray(z[u]).astype(float)[:, K].mean(1)).mean())); m0 = max(m0, float(np.abs(np.asarray(y[u]).astype(float)[:, K].mean(1) - np.asarray(z[u]).astype(float)[:, K].mean(1)).max())); v = 'ub' if u == 'ua' else 'ua'; m1 = max(m1, float(np.abs(np.asarray(x[v]).astype(float)[:, K] - np.asarray(z[v]).astype(float)[:, K]).max())); m2 = max(m2, float(np.abs(np.asarray(x[v]).astype(float)[:, K] - np.asarray(y[v]).astype(float)[:, K]).max()))
print(f'{s} (c) nothing changed outside both supports: {ok(far)}; layer means over K, r4prof minus r4real, mean gap {np.mean(gp):.3f}, largest {m0:.2f} grey levels; blank letter px, largest gap sham-real {m1:.0f}, sham-prof {m2:.0f}', flush=True)
for n in ('r4sham', 'r4prof', 'r4real'): count(n, L[n])
f = f'{H}/DONORS_USED_{s}.tsv'; I = N.install(P.pool, P.ink, P.px, P.X15, dict(N.OFF, **dl('r4real'))); D_ = N.Donors(P.pool, dl('r4real')['Rp'], I['MIN']); open(f, 'w').write('window\tplace\thalf\ttile_y\ttile_x\tarea\n' + ''.join(f"{P.pool.w[w]}\t{pl[P.pool.w[w]]['place']}\t{pl[P.pool.w[w]]['half']}\t{y}\t{x}\t{int(k.sum())}\n" for (w, y, x), k in zip(D_.L, D_.lab))); a_ = [int(k.sum()) for k in D_.lab]; print(f'{s} DONORS_USED', len(D_.L), 'letters', D_.n, 'median area', np.median(a_), 'class sizes', I['class_components'], hashlib.md5(open(f, 'rb').read()).hexdigest())
sys.path.insert(0, T); import t0pre; t0pre.go(P, s, 100000, 100000 + int(sys.argv[3]), ('r4parent', 'r4real', 'r4prof', 'r4sham', 'r4soak'), N, DM)
print(f'{s} DONE', flush=True)
