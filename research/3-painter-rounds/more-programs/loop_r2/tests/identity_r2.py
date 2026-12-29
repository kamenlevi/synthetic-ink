"""identity_r2.py SIDE: ONE build, painters installed in turn, SPENT draws k 100000-100029, pairs 0 and 1. No real letter is opened, nothing is graded.
(a) loop_r2/dv.py with version 2's dials = version 2's own dv.py 62777a9f, bitwise: every array of the logged pair, painted pixels included. THE IDENTITY CHECK (OFF = parent).
(b) each candidate against the parent on the same draws: for the dials that draw nothing (Js, Sc) spot, outline, papyrus and raw strength must be the parent's in every pair, and the paint must differ; for Dq the first letter's must be.
(c) counts for the design: strength as painted, letters whose paint rounds to nothing, letters below 0, painted ink per fixed layer (mean over letters of log(painted mean over K / bare mean over K))."""
import sys, os, csv, json, hashlib, importlib.util as iu; s = sys.argv[1]; T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); a = sys.argv; sys.argv = a[:1]; import dv_measure as DM; sys.argv = a; import numpy as np
f0 = f'{T}/dv_parent_62777a9f.py'; hashlib.md5(open(f0, 'rb').read()).hexdigest() == '62777a9fae4e494b0488f9934cafae56' or sys.exit('parent dv md5'); sp = iu.spec_from_file_location('dvp', f0); v2 = iu.module_from_spec(sp); sp.loader.exec_module(v2); N = DM.dv; os.path.dirname(os.path.abspath(N.__file__)) == H or sys.exit('wrong dv.py')
pl = {r['win']: r['place'] for r in csv.DictReader(open('LABS/p4build/PLACES_P4.tsv'), delimiter='\t')}; even = lambda w: w in pl and int(hashlib.md5((pl[w] + 'V4FIT').encode()).hexdigest(), 16) % 2 == 0
dl = lambda n: json.load(open(f'{H}/dials/DIALS_{s}_{n}.json'))['dials']; P = DM.Painter(s, f'{H}/dials/DIALS_{s}_r2parent.json')
def run(M, d): M.install(P.pool, P.ink, P.px, P.X15, dict(M.OFF, **{q: v for q, v in d.items() if q in M.OFF})); return [P.pair(k, j) for k in range(100000, 100030) for j in (0, 1)]
def eq(x, y):
    if isinstance(x, dict): return isinstance(y, dict) and x.keys() == y.keys() and all(eq(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)): return isinstance(y, (list, tuple)) and len(x) == len(y) and all(eq(p, q) for p, q in zip(x, y))
    return np.array_equal(np.asarray(x), np.asarray(y)) if not (x is None or y is None) else x is y
# version 2 runs with its OWN dials file
PF = f'LABS/first_painters/code/proxy4/next/DIALS_{s}_c2off.json'; hashlib.md5(open(PF, 'rb').read()).hexdigest() == dict(A='b469c5abc7c577083c1fed5d83afa273', B='0f1fcec316c68ca871155a6fbaf182a6')[s] or sys.exit('parent dials md5'); A = run(v2, json.load(open(PF))['dials']); B = run(N, dl('r2parent')); keep = [i for i, x in enumerate(A) if even(str(x['w']))]; same = sum(eq(A[i], B[i]) for i in keep); moved = sum(str(x['w']) != str(y['w']) or tuple(x['tyx']) != tuple(y['tyx']) for x, y in zip(A, B))
print(f'{s} (a) IDENTITY: loop_r2 dv.py + version 2 dials = version 2 dv.py 62777a9f in {same} of {len(keep)} pairs on even places ({len(A[0])} fields, ua / ub in: {"ua" in A[0] and "ub" in A[0]}), other host or tile in {moved} of {len(A)}:', 'PASS' if same == len(keep) > 0 and moved == 0 else 'FAIL', flush=True)
def count(n, E):
    r = []; pr = []
    for e in E:
        b = np.asarray(e['B']).astype(float)
        for K, u, D, sf, kk, p in ((e['Ka'], e['ua'], e['Ea'], e['s'], e['dv']['ka'], e['dv']['pa']), (e['Kb'], e['ub'], e['Eb'], e['sb'], e['dv']['kb'], e['dv']['pb'])):
            K = np.asarray(K, bool); u = np.asarray(u).astype(float); k = kk if 'sc' not in p else 1 + p['sc'] * (kk - 1); r.append((k, not (u != b).any(), sf)); pr.append(np.log(np.maximum(u[:, K].mean(1), 1e-6) / np.maximum(b[:, K].mean(1), 1e-6)))
    k, em, sf = (np.array(v, float) for v in zip(*r)); m = np.mean(pr, 0); print(f'{s} (c) {n}: {len(k)} letters; strength mean {k.mean():.2f} sd {k.std():.2f} min {k.min():.2f}; no pixel changed {int(em.sum())}, |strength| < .05 {int((abs(k) < .05).sum())}, below 0 {int((k < 0).sum())}; surface layer mean {sf.mean():.2f} sd {sf.std():.2f}; painted log rise by layer 4..15', m[4:16].round(3).tolist(), f'centre {float((m * np.arange(17)).sum() / m.sum()):.2f}', flush=True)
count('r2parent', [B[i] for i in keep])
for n in ('r2deep1', 'r2deep2', 'r2jit', 'r2even'):
    C = run(N, dl(n)); g = lambda e: (str(e['w']), tuple(e['tyx']), hashlib.md5(np.asarray(e['Ka']).tobytes() + (b'' if n == 'r2jit' else np.asarray(e['Kb']).tobytes())).hexdigest(), float(e['dv']['ka'])); same = sum(g(B[i]) == g(C[i]) for i in keep); dif = sum(not np.array_equal(B[i]['ua'], C[i]['ua']) or not np.array_equal(B[i]['ub'], C[i]['ub']) for i in keep)
    print(f'{s} (b) {n}: same spot, outline{" (first letter)" if n == "r2jit" else "s"} and raw strength as the parent in {same} of {len(keep)} pairs, paint differs in {dif}:', 'RUNS' if dif and (same == len(keep) or n == 'r2jit') else 'CHECK', flush=True); count(n, [e for e in C if even(str(e['w']))])
print(f'{s} DONE', flush=True)
