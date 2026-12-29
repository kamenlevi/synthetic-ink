"""lab fasteval dry_streams.py: builds a stream with probe.py's own build (T2R10 with stream_r10's) and compares its first K batches with the training log, slot by slot. No reader, no letter, no score; writes no file.
"""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import stream_r10 as W, probe as Q, numpy as np, json, resource
st, seed, K = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); full = 'all' in sys.argv; R2, px, a2, torch = Q.frozen(); Q.pins(); t = time.time()
arms = Q.STREAMS[st][1]; pth = {x: q.replace('SEED', str(seed)) if q else None for x, (_, q) in arms.items()}; print(st, seed, {x: 'NO LOG NAMED' if q is None else 'log found' if os.path.exists(q) else 'LOG MISSING ' + q for x, q in pth.items()})
logs = {x: json.load(open(q))['batches'] if q and os.path.exists(q) else None for x, q in pth.items()}; z = (W.build if st == 'T2R10' else Q.build)(st, seed, px, a2, R2); print('built', type(z).__name__, f'{time.time() - t:.0f} s', flush=True)
rng = np.random.default_rng([R2.M.ts('0B', seed), 4242]); n = {x: [0, 0, 0] for x in arms}
for k in range(K):
    X, Y = z.batch(rng); X = np.ascontiguousarray(X); Y = np.ascontiguousarray(Y)
    for x, (s, _) in arms.items():
        max(s) < len(X) or Q.stop(f'{x}: slot {max(s)} of {len(X)} crops')
        if logs[x] is None: full or print(k, x, 'crops', X[s].shape, 'no log'); continue
        q = logs[x][k]; ex, ey = Q.md5b(X[s]) == q['x_md5'], Q.md5b(Y[s]) == q['y_md5']; d = float(X[s].astype(np.float64).sum()) - q['x_sum']; A = max(1., np.abs(X[s]).astype(np.float64).sum()); eq = ex and ey; c = 0 if eq else 1 if abs(d) <= 1e-6 * A else 2; n[x][c] += 1
        if not full or not eq: print(k, x, 'crops', X[s].shape, 'x equal', ex, 'y equal', ey, f'sum gap {d:+.4f} of {A:.0f} = {abs(d) / A:.2e}', ('EQUAL', 'near', 'OTHER')[c], {a: b for a, b in q.items() if a not in ('x_md5', 'y_md5', 'x_sum')} if c == 2 else '', flush=True)
print('DRY DONE', st, seed, n, f'{time.time() - t:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB', flush=True)
