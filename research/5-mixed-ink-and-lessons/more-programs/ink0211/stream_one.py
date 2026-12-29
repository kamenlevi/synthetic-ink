"""lab ink0211 stream_one.py: writes r0211d.py's (or r0211e.py's) batches of one start in THIS process, no forked helper: on this Mac a forked helper really runs at its low priority and gets a fifth of a core (05:47), a started program doesn't. Same Mix.at(k), same files, same META as 'stream'; it writes batches I, I+N, I+2N ... (I = -1, -2 ... -N: N helpers from the last batch backwards, beside a program that goes forwards and ends the job) and leaves finished ones alone.
stream_one.py d|e START K DIR I N"""
import sys, os, json, time; V, seed, K, d, i, n = sys.argv[1], *map(int, sys.argv[2:4]), sys.argv[4], *map(int, sys.argv[5:7]); os.environ.pop('STREAM', None); sys.path.insert(0, 'LABS/ink0211/code'); import r0211d as D, numpy as np
if V == 'e': import r0211e as E; D.B.Mix = E.P
R2, px, a2, torch, D_, TU, real = D.world(seed); m = D.B.Mix(seed, px, D_, TU, real); os.makedirs(d, exist_ok=True); x, y = m.at(max(i, 0)); assert x.dtype == np.float32 and y.dtype == np.uint8; M = json.loads(json.dumps(dict(head=D.head(seed), x=x.shape, y=y.shape, nx=x.nbytes, ny=y.nbytes))); z = x.nbytes + y.nbytes; mf = f'{d}/META.json'
if not os.path.exists(mf): json.dump(M, open(f'{mf}.{os.getpid()}', 'w')); os.rename(f'{mf}.{os.getpid()}', mf)
assert json.load(open(mf)) == M, 'REFUSED: another stream lies here'; t = time.time(); c = 0
for k in range(i, K, n) if i >= 0 else range(K + i, -1, -n):
    f = D.made(d, k)
    if os.path.exists(f) and os.path.getsize(f) == z: continue
    X, Y = m.at(k); D.raw(f'{f}.{os.getpid()}.tmp', 'wb', np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()); os.rename(f'{f}.{os.getpid()}.tmp', f); c += 1
    if c % 20 == 0: print(seed, f'part {i} of {n}: {c} written, {(time.time() - t) / c:.1f} s a batch', time.strftime('%T'), flush=True)
print('PART DONE', seed, i, n, f'{(time.time() - t) / 60:.1f} min', flush=True)
