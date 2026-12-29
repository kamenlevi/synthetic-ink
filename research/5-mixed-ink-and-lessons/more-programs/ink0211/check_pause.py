"""lab ink0211 check_pause.py: remakes the batches of start 511 written just before and just after the pause of 06:37:40 to 06:42:45, and the last ones, and compares md5s with the files"""
import sys, os, hashlib, time; os.environ.pop('STREAM', None); sys.path.insert(0, 'LABS/ink0211/code'); import r0211d as D, numpy as np
d = 'DISK/LAB_INK0211_stream/s511'; f = sorted((os.path.getmtime(D.made(d, k)), k) for k in range(1000)); p = time.mktime((2026, 12, 22, 6, 40, 0, 0, 0, -1)); a = [k for t, k in f if t < p][-2:]; b = [k for t, k in f if t >= p]; K = a + b[:3] + b[-1:]; print('before the pause', a, '| after it', len(b), 'batches, first', b[:3], 'last', b[-1:], flush=True)
R2, px, a2, torch, D_, TU, real = D.world(511); m = D.B.Mix(511, px, D_, TU, real); ok = 0
for k in K:
    X, Y = m.at(k); h = hashlib.md5(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()).hexdigest(); g = hashlib.md5(open(D.made(d, k), 'rb').read()).hexdigest(); ok += h == g; print(k, h[:12], g[:12], h == g, flush=True)
print('EQUAL', ok, 'of', len(K))
