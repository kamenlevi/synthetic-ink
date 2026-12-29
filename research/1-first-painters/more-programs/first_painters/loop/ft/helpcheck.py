"""loop/ft/helpcheck.py STREAM BATCHSEED N: the checker's condition (2) of 22:49: the first N training batches with 4 and with 8 painting helpers, md5 of every byte handed to the trainer, plus the seconds each took (CPU only; trains nothing, opens no scoring letter)"""
import sys, os, time, hashlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ft2 as T, numpy as np
Q = T.Q; Q.md5f(T.__file__) == '64b7c066b5PLACE_A721db87920fc3486c38' or Q.stop('ft2.py'); st, b, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); R2, px, a2, torch = Q.frozen(); Q.pins(); t = time.time(); z = T.build(st, b, px, a2, R2); print(st, b, 'built', f'{time.time() - t:.0f} s', flush=True); H = {}
for n in (4, 8):
    a = R2.C.Ahead(z, n, N); h = hashlib.md5(); t = time.time()
    for k in range(N): X, Y = a.batch(None); h.update(np.ascontiguousarray(X).tobytes()); h.update(np.ascontiguousarray(Y).tobytes())
    H[n] = h.hexdigest(); print(f'HELP {n}: {N} batches, {(time.time() - t) / N:.3f} s a batch, md5 {H[n]}', flush=True); [q.join(5) for q, *_ in a.P]
print('HELPER CHECK', 'PASS: the batches are the same, byte for byte' if H[4] == H[8] else 'FAIL')
