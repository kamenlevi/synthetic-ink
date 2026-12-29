"""meshrows.py (lab realp4): every 16th row (.77 mm) of every Paris 4 surface mesh, every 4th point along it (.19 mm), by HTTP range from the public bucket; data read as bytes only.
"""
import sys, os, json, struct, http.client, threading, time, urllib.parse, numpy as np
from concurrent.futures import ThreadPoolExecutor
P, OF = int(sys.argv[1]), int(sys.argv[2]); HOST = 'vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com'; RS, CS, CAP = 16, 4, 2.2e9; T = threading.local(); WHOLE = ('PLACE-PLACE', 'PLACE-PLACE', 'PLACE-PLACE'); os.makedirs('out/mesh', exist_ok=True); got = [0]; lk = threading.Lock()
def rng(k, a, b):
    for t in range(7):
        try:
            c = getattr(T, 'c', None)
            if c is None: c = T.c = http.client.HTTPSConnection(HOST, timeout=30)
            c.request('GET', '/' + urllib.parse.quote(k), headers={'Range': f'bytes={a}-{b - 1}', 'User-Agent': 'generic-client'}); r = c.getresponse(); d = r.read()
            if r.status == 206 and len(d) == b - a:
                with lk: got[0] += len(d)
                assert got[0] * OF < CAP, 'cap reached'
                return d
            raise IOError(r.status)
        except AssertionError: raise
        except Exception as e: T.c = None; err = e; time.sleep(.5 * (t + 1))
    raise RuntimeError(f'{k} {a}: {err}')
def dims(k):
    d = rng(k, 0, 8); assert d[:4] == b'II*\0', k; o = struct.unpack('<I', d[4:8])[0]; return o
J = json.load(open('out/LIST_P4.json')); S = sorted(J, key=lambda s: (s in WHOLE, -int(s[:8] == '20260701'), s))[P::OF]; t0 = time.time()
with ThreadPoolExecutor(48) as ex:
    for s in S:
        f = f'out/mesh/{s}.npz'
        if os.path.exists(f): continue
        K = {k.split('/')[-1][0]: (k, z) for k, z in J[s]['mesh'] if 'PLACE' in k and '.tifxyz/' in k and k[-6:] in ('/x.tif', '/y.tif', '/z.tif')}; assert set(K) == set('xyz'); G = {}
        if s in WHOLE:
            import cv2; A = [cv2.imdecode(np.frombuffer(rng(K[c][0], 0, K[c][1]), np.uint8), cv2.IMREAD_UNCHANGED) for c in 'xyz']; assert all(a is not None and a.dtype == np.float32 and a.ndim == 2 for a in A); H, W = A[0].shape; m = json.loads(rng(K['x'][0].replace('x.tif', 'meta.json'), 0, [z for k, z in J[s]['mesh'] if 'PLACE' in k and k.endswith('meta.json')][0])); rows = list(range(RS // 2, H, RS)); np.savez(f + '.tmp.npz', xyz=np.stack([a[rows][:, CS // 2::CS] for a in A]), H=H, W=W, scale=m['scale'], area=m.get('area_vx2', 0)); os.replace(f + '.tmp.npz', f); print('whole', s, H, W, flush=True); continue
        for c, (k, z) in K.items():
            o = dims(k); d = rng(k, o, min(z, o + 1024)); n = struct.unpack('<H', d[:2])[0]; q = {}
            for i in range(n): t, ty, cn, v = struct.unpack('<HHII', d[2 + 12 * i:14 + 12 * i]); q[t] = v & 0xffff if ty == 3 else v
            assert q[258] == 32 and q[259] == 1 and q[339] == 3 and q[273] == 8 and q[278] >= q[257] and q[279] == q[256] * q[257] * 4, (s, q); G[c] = (q[257], q[256])
        assert len(set(G.values())) == 1; H, W = G['x']; rows = list(range(RS // 2, H, RS)); job = [(c, r) for c in 'xyz' for r in rows]
        D = list(ex.map(lambda q: np.frombuffer(rng(K[q[0]][0], 8 + q[1] * W * 4, 8 + (q[1] + 1) * W * 4), '<f4')[CS // 2::CS].copy(), job)); m = json.loads(rng(K['x'][0].replace('x.tif', 'meta.json'), 0, [z for k, z in J[s]['mesh'] if 'PLACE' in k and k.endswith('meta.json')][0]))
        a = np.stack(D).reshape(3, len(rows), -1); np.savez(f + '.tmp.npz', xyz=a, H=H, W=W, scale=m['scale'], area=m.get('area_vx2', 0)); os.replace(f + '.tmp.npz', f); print(f'{time.time() - t0:4.0f}s', s, H, W, f'{got[0] / 1e6:.0f} MB', flush=True)
print('DONE', P)
