"""lab learned3 ink.py: ONE call for the scaling labs.  paint(outline, bare, k, side, look='P4') -> painted patch
outline (H, W) bool; bare (17, H, W) uint8, plain papyrus with nothing painted on it; k int >= 0, new ink for every k; side 'A' or 'B' (= the side whose clear letters set the numbers; use it only for readers that train on that half).
Same inputs -> same bytes. Nothing changes 11 px or more outside the outline; empty CT (0) stays empty and no papyrus px becomes 0.
BRING A NEW OUTLINE AND A NEW BARE SPOT EVERY TIME: the spot's own pattern drives the paint, so on one spot two k's look alike.
look 'P4' = Paris 4's clear ink (lab match version 9), '0139' = scroll 0139's (scanned like 0211), 'P4v8' = the older version 8. lab match's modules and tables, unchanged, md5-checked copies in frozen/. Report-only until its checker and the judge have passed it.   python -I ink.py test | speed"""
import sys, os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(v, '1')
import numpy as np, hashlib
import importlib.util as _U
Z = 'LABS/learned3/frozen'          # my own copies, so that a new version in lab match's folder can't change or break the stream
PIN = {'clearink_v8.py': 'd378eae166f611678a80c9dca1f6baf7', 'clearink_v9b.py': 'fb112fe00a7143184fcdc6684ce0b265', 'INK0_A.json': '7381616f45fe302900cf42a400711cac', 'INK0_B.json': 'cfd90ec626d3f2c749f2c0055b2d94e5', 'INK9_A.json': '85bafc5f278a0972da806a1c89ca8296', 'INK9_B.json': '9f18a5f0fe151a9beb5ffe77ade50496', 'INK139c_A.json': '2f57f0ecbf7906d71d2cb63ed50c41e6', 'INK139c_B.json': '43e292bab5bd6de4d4f2a6f83f1ddbe4'}
LOOK = {'P4': ('clearink_v9b.py', 'INK9_%s.json'), '0139': ('clearink_v9b.py', 'INK139c_%s.json'), 'P4v8': ('clearink_v8.py', 'INK0_%s.json')}          # look -> module, table a side
def _mod(f):
    s = _U.spec_from_file_location(f[:-3], f'{Z}/{f}'); m = _U.module_from_spec(s); s.loader.exec_module(m); return m
for _f, _m in PIN.items():
    if hashlib.md5(open(f'{Z}/{_f}', 'rb').read()).hexdigest() != _m: raise RuntimeError(f'ink.py: {_f} is not the frozen file')
MOD = {f: _mod(f) for f in ('clearink_v8.py', 'clearink_v9b.py')}; I = MOD['clearink_v8.py']
XS, YS = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .5, .389, .269, 0)          # brightness edge curve of today's painter, as in lab match's cpaint.py
def paint(outline, bare, k, side, look='P4'):
    K = np.asarray(outline, bool); B = np.asarray(bare); side in ('A', 'B') or _bad('side'); look in LOOK or _bad('look'); (B.dtype == np.uint8 and B.shape == (17,) + K.shape) or _bad('bare must be uint8 (17, H, W) with the outline\'s H, W'); int(k) >= 0 or _bad('k')
    if not K.any(): return B.copy()
    m, f = LOOK[look]; m = MOD[m]; f %= side; w = np.interp(m.signed(K), XS, YS).astype(np.float32); D = m.paint(B, K, w, 8, 1., [int(k), ord(side)], f'{Z}/{f}', PIN[f])
    return np.where(B > 0, np.clip(np.rint(B + D), 1, 255), 0).astype(np.uint8)
def _bad(s): raise ValueError('ink.paint: ' + s)
def _world(g, n=128):
    """made-up papyrus and a made-up stroke"""
    import cv2; x = g.standard_normal((n, n, 17)).astype(np.float32); x = 9 * cv2.GaussianBlur(x, (0, 0), 1.) * 3 + 14 * cv2.GaussianBlur(x, (0, 0), 5.) * 9 + 110; K = np.zeros((n, n), np.uint8); a = g.uniform(0, np.pi); c = n / 2; d = 28 * np.array([np.cos(a), np.sin(a)]); cv2.line(K, tuple(int(v) for v in c - d), tuple(int(v) for v in c + d), 1, int(g.integers(12, 34))); return np.moveaxis(np.clip(x, 1, 255), -1, 0).astype(np.uint8), K > 0
def test():
    g = np.random.default_rng(910100); r = []; W = [_world(g) for _ in range(6)]
    for s in 'AB':
        B, K = W[0]; B = B.copy(); B[:, 60:63, 60:64] = 0; Y = paint(K, B, 5, s); sd = I.signed(K); D = Y.astype(int) - B
        r += [(s + ' same inputs, same bytes', np.array_equal(Y, paint(K, B, 5, s))), (s + ' nothing changes 11 px or more outside', not D[:, sd >= 11].any()), (s + ' empty px stay empty, no papyrus px becomes empty', np.array_equal(Y == 0, B == 0)), (s + ' the inputs are not changed', B[0, 60, 60] == 0 and K.dtype == bool), (s + ' the stroke is painted', np.abs(D[8:13][:, sd < -4]).mean() > .5), (s + ' 100 numbers give 100 different patches', len({paint(K, B, k, s).tobytes() for k in range(100)}) == 100), (s + ' an empty outline gives the bare spot back', np.array_equal(paint(0 * K, B, 1, s), B))]
        V = [paint(k, b, 7, s).astype(np.float32) - b for b, k in W]; S = [I.signed(k) for _, k in W]; m = np.zeros((128, 128), bool); m[40:88, 40:88] = True; c, o = [], []
        for i in range(6):
            for j in range(i):
                q = (S[i] <= -3) & (S[j] <= -3)
                if q.sum() >= 200: x, y = (v[8:13][:, q] for v in (V[i], V[j])); c.append(np.corrcoef((x - x.mean(1)[:, None]).ravel(), (y - y.mean(1)[:, None]).ravel())[0, 1])
                x, y = (v[8:13][:, m] for v in (V[i], V[j])); o.append(np.corrcoef((x - x.mean(1)[:, None]).ravel(), (y - y.mean(1)[:, None]).ravel())[0, 1])
        r.append((s + ' other spots give another ink pattern: largest correlation inside both strokes %.2f, %d pairs (with px outside the strokes, where the shapes themselves match: %.2f)' % (max(c), len(c), max(o)), len(c) >= 5 and max(c) < .5))
    B, K = W[1]; B = B.copy(); B[:, 60:63, 60:64] = 0; Y = paint(K, B, 5, 'A', '0139'); sd = I.signed(K); D = Y.astype(int) - B; r += [('0139 look: same bytes, nothing outside, empty px stay empty, brighter in layers 4-8', np.array_equal(Y, paint(K, B, 5, 'A', '0139')) and not D[:, sd >= 11].any() and np.array_equal(Y == 0, B == 0) and D[4:9][:, sd < -4].mean() > 1), ('the two looks differ', not np.array_equal(Y, paint(K, B, 5, 'A')))]
    r.append(('sides A and B differ', not np.array_equal(paint(W[0][1], W[0][0], 5, 'A'), paint(W[0][1], W[0][0], 5, 'B'))))
    for bad in ((W[0][1], W[0][0].astype(np.float32), 1, 'A'), (W[0][1], W[0][0], 1, 'C'), (W[0][1][:64], W[0][0], 1, 'A')):
        try: paint(*bad); r.append(('a wrong input is refused', False))
        except ValueError: r.append(('a wrong input is refused', True))
    for n, k in r: print('PASS' if k else 'FAIL', n)
    print(sum(k for _, k in r), 'of', len(r)); sys.exit(0 if all(k for _, k in r) else 1)
def speed():
    import time, resource; g = np.random.default_rng(910200)
    for n in (96, 128, 256):
        W = [_world(g, n) for _ in range(6)]; paint(W[0][1], W[0][0], 0, 'A'); t, c = time.perf_counter(), time.process_time(); N = 60 if n < 200 else 24
        for k in range(N): B, K = W[k % 6]; paint(K, B, k, 'AB'[k % 2])
        print(f'{n} x {n}: {1e3 * (time.process_time() - c) / N:.1f} ms of CPU a patch, {1e3 * (time.perf_counter() - t) / N:.1f} ms on the clock, {N} patches')
    print('peak memory %.2f GB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9))
if __name__ == '__main__': {'test': test, 'speed': speed}[sys.argv[1]]()
