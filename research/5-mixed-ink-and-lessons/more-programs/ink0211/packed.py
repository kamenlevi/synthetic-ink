"""lab ink0211 packed.py: r0211d.py's batch files in a quarter of the room, byte for byte the same after reading. A crop's layer comes from 8-bit px with one gain and one offset, so it holds at most 256 different numbers: stored are the px as 8-bit places in a list, and the list. A start needs 18 GB instead of 72. Nothing else changes: r0211d.py 7f777337 and r0211f.py 1cfb4e1b stay as they are and are only handed the unpacked bytes.
packed.py one START K DIR I N (batches I, I+N ..; PART DONE at the end) | turn SRC DIR I N (r0211d.py's own files into packed ones, SRC only read) | train d|f START K DEV OUT (STREAM=DIR, ARMS as there) | test"""
import os, sys, json, hashlib; H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import numpy as np
md = lambda b: hashlib.md5(b).digest(); L = 128 * 128
def pack(b, nx):
    """raw bytes of a batch (nx bytes of float32 crops, then labels) -> packed bytes: md5 of the raw ones, sizes, lists, places, labels"""
    x = np.frombuffer(b, np.uint32, nx // 4).reshape(-1, L); I = np.empty(x.shape, np.uint8); P = []
    for l, v in enumerate(x): u, i = np.unique(v, return_inverse=True); assert len(u) <= 256, 'more than 256 numbers in a layer'; I[l] = i.reshape(-1); P.append(u)
    return md(b) + np.array([nx, len(b)], np.int64).tobytes() + np.array([len(u) for u in P], np.uint16).tobytes() + np.concatenate(P).tobytes() + I.tobytes() + bytes(b[nx:])
def unpack(z):
    nx, n = np.frombuffer(z, np.int64, 2, 16); m = int(nx) // 4 // L; c = np.frombuffer(z, np.uint16, m, 32).astype(int); o = 32 + 2 * m; T = np.frombuffer(z, np.uint32, c.sum(), o); o += 4 * int(c.sum()); I = np.frombuffer(z, np.uint8, m * L, o).reshape(m, L); s = np.concatenate([[0], np.cumsum(c)[:-1]]); b = T[I + s[:, None]].tobytes() + bytes(z[o + m * L:]); assert len(b) == n and md(b) == bytes(z[:16]), 'a packed batch is damaged'; return b
def name(d, k): return f'{d}/p{k:04d}.bin'
def put(D, d, k, b, nx): z = pack(b, nx); assert unpack(z) == b; f = name(d, k); D.raw(f + '.tmp', 'wb', z); os.rename(f + '.tmp', f)
def one(seed, K, d, i, n):
    import r0211d as D; os.environ.pop('STREAM', None); seed, K, i, n = map(int, (seed, K, i, n)); os.makedirs(d, exist_ok=True); R2, px, a2, torch, D_, TU, real = D.world(seed); m = D.B.Mix(seed, px, D_, TU, real); x, y = m.at(0); M = json.loads(json.dumps(dict(head=D.head(seed), x=x.shape, y=y.shape, nx=x.nbytes, ny=y.nbytes))); f = f'{d}/META.json'
    if os.path.exists(f): assert json.load(open(f)) == M, 'REFUSED: another stream lies here'
    else: json.dump(M, open(f + f'.{i}', 'w')); os.replace(f + f'.{i}', f)
    for k in range(i, K, n):
        if not os.path.exists(name(d, k)): X, Y = m.at(k); put(D, d, k, np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes(), M['nx'])
    print('PART DONE', seed, i, n)
def turn(src, d, i, n):
    import r0211d as D; M = json.load(open(f'{src}/META.json')); os.makedirs(d, exist_ok=True); f = f'{d}/META.json'; c = 0
    if os.path.exists(f): assert json.load(open(f)) == M
    else: json.dump(M, open(f + f'.{i}', 'w')); os.replace(f + f'.{i}', f)
    for q in sorted(q for q in os.listdir(src) if q.endswith('.bin'))[int(i)::int(n)]:
        k = int(q[1:5])
        if not os.path.exists(name(d, k)): b = bytes(D.raw(f'{src}/{q}', 'rb')); assert len(b) == M['nx'] + M['ny']; put(D, d, k, b, M['nx']); c += 1
    print('PART DONE turned', c)
def reads(D):
    """r0211d's reader of batch files, handed the unpacked bytes"""
    r0 = D.raw; D.made = name; D.raw = lambda f, mode, data=None: unpack(r0(f, mode)) if data is None else r0(f, mode, data)
def train(v, seed, K, DEV, out): import r0211d as D; reads(D); T = D if v == 'd' else __import__('r0211f'); T.train(seed, K, DEV, out)
def test():
    import tempfile, r0211d as D; r = np.random.default_rng(1); ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); X = ((r.integers(0, 256, (4, 17, 128, 128)).astype(np.float32) - 101.) / 33. * np.float32(1.07) + np.linspace(-.1, .1, 17, dtype=np.float32)[None, :, None, None]); Y = r.integers(0, 3, (4, 128, 128)).astype(np.uint8); b = X.tobytes() + Y.tobytes(); z = pack(b, X.nbytes); say(f'made-up batch comes back byte for byte, {len(z) / len(b):.2f} of the room', unpack(z) == b)
    q = bytearray(z); q[-5] ^= 1
    try: unpack(bytes(q)); say('one wrong bit is noticed', False)
    except AssertionError: say('one wrong bit is noticed', True)
    with tempfile.TemporaryDirectory(dir='DISK/LAB_INK0211_stream') as t:
        os.makedirs(f'{t}/s'); hd = D.head(512); json.dump(dict(head=hd, x=X.shape, y=Y.shape, nx=X.nbytes, ny=Y.nbytes), open(f'{t}/s/META.json', 'w')); [D.raw(f'{t}/s/b{k:04d}.bin', 'wb', (X + k).tobytes() + Y.tobytes()) for k in range(4)]; turn(f'{t}/s', f'{t}/p', 0, 1); a = [tuple(map(np.copy, D.Disk(f'{t}/s', 512, 4).get(k))) for k in range(4)]; keep = D.raw, D.made; reads(D); e = D.Disk(f'{t}/p', 512, 4); c = [e.batch(None) for _ in range(4)]; D.raw, D.made = keep; say("r0211d's own reader gets the same four batches in the same order", all(np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1]) for p, q in zip(a, c)))
    src = 'DISK/LAB_INK0211_stream/s512/b0100.bin'
    if os.path.exists(src): b = bytes(D.raw(src, 'rb')); nx = 64 * 17 * L * 4; say('a real batch of start 512 comes back byte for byte', len(b) == nx + 64 * L and unpack(pack(b, nx)) == b)
    print(sum(ok), 'of', len(ok), 'PASS')
if __name__ == '__main__': dict(one=one, turn=turn, train=train, test=test)[sys.argv[1]](*sys.argv[2:])
