"""lab ink0211 r0211d.py: r0211 VERSION 2 WITH THE LABELS MOVED ONTO THE INK. ONE change against r0211b.py (imported, md5 fixed): the labels of the 0139 and 0814 training windows are moved UP px up and LEFT px left before anything is built from them.
Why: these public labels lie 8.79 px down and right of their matter on all 14 pieces of 0139 and both 0814 training pieces, half a mesh cell of the 9.362 um rendering (lab ink139 05:30, from the public meshes; first seen in the scan by lab firstink 05:08). Moved by 9 px, the judge's rule for every new training (05:32:33). So version 2 cuts along a line that lies beside the ink, and calls bare strips ink. Paris 4's outlines lie right (the painter lab 05:12); 0500P2's 18 windows (bare crops only) stay as they are, their files weren't looked at.
What follows by itself: the real 0139 and 0814 crops of every arm, the cuts, the rings, the bare hosts, OWN_H. Label rules are the frozen ones (px.allow_of; ink = label >= 128 on papyrus) on the moved label; the strip that comes in at the lower and right border is ignored (255). The three start readers learned with unmoved labels; the 1,000 steps may only partly undo that.
THE BATCHES CAN BE MADE BEFORE THE CARD IS TAKEN (the lead 05:26): 'stream' writes a start's batches to a folder, one file each, by the same Mix.at(k) the helpers would call; 'train' with STREAM=folder reads them in order instead of making them. Same bytes, same order; the json's 'batches' md5 covers them either way.
r0211d.py check N | build N OUT.npz | stream START K DIR HELPERS | same START N DIR (md5 of N batches made here against the files) | train START K DEV OUT (ARMS as in r0211b.py; STREAM=DIR)"""
import os, sys, inspect, json, time, hashlib; os.environ.setdefault('ARMS', 'REAL_H,NONE_H,OWN_H')
H = 'LABS/ink0211'; sys.path.insert(0, f'{H}/code'); import r0211b as B, numpy as np; Z, S = B.Z, B.S
V2, UP, LEFT = 'eeda4b96a39e73a8c274585b605541c5', 9, 9; assert S.md5f(B.__file__) == V2; W0 = Z.world
on = lambda w: '_0139_' in w or '_0814_' in w
def moved(t, fill=100):
    """label map -> the same map UP px higher and LEFT px further left; the strip without a label gets fill (64 to 127: neither ink nor bare)"""
    o = np.full(t.shape, fill, t.dtype); o[:t.shape[0] - UP, :t.shape[1] - LEFT] = t[UP:, LEFT:]; return o
def relabel(real, D, px, BLANKMIN):
    """real.lab, real.ink and real.spots of the 0139 and 0814 windows again, from the moved label, by a2.Pool's own rules"""
    is139 = np.array([on(w) for w in real.w]); g = np.arange(0, px.HW - px.TR + 1, 8); T = px.TR; sp = [real.spots[~is139[real.spots[:, 0]]]]
    for i in np.flatnonzero(is139):
        t, pap = moved(np.asarray(D.T(real.w[i]))), np.asarray(D.P(real.w[i])); l = np.full(t.shape, 255, np.uint8); l[px.allow_of(t, pap)] = 0; l[(t >= 128) & pap] = 1; l[-UP:] = 255; l[:, -LEFT:] = 255; real.lab[i] = l
        C = lambda a: np.pad(a.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); box = lambda c: c[np.ix_(g + T, g + T)] - c[np.ix_(g, g + T)] - c[np.ix_(g + T, g)] + c[np.ix_(g, g)]; y, x = np.nonzero((box(C(l == 1)) == 0) & (box(C(l == 0)) >= BLANKMIN * T ** 2)); sp.append(np.stack([np.full(len(y), i), g[y], g[x]], 1))
    real.spots = np.concatenate(sp); real.spots = real.spots[np.argsort(real.spots[:, 0], kind='stable')]
    for L in real.ink:
        for n, (i, p) in enumerate(L):
            if is139[i]: y, x = np.divmod(np.asarray(p), px.HW); k = (y >= UP) & (x >= LEFT); L[n] = (i, ((y - UP) * px.HW + x - LEFT)[k]) if k.any() else (i, p)
    return real
def world(seed):
    R2, px, a2, torch, D, TU, real = W0(seed); d = os.environ.get('STREAM')
    if d: R2.C.Ahead = lambda mix, n, steps: Disk(d, seed, steps)
    return R2, px, a2, torch, D, TU, relabel(real, D, px, a2.BLANKMIN)
def raw(f, mode, data=None):
    """read or write one file past the system's file cache, so that a stream doesn't fill the memory"""
    import fcntl
    with open(f, mode, buffering=0) as h:
        fcntl.fcntl(h, 48, 1)
        if data is None: n = os.path.getsize(f); b = bytearray(n); v = memoryview(b); i = 0
        else: v, i, n = memoryview(data), 0, len(data)
        while i < n: q = h.readinto(v[i:]) if data is None else h.write(v[i:]); assert q, 'disk'; i += q
    return b if data is None else None
def made(d, k): return f'{d}/b{k:04d}.bin'
def head(seed): return dict(seed=int(seed), code=S.md5f(os.path.abspath(__file__)), v2=V2, arms=list(B.ARMS), move=[UP, LEFT])
class Disk:
    """the batches of a finished or growing stream, in order, three read ahead"""
    def __init__(s, d, seed, steps):
        from concurrent.futures import ThreadPoolExecutor; s.d, s.M, s.K, s.k = d, json.load(open(f'{d}/META.json')), steps, 0; assert s.M['head'] == head(seed), 'REFUSED: stream of another start, code or arms'; s.T = ThreadPoolExecutor(1); s.q = [s.T.submit(s.get, k) for k in range(min(3, steps))]
    def get(s, k):
        t = time.time()
        while not os.path.exists(made(s.d, k)): assert time.time() - t < 600, f'batch {k} missing'; time.sleep(.2)
        b = raw(made(s.d, k), 'rb'); n = s.M['nx']; assert len(b) == n + s.M['ny']; return np.frombuffer(b, np.float32, n // 4).reshape(s.M['x']), np.frombuffer(b, np.uint8, s.M['ny'], n).reshape(s.M['y'])
    def batch(s, rng):
        r = s.q.pop(0).result(); s.k += 1; k = s.k + len(s.q)
        if k < s.K: s.q.append(s.T.submit(s.get, k))
        return r
def stream(seed, K, d, helpers):
    import multiprocessing as mp; os.environ.pop('STREAM', None); seed, K, n = int(seed), int(K), int(helpers); os.makedirs(d, exist_ok=True); R2, px, a2, torch, D, TU, real = world(seed); m = B.Mix(seed, px, D, TU, real); x, y = m.at(0); M = dict(head=head(seed), x=x.shape, y=y.shape, nx=x.nbytes, ny=y.nbytes); assert x.dtype == np.float32 and y.dtype == np.uint8; z = x.nbytes + y.nbytes
    if os.path.exists(f'{d}/META.json'): assert json.load(open(f'{d}/META.json')) == json.loads(json.dumps(M)), 'REFUSED: another stream lies here'
    else: json.dump(M, open(f'{d}/META.json', 'w'))
    def work(i):
        for k in range(i, K, n):
            f = made(d, k)
            if os.path.exists(f) and os.path.getsize(f) == z: continue
            X, Y = m.at(k); raw(f + '.tmp', 'wb', np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()); os.rename(f + '.tmp', f)
    t = time.time(); P = [mp.get_context('fork').Process(target=work, args=(i,)) for i in range(n)]; [p.start() for p in P]
    while any(p.is_alive() for p in P): time.sleep(20); c = sum(q.endswith('.bin') for q in os.listdir(d)); print(seed, c, 'batches', f'{(time.time() - t) / 60:.1f} min', flush=True)
    assert all(p.exitcode == 0 for p in P) and all(os.path.getsize(made(d, k)) == z for k in range(K)); print('STREAM DONE', seed, K, f'{z * K / 1e9:.0f} GB {(time.time() - t) / 60:.1f} min', flush=True)
def same(seed, n, d):
    R2, px, a2, torch, D, TU, real = world(int(seed)); m = B.Mix(int(seed), px, D, TU, real); K = sum(q.endswith('.bin') for q in os.listdir(d)); h = lambda X, Y: hashlib.md5(np.ascontiguousarray(X).tobytes() + np.ascontiguousarray(Y).tobytes()).hexdigest(); r = Disk(d, int(seed), K)
    for k in range(int(n)): a, b = h(*m.at(k)), h(*r.batch(None)); assert a == b, k
    print(f'SAME OK: {n} batches made here equal the files, md5 by md5; last', a)
def check(n):
    R2, px, a2, torch, D, TU, r0 = W0(511); old = [l.copy() for l in r0.lab]; a0 = [r0.at(k) for k in range(int(n))]; s0 = len(r0.spots); R2, px, a2, torch, D, TU, r1 = world(511); print(type(r1).__mro__, '| windows', len(r1.w), '| bare places', s0, '->', len(r1.spots)); e = []
    for i, w in enumerate(r1.w):
        if not on(w): assert (old[i] == r1.lab[i]).all(), w; continue
        a, b = old[i] == 1, r1.lab[i] == 1; pap = np.asarray(D.P(w)); m = np.zeros_like(a); m[:-UP, :-LEFT] = a[UP:, LEFT:]; assert not (b[-UP:].any() or b[:, -LEFT:].any()); e.append((a.sum(), b.sum(), (b & m).sum()))
    e = np.array(e); print('windows moved', {q: sum(f'_{q}_' in w for w in r1.w) for q in ('0139', '0814')}, 'of', len(r1.w), len(e), '| ink px before, after, on the moved place', e.sum(0).tolist(), '| others unchanged: OK'); a1 = [r1.at(k) for k in range(int(n))]
    x = [np.abs(p[0] - q[0]).max(axis=(1, 2, 3)) for p, q in zip(a0, a1)]; print('real crops with the same papyrus as before', int(sum((v == 0).sum() for v in x)), 'of', sum(len(v) for v in x), '| label px that differ', int(sum((p[1] != q[1]).sum() for p, q in zip(a0, a1))))
    m = B.Mix(511, px, D, TU, r1); r = np.random.default_rng(5); d = {0: [], UP: []}
    for _ in range(300):
        i, y, x_ = m.c[r.integers(242)]; y, x_ = (int(np.clip(v - 64, 0, 1024 - 128)) for v in (y, x_)); V = np.asarray(r1.v[i][:, y:y + 128, x_:x_ + 128]).astype(np.float32); s = r1.st[i][1]; ok = (V > 0).all(0); v = []
        for lab in (old[i], r1.lab[i]):
            l = lab[y:y + 128, x_:x_ + 128]; K, b = (l == 1) & ok, (l == 0) & ok; v.append((V[:, K].mean(1) - V[:, b].mean(1)) / s if K.sum() > 250 and b.sum() > 300 else None)
        if v[0] is not None and v[1] is not None: d[0].append(v[0]); d[UP].append(v[1])
    for k in d: print(f'ink label minus bare label by layer, moved {k}:', np.array(d[k]).mean(0).round(3).tolist(), len(d[k]))
    print('CHECK OK')
def build(n, out): Z.world = world; B.build(n, out)
def train(seed, K, DEV, out):
    Z.world = world; src = inspect.getsource(B.train); a = 'repr(os.path.abspath(__file__))'; assert src.count(a) == 1; n = dict(vars(B)); exec(src.replace(a, repr(repr(os.path.abspath(__file__)))), n); n['train'](seed, K, DEV, out)
if __name__ == '__main__': {'check': check, 'build': build, 'stream': stream, 'same': same, 'train': train}[sys.argv[1]](*sys.argv[2:])
