"""fast/mk.py: probe_fast.py = lab fasteval's probe.py cbdbe6de with ONE change: the readers' work of a batch is split into one task per crop and reader, each single-threaded, run by cores.Pool; the next batch is painted meanwhile. Same batches in the same order, same weights, same sums. The lab's crop cache is read only.
OUT_BIG = where the sums go (default: the lab's big folder, as probe.py)."""
import hashlib
src='LABS/fasteval/code/probe.py'; t=open(src).read(); assert hashlib.md5(t.encode()).hexdigest()=='cbdbe6de73e5f8797881f7a268527358'
def r(a,b,n=1):
    global t; assert t.count(a)==n,(t.count(a),a); t=t.replace(a,b)
r("os.environ[_v] = '3'","os.environ[_v] = '1'"); r("torch.set_num_threads(3)","torch.set_num_threads(1)")
r("BIG, OUT = f'{ME}/big', f'{ME}/out'","BIG0 = f'{ME}/big'; BIG, OUT = os.environ.get('OUT_BIG', BIG0), f'{ME}/out'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from cores import Pool")
r("cf = f'{BIG}/BASE_{seed}.npy'; ck = f'{BIG}/BASE_{seed}.json'","cf = f'{BIG0}/BASE_{seed}.npy'; ck = f'{BIG0}/BASE_{seed}.json'")
r("os.path.exists(cf) or np.lib.format.open_memmap(cf, 'w+', np.float32, (N, 16, 3, 2, D, D)).flush(); base = np.lib.format.open_memmap(cf, 'r+'); tp = tn = 0","len(key) == 3200 or stop('the crop cache is not complete'); base = np.lib.format.open_memmap(cf, 'r'); tp = tn = 0")
r("    base.flush(); json.dump(key, open(ck + '.tmp', 'w')); os.replace(ck + '.tmp', ck)\n","")
i=t.index("    for k in range(n):\n        t = time.time(); X, Y = z.batch(rng)"); j=t.index("        for x, (s, _) in arms.items():                    "); body=t[i:j]
a=body.index("        t = time.time(); G = {}"); head=body[:a].replace("    for k in range(n):\n","",1)
new='''    def one(a):
        """one crop through one reader, one thread: its ink and blank sums"""
        x, y, bi = a
        with torch.no_grad(): H = hyper(nets[bi], torch.from_numpy(x[None]), torch)[0].reshape(NC, -1).numpy()
        y = y.reshape(-1); o = np.zeros((2, D, D))
        for cl in (0, 1): q = np.flatnonzero(y == cl); u = np.ones((len(q), D), np.float64); u[:, :NC] = H[:, q].T; o[cl] = u.T @ u
        return o
    def make(k):
'''
new+=''.join('    '+l if False else l for l in head.splitlines(True)).replace("tp += time.time() - t;","T[0] += time.time() - t;")
new+='''        h = {i: md5b(X[i]) + md5b(Y[i]) for i in used if i < 16}; new_i = [i for i in used if key.get(f'{k}_{i}') != h.get(i, '-')]; all(i >= 16 for i in new_i) or stop('a crop is not in the cache')
        return new_i, {(i, bi): pool.submit(one, (X[i], Y[i], bi)) for i in new_i for bi in range(3)}
    T = [0., 0.]; pool = Pool('t1', nm + ' ' + str(seed), int(os.environ.get('MOST', '15'))).__enter__(); nxt = make(0)
    for k in range(n):
        new_i, fu = nxt; nxt = make(k + 1) if k + 1 < n else None; t = time.time(); G = {i: np.asarray(base[k, i], np.float64) for i in used if i not in new_i}; G.update({i: np.stack([fu[i, bi].result() for bi in range(3)]) for i in new_i}); tp, tn = T[0], tn
'''
t=t[:i]+new+t[j:]
r("    for x in todo: np.savez(","    pool.__exit__(); print('cores used:', sorted(set(pool.seen)), flush=True)\n    for x in todo: np.savez(")
open('fast/probe_fast.py','w').write(t); print('probe_fast.py',hashlib.md5(t.encode()).hexdigest())
