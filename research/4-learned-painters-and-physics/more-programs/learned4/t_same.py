"""lab learned4 t_same.py: is gen4b.py the same trainer as lab learned3's gen4.py? CPU, under a minute. (1) same weights after 12 steps; (2) killed in the middle and started again: same weights as in one go; (3) the crops in memory are the crops read one by one"""
import sys, os, time, resource; sys.argv = ['x']; t0 = time.time(); H = 'LABS/'; sys.path[:0] = [f'{H}/learned3/code', f'{H}/learned4/code', f'{H}/match/code']
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import gen4 as A, gen4b as B, numpy as np, torch
g = np.random.default_rng(3); X = g.standard_normal((60, 4, 5, 32, 32)).astype(np.float32); m = np.full((32, 32), 9., np.float32); m[8:24, 8:24] = -3; get = lambda i, a: (X[i, a], m); kw = dict(bs=8, width=(16, 16, 16), hold=np.arange(16), log=20, L=5); dif = lambda a, b: max(float((x - y).abs().max()) for x, y in zip(a.state_dict().values(), b.state_dict().values())); say = lambda ok, t: print('PASS' if ok else 'FAIL', t, flush=True)
a, b = A.train(get, 60, 60, 3, **kw), B.train(get, 60, 60, 3, **kw); say(dif(a, b) == 0, f'gen4 and gen4b: largest difference between the weights after 60 steps {dif(a, b):.1e}')
f = f'{H}/learned4/big/T_same.ck'; os.path.exists(f) and os.remove(f); os.environ['SAVE'] = '.001'; n = [0]
def dies(i, a):
    n[0] += 1
    if n[0] > 40 * 8 + 200: raise KeyboardInterrupt
    return get(i, a)
try: B.train(dies, 60, 60, 3, ck=f, **kw); say(False, 'it should have been killed')
except KeyboardInterrupt: k = torch.load(f, weights_only=False)['t']; c = B.train(get, 60, 60, 3, ck=f, **kw); say(dif(a, c) == 0 and 0 < k < 60, f'killed, taken up again at step {k}: largest difference {dif(a, c):.1e}')
os.environ['TEACH'] = 'AB1'; pl, x, d, G = B.store('B', '0'); S, F, tr, old = A.data('B', '0'); q = g.integers(0, len(tr), 40); say(all(np.array_equal(old(i, r)[0], G(i, r)[0]) and np.array_equal(old(i, r)[1], G(i, r)[1]) for i in q for r in (0, 2, 3)) and list(pl[:len(tr)]) == list(S.place[tr]), f'crops in memory equal the crops read one by one; side B half 1 {len(tr)} letters, with side A {len(pl)} letters, {len(set(pl))} places, {x.nbytes / 1e9:.2f} GB')
print(f'{time.time() - t0:.0f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
