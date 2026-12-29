"""try_h.py: the 107 M arm through real2.py's own reader(), ready() and step(), on 4 crops of noise, 2 steps. Processor only, no data, no score."""
import os, sys, time, resource; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import real2 as X, numpy as np; R2, px, a2, torch = X.Q.frozen(); torch.set_num_threads(2); t0 = time.time(); n, o, f = X.reader(px, a2, 511, 'H', torch); m0, _, _ = X.reader(px, a2, 511, '', torch)
c = sum(p.numel() for p in n.parameters()) - sum(p.numel() for p in m0.parameters()); u = torch.randn(1, 17, 64, 64); n.eval(); m0.eval()
with torch.no_grad(): same = torch.equal(f(n, u), m0(u))
n.train(); o = o(n); every = sum(len(q['params']) for q in o.param_groups) == len(list(n.parameters())); w = [p.detach().clone() for p in list(n.parameters())]
g = np.random.default_rng(1); V = torch.from_numpy(g.integers(60, 160, (4, 17, 128, 128)).astype(np.uint8)); L = torch.from_numpy((g.random((4, 128, 128)) < .3).astype(np.uint8)); A = torch.tensor([[1, 0, 0, 0, 0, 100, 40]] * 4, dtype=torch.float32)
x, y = torch.randn(4, 17, 128, 128), L.float(); y = y.long() if 'long' in os.environ.get('Y', '') else y
S = [float(X.step(n, o, x, y, k, 2, px, torch, f)) for k in range(2)]; moved = sum(not torch.equal(a, b) for a, b in zip(w, n.parameters()))
print('added weights', c, '| starts equal to the small reader', same, '| every weight in one group', every, '| losses', [round(v, 4) for v in S], '| tensors moved', moved, 'of', len(w)); print('PASS' if 100e6 < c < 115e6 and same and every and all(np.isfinite(S)) and moved > .9 * len(w) else 'FAIL', round(time.time() - t0), 's, peak', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2), 'GB')
