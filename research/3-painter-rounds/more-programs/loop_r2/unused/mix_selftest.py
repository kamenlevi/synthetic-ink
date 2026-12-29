"""mix_selftest.py TMPDIR: probe_mix.py on made-up crops and made-up features (no reader, no paint, no letter). (1) r2mixoff = an arm listing the 32 crops once; (2) r2mix = the sums worked out here by hand with weights 4 / 2 / 1; (3) r2mix differs."""
import sys, os; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import probe_mix as PM, numpy as np, torch; Q = PM.Q
Q.BIG = sys.argv[1]; Q.N = 4; r = np.random.default_rng(3); XX = r.normal(0, 1, (4, 32, 17, 6, 6)).astype(np.float32); YY = r.choice([0, 1, 255], (4, 32, 6, 6)).astype(np.uint8); W = torch.from_numpy(r.normal(0, 1, (17, Q.NC)).astype(np.float32))
class Z:
    k = 0
    def batch(s, rng): s.k += 1; return XX[s.k - 1], YY[s.k - 1]
class M_:
    ts = staticmethod(lambda c, s: 1)
class R2:
    M = M_
Q.pins = lambda: None; Q.frozen = lambda: (R2, None, None, torch); Q.reader = lambda b, *a: b; Q.hyper = lambda net, x, t: torch.einsum('bchw,cf->bfhw', x, W) * (net - 510); Q.build = lambda st, *a: Z() if st == 'DVA4' else sys.exit('wrong build'); PM.install(Q); Q.cmd_stream('r2mix', 511, 4)
a, o = (np.load(f'{Q.BIG}/M_{n}_511.npz') for n in ('r2mix', 'r2mixoff'))
def hand(w):
    A = np.zeros_like(a['A']); B = np.zeros_like(a['B'])
    for k in range(4):
        for bi in range(3):
            for cl in (0, 1):
                m = np.zeros((Q.NC + 1,) * 2)
                for i in range(32): F = np.einsum('chw,cf->hwf', XX[k, i], W.numpy()) * (bi + 1); F = np.c_[F.reshape(-1, Q.NC), np.ones(36)][(YY[k, i] == cl).ravel()].astype(float); m += w[i] * F.T @ F
                m *= .5 / m[-1, -1]; A[bi, k] += m; B[bi, k] += (1 if cl else -1) * m[:, -1]
    return A, B
ok = [all(np.allclose(x[q], h, rtol=1e-4, atol=1e-4) for q, h in zip('AB', hand(w))) for x, w in ((a, np.r_[[4] * 8, [2] * 8, [1] * 16]), (o, np.ones(32)))]; ok.append(not np.allclose(a['A'], o['A'], rtol=1e-3)); print('MIX SELFTEST', 'PASS' if all(ok) else 'FAIL', ok)
