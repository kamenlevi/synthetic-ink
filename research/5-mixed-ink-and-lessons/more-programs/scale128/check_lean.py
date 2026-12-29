"""check_lean.py (lab scale128): score_big1.py's steps 'check' and 'here' with little memory, for BIG1's maps. score_big1.py d994c042 and bigmap.py c94ffe6c stay byte for byte; the only difference is how this processor computes: lab firstink's lean3d.py (the same 3D sums, layer by layer) and 2 crops a pass in place of 45. Without it the 107 M reader needs far more than 4.5 GB here. The answers agree to rounding (test), and the step's own bar is .001 of a chance of ink. No label, no letter, no score.
  check OUT LOOK HOME READER START WEIGHTS | here LOOK HOME READER START WEIGHTS W.. | test"""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['DEV'] = 'cpu'; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, score_real1s as N, score_big1 as S
def cmd_test():
    import bigmap as M, big1 as B, lean3d, resource; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); R2, px, a2, torch = B.Q.frozen(); M.exact(torch); g = np.random.default_rng(4); v = g.integers(60, 200, (17, 1024, 1024)).astype(np.uint8); P = np.zeros((1024, 1024), bool); P[300:460, 200:420] = True; B.KB.NET['D'] = lambda: B.KB.Reader(48, 2); A = {}
    for k in (None, 'D'):
        n = B.reader(px, a2, 5, k, torch); k and torch.nn.init.normal_(n.addon.o.weight, 0, .1); n = n.eval(); a = M.answers(n, v, (120., 40.), P, 'cpu', torch, B.KB, bs=5); A[k] = (n, a)
    N.lean()
    for k in (None, 'D'): n, a = A[k]; b = M.answers(n, v, (120., 40.), P, 'cpu', torch, B.KB); d = S.near(a, b); say(f"{'the small reader' if k is None else 'a small stand-in for the big one'}: same px looked at, largest difference of a chance of ink {d:.1e}", d <= 1e-5)
    say('score_big1.py and bigmap.py are the checked ones', S.md5(S.__file__) == 'd994c042e64d3d1a8274a5ac5625ff4a' and S.md5(M.__file__) == 'c94ffe6c01896c7498ab19456aad4d5e'); print(f'{sum(ok)} of {len(ok)} PASS, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': cmd_test() if sys.argv[1] == 'test' else dict(check=N.cmd_check, here=N.cmd_here)[sys.argv[1]](*sys.argv[2:])
