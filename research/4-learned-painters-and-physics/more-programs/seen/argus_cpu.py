""""""
import sys, hashlib; step, start = int(sys.argv[1]), int(sys.argv[2]); F = 'LABS/seen/code/argus.py'; s = open(F).read(); assert hashlib.md5(s.encode()).hexdigest() == '957db112d78d09808968e493e6203753'
ARMS = ('near', 'own', 'paint1', 'paint3', 'paint10')          # one crop at a time: batches of 2 took 5.6 GB
def r(a, b):
    global s; assert s.count(a) == 1, a; s = s.replace(a, b)
r("J = S.J[:120]; J = J[::20] if dry else J", f"J = S.J[:120][{start}::{step}]"); r("if n not in full]; v = sv", f"if n in {ARMS}]; v = sv"); r("f'{ROOT}/out/ARGUS_R1.npz'", f"f'{{ROOT}}/out/ARGUS_CPU_{start}.npz'"); r("""assert '[the checker]' in t and 'PASS' in t and md5f(f'{HRE}/code/argus.py') in t, 'REFUSED: no PASS on file'""", "pass"); r("range(0, len(use), 4)", "range(0, len(use), 1)"); r("use[b:b + 4]: c0", "use[b:b + 1]: c0"); r("zip(use[b:b + 4], u)", "zip(use[b:b + 1], u)")
sys.argv = ['argus', 'run', 'cpu']; exec(s.rsplit("if __name__ ==", 1)[0]); go('cpu', False)
A, B = np.load(f'{ROOT}/out/ARGUS_R1.npz'), np.load(f'{ROOT}/out/ARGUS_CPU_{start}.npz'); nA, nB = [str(x) for x in A['names']], [str(x) for x in B['names']]; row = [list(A['idx']).index(i) for i in B['idx']]; d = np.abs(A['r'][row][:, [nA.index(x) for x in nB]] - B['r']).max(-1)
print('letters', len(row), 'arms', nB, '| largest difference card - processor per arm', dict(zip(nB, d.max(0).round(6))), '| letter-arms off by more than .01:', int((d > .01).sum()), 'of', d.size)
