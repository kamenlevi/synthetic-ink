"""lab seen size9.py: how big is each change of round 9 (and round 4)? rms change of the picture inside the stroke, layers 4-13, as a share of the bare spot's own pattern (its spread inside the stroke). No reader. 40 used letters."""
import sys; W = sys.argv[1]; sys.argv = ['x', 'none']; exec(open(f'LABS/seen/code/{W}').read().rsplit("if __name__ ==", 1)[0])
S = side(); q = tabs(); R = []
for i in S.J[:40]:
    n, V, *_ = probes(S, i, q); D = dict(zip(n, V)); k = S.sd[i] <= -2; b = D['near'].astype(np.float32)[4:14][:, k]; own = np.sqrt(b.var(1).mean()); R.append([np.sqrt(((D[a].astype(np.float32)[4:14][:, k] - b) ** 2).mean()) / own for a in n])
m = np.median(R, 0); print(W, '| change as % of the bare spot\'s own pattern, median of 40 letters'); print('  ' + ' | '.join(f'{a} {100 * x:.0f}' for a, x in zip(n, m)))
