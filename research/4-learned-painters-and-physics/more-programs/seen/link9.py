"""lab seen link9.py: is version 9's ADDED pattern drawn layer by layer? No reader. 60 used letters: correlation of the fine pattern (under 2 px) of layer l with layer l+1, inside the stroke: of the bare spot, of the real letter, of version 9's change alone, and of that change with the bare spot's own fine pattern in the same layer."""
import sys; sys.argv = ['x', 'none']; exec(open('LABS/seen/code/cuts.py').read().split("if __name__ ==")[0])
from scipy.ndimage import gaussian_filter
S = side(); q = tabs(); f = lambda v: v.astype(np.float32) - gaussian_filter(v.astype(np.float32), (0, 2, 2)); out = []
for i in S.J[:60]:
    n, V, *_ = crops(S, i, q, 1); D = dict(zip(n, V)); k = S.sd[i] <= -2; c = lambda a, b: np.corrcoef(a[k], b[k])[0, 1]; N, R, Pn = D['near'].astype(float), D['real'].astype(float), D['paint1'].astype(float); d = Pn - N; fN, fR, fD = f(N), f(R), f(d); out.append([[c(x[l], x[l + 1]) for l in range(4, 13)] for x in (fN, fR, fD)] + [[c(fD[l], fN[l]) for l in range(4, 13)], [c(f(Pn)[l], fN[l]) for l in range(4, 13)]])
o = np.array(out).mean(0); print('60 used letters, layers 4..12 with the next one')
for a, r in zip(('bare spot', 'real letter', "version 9's change alone", "its change with the bare spot's own pattern, same layer", "painted papyrus with the bare spot, same layer"), o): print(f'  {a:58s}', ' '.join(f'{x:+.2f}' for x in r), f'| mean {r.mean():+.2f}')
