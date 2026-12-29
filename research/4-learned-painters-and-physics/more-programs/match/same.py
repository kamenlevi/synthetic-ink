""""""
import sys, glob; sys.path.insert(0, 'LABS/match/code'); from base import *; import read_clear as R, warnings; warnings.simplefilter('ignore')
a, b, s = sys.argv[1:4]
def ld(t): p = [np.load(f) for f in sorted(glob.glob(f'{HERE}/out/M{t}_{s}_*.npz'))]; Z = {k: np.concatenate([q[k] for q in p]) for k in p[0].files}; o = np.argsort(Z['idx']); return {k: v[o] for k, v in Z.items()}
X, Y = ld(a), ld(b); I = np.intersect1d(X['idx'], Y['idx'])
for t, Z in ((a, X), (b, Y)):
    m = np.isin(Z['idx'], I); z = {k: v[m] for k, v in Z.items()}; B = R.Boot(z['place']); g = [B(v[:, 0] - v[:, 4]) for v in R.props(z).values()]; g = [q for q in g if np.isfinite(q[3])]; print(s, 'version', t, 'letters', len(I), 'rows', len(g), 'hold 0:', sum(q[1] <= 0 <= q[2] for q in g), 'mean z2 %.2f' % np.mean([q[3] ** 2 for q in g]))
