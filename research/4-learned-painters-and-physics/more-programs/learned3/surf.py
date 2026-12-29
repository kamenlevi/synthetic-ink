"""lab learned3 surf.py: does real clear ink sit on a surface that wanders in depth? No fit, no reader. For every px of the stroke the column is smoothed (sigma 2.5 px in plane) and its steepest rise with depth in layers 2-14 is taken as the papyrus' written face; the column is then read at fixed distances from that face. The same rule on real letters and on bare spots, so what the rule itself does falls out.
"""
import sys; s = sys.argv[1]; sys.argv = ['x']; H3 = 'LABS/learned3'; sys.path.insert(0, 'LABS/match/code'); sys.path.insert(0, f'{H3}/code'); from base import *; import wide
S = Side(s); P = wide.paper(s); U = np.arange(-6, 7); O = {k: [] for k in ('up', 'down')}; SD = []; c = slice(24, 104)
for i in range(S.n):
    X = S.x(i); Y = np.stack([X[0], X[1], X[2], P[i]]).astype(np.float32)[:, :, c, c]; m = core(S.sd[i])[c, c]; r = {k: [] for k in O}; q = []
    for y in Y:
        v = np.stack([cv2.GaussianBlur(l, (0, 0), 2.5) for l in y]); d = v[2:] - v[:-2]; f = np.stack([l[m] for l in y]); f = f - f.mean()
        for k, a in (('up', d), ('down', -d)): z = a[2:13][:, m].argmax(0) + 3; q.append(z.std()); L = z[None] + U[:, None]; ok = (L >= 0) & (L <= 16); g = np.take_along_axis(f, np.clip(L, 0, 16), 0); r[k].append((g * ok).sum(1) / np.maximum(ok.sum(1), 1))
    for k in O: O[k].append(np.stack(r[k]))
    SD.append(q)
import grain as Q; boot = Q.mine('judge').boot; pl = S.place; SD = np.array(SD)
print(f'side {s}: the face wanders inside one stroke by (sd, layers): real {np.median(SD[:, 0]):.1f}, near bare {np.median(SD[:, 2]):.1f}')
for k in O:
    F = np.stack(O[k]); g = lambda v: ' '.join('%+5.1f' % x for x in v); se = lambda a: np.std([a[pl == p].mean(0) for p in np.unique(pl)], 0) / len(np.unique(pl)) ** .5
    print(f' face = steepest {k}: distance from the face -6..+6 | real - near bare', g((F[:, 0] - F[:, 1]).mean(0)), '| error', g(se(F[:, 0] - F[:, 1])), '\n   near bare itself', g(F[:, 1].mean(0)), '| paint - near', g((F[:, 3] - F[:, 1]).mean(0))); print('   judge on these 13:', ' | '.join(f'{t} %.3f [%.3f, %.3f]' % boot(Q.scores(F[:, a], F[:, b], F[:, 1:3].reshape(-1, 13), pl), pl) for a, b, t in ((1, 0, 'REAL against near bare'), (3, 0, 'REAL against paint'))))
