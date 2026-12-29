"""shift.py (lab inkspec for the lead 17:43:00, lab history's test 17:38:02): 0343P's 12 places, labels (ink and bare together) moved by -4..+4 px each way (step 1; then -16..+16, step 4) on the stored squares; no reader runs.
RULE before any number: a label 'lies wrong' if the shift that RALLP_S (three starts) likes best lifts OURREADER2_5001 at the same place by .05 or more, AND the other way round (best shift for Lector lifts RALLP_S by .05 or more), and both scores come above .55 there. The nine other places show how much such a search gives by chance."""
from where import *
W, S = Q.windows(), Q.squares(); k = [n for n, w in enumerate(W) if w['scroll'] == '0343P']; T, L = ranks(S3, W, S, None), ranks('OURREADER2_5001', W, S, None); P = {}
for n in k:
    w = W[n]; q = S[w['win']]; I, B = w['mask']('ink'), w['mask']('bare')
    def sc(X, dy, dx):
        a, b = (np.stack([np.roll(m, (dy, dx), (0, 1))[y:y + N, x:x + N] for y, x in q]) for m in (I, B)); f = np.isfinite(X[n]); return Q.auc(X[n], a & f, b & f)
    r = {d: np.array([[[sc(X, dy, dx) for dx in v] for dy in v] for X in (T, L)]) for d, v in (('4', range(-4, 5)), ('16', range(-16, 17, 4)))}; P.setdefault(w['place'], []).append(r)
print('place              windows | as it lies: RALLP_S Lector | -4..4: best shift by RALLP_S -> Lector gains; by Lector -> RALLP_S gains | the same, -16..16')
for p, R in P.items():
    o = f'{p:20s}{len(R):2d}'
    for d, v in (('4', list(range(-4, 5))), ('16', list(range(-16, 17, 4)))):
        m = np.mean([r[d] for r in R], 0); c = m[:, 4, 4]; a, b = (np.unravel_index(m[j].argmax(), m[j].shape) for j in (0, 1)); o += (f' | {c[0]:.3f} {c[1]:.3f}' if d == '4' else '') + f' | ({v[a[0]]:+d},{v[a[1]]:+d}) own {m[0][a] - c[0]:+.3f}, Lector {m[1][a] - c[1]:+.3f}; ({v[b[0]]:+d},{v[b[1]]:+d}) own {m[1][b] - c[1]:+.3f}, RALLP_S {m[0][b] - c[0]:+.3f}' + ('  LIES WRONG' if m[1][a] - c[1] >= .05 and m[0][b] - c[0] >= .05 and m[1][a] > .55 and m[0][b] > .55 else '')
    print(o)
print('SHIFT DONE', flush=True)
