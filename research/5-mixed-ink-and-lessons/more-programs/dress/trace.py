"""trace.py: two 0841 windows (odd ones, the map comes from the even ones), the SAME patches before and after: ln change by wave, wanted against got; step by step (float, rounded, clipped)"""
import sys, json; sys.path.insert(0, '.'); import dress as D, own as O, numpy as np
J = json.load(open(f'{O.H}/sides.json'))['learn']; N = json.load(open(f'{O.A}/new0841a/names.json')); r = lambda: np.random.default_rng(5); d = [i for i in range(35) if N[i]['seg'] == 'PLACE' and i not in (26, 31)]; h = [q for k in ('ground', 'real') for q in J[k][:8]]; np.set_printoptions(precision=2, suppress=True, linewidth=170)
h1, d1 = D.stats([O.Win(*q) for q in h[::2]], r()), D.stats([O.Win('new0841a', i) for i in d[::2]], r()); L = lambda q: np.einsum('bazz->b', q['S']) / 51; print('donor', L(d1)); print('host ', L(h1)); print('wanted ln change', np.log(L(h1) / L(d1))); A = D.Dresser(d1, h1); G = np.linalg.eigvalsh(A.T); print('map, mean eigenvalue by wave', G.mean((1, 2)), 'x2 in ln', 2 * np.log(G.mean((1, 2))))
F = A.F; R, a = D.bins(256); print('field at waves, mean diagonal', [round(float(np.einsum('ijj->i', F[np.abs(R / 64 - m) < .01]).mean() / 17), 2) for m in D.MID])
for i in d[1::2][:2]:
    w = O.Win('new0841a', i); v = np.asarray(w.v)[:, :448, :448]; k4 = (w.bare4 & w.open4)[:112, :112]; box = np.array([[k4[y // 4:y // 4 + 16, x // 4:x // 4 + 16].all() for x in range(0, 384, 32)] for y in range(0, 384, 32)]); at = np.argwhere(box) * 32; q = A(v); print('window', i, len(at), 'patches; px at 0:', float((v == 0).mean().round(4)), 'px clipped to 1:', float((q == 1).mean().round(4)))
    def S(u):
        e = np.zeros(D.NB); n = 0
        for y, x in at: p = u[:, y:y + 64, x:x + 64].astype(np.float32); f = np.abs(np.fft.rfft2((p - p.mean((1, 2), keepdims=True)) * D.W2) / 64) ** 2; f = f.reshape(17, -1); e += [np.mean([(f[:, j] * D.MULT[j]).sum() / D.MULT[j].sum() / 17 for b_, a_ in [(b, 0), (b, 1), (b, 2)] for j in [D.IX[b_, a_]] if len(j)]) for b in range(D.NB)]
        return e / len(at)
    s0, s1 = S(v), S(q); print('  before', s0, '\n  after ', s1, '\n  got ln', np.log(s1 / s0))
