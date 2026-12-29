"""teach.py (lab endless, the test page): do new letters built out of real ink TEACH a reader, beside the same letters at their own place, moved whole, and none? Training only, on half P4A of Paris 4 (kit_P4B). Nothing is scored here.
lab moveteach's mt.py does everything (imported, never edited): start readers, public crops, optimiser, steps. New is run E and these kinds of crops, 8 pairs a step:
  NEW    a new outline filled with pieces of real strokes (join2.py, HOW), on a new bare spot, called ink
  NEWB   its bare twin (same outline, pieces' shapes, own cuts) on ANOTHER new bare spot, called bare
  NEWT   the same bare twin on NEW's spot, called ink
arms: NONE (mt.py's own, same rows and draws: if its weights equal lab moveteach's byte for byte, their OWN551 and MNEW551 stand beside mine) | NEW551 = NEW + NEWB | NEWT551 = NEWT + NEWB | MIX551 = pairs 0-3 OWN551, pairs 4-7 NEW551
"""
import os, sys, time, hashlib
LB = 'LABS/'; H = f'{LB}/endless'; sys.path[:0] = [f'{H}/code', f'{LB}/moveteach/code']
import numpy as np, cv2, mt as T, join2 as J
O = T.O; NP, N = T.NP, T.N; MT = '9fa89bde'; HOW = dict(cap=24, fine=1.)          # reach of a piece, blend of the finest pattern: chosen after SEE3, before the first step
O.md5f(T.__file__).startswith(MT) or sys.exit('REFUSED: mt.py changed'); JOIN = O.md5f(J.__file__); T.__file__ = os.path.abspath(__file__); T.CKPT = 'DISK/LAB_ENDLESS_ckpt'
ARMS = ('NONE', 'NEW551', 'NEWT551', 'MIX551'); T.RUNS['E'], T.KINDS['E'] = ARMS, {40: ('bare', 'pasted'), 551: ('own', 'bare')}; ROWS = ((40, 'bare'), (40, 'pasted'), (551, 'own'), (551, 'bare'), (551, 'NEW'), (551, 'NEWB'), (551, 'NEWT')); T.INK = lambda k: int(k not in ('bare', 'pasted', 'NEWB')); _lay = T.layout


def layout(run):
    if run != 'E': return _lay(run)
    at = {q: 16 + NP * i for i, q in enumerate(ROWS)}; two = lambda a, b, p=range(NP): [at[q] + j for j in p for q in (a, b)]; own, new = ((551, 'own'), (551, 'bare')), ((551, 'NEW'), (551, 'NEWB'))
    S = dict(NONE=two((40, 'bare'), (40, 'pasted')), NEW551=two(*new), NEWT551=two((551, 'NEWT'), new[1]), MIX551=two(*own, range(4)) + two(*new, range(4, 8))); return at, None, {a: list(range(16)) + v for a, v in S.items()}, 16 + NP * len(ROWS)


T.layout = layout


class Mix(T.Mix):
    def __init__(s, *a, **k): super().__init__(*a, **k); s.M = J.Maker(); s.mark = hashlib.md5((s.mark + JOIN + str(HOW)).encode()).hexdigest()

    def fresh(s, k, j):
        """-> new outline, letter of joined pieces on spot 1, twin on spot 2, twin on spot 1, their scales; two spots at two places, no piece from either"""
        M = s.M; r = np.random.default_rng([941000, s.seed, k, j]); sd, src = M.shape(r); R = sd < J.RIM; spot = []
        for _ in range(400):
            v, y, x = M.bare_at(int(r.integers(len(M.wins))), R, 0, r); X = M.px(v, y, x, 0)
            if (X > 0).all() and all(M.wplace[v] != M.wplace[q[0]] for q in spot): spot.append((v, y, x, X))
            if len(spot) == 2: break
        else: raise AssertionError('no two bare spots')
        pl = [M.wplace[q[0]] for q in spot]; P, U = M.cover(sd, r, min(40, HOW['cap']), pl, cap=HOW['cap']); q1, q2 = (M.q[q[0]] for q in spot); I, B, bp = [], [], []
        for p in P: w = M.w[p[0]]; y, x = M.corner(p); I.append(M.scale(M.px(w, y, x, p[3]), w, q1)); v, a, b, z = M.bare_px(w, p[4], p[3], r, avoid=pl); bp.append(M.wplace[v]); B.append(M.scale(z, v, q1))
        A = [p[4] for p in P]; (Ci, Li), (Cb, Lb) = M.join(I, A, fine=HOW['fine']), M.join(B, A, fine=HOW['fine']); C2 = (Cb - q1[0]) / q1[1] * q2[1] + q2[0]; K = (sd <= 0) & (Li >= 0) & (Lb >= 0); s.last = dict(outline=[M.place[i] for i in src], pieces=[M.place[p[0]] for p in P] + bp, hosts=pl, letters=[int(p[0]) for p in P], area=[int((L_ == j).sum()) for j in range(len(P)) for L_ in [np.where(sd <= 0, Li, -1)]]); f = lambda q: tuple(float(v) for v in q)
        return K, sd, M.lay(spot[0][3], Ci, Li, sd), M.lay(spot[1][3], C2, Lb, sd), M.lay(spot[0][3], Cb, Lb, sd), f(q1), f(q2), spot

    def views(s, n, k, j):
        o, K, seen = super().views(n, k, j)
        if s.run == 'E' and n == 551: Kn, _, a, b, t, q1, q2, _ = s.fresh(k, j); o.update(NEW=(a, q1, Kn), NEWB=(b, q2, Kn), NEWT=(t, q1, Kn))
        return o, K, seen


T.Mix = Mix


def test():
    ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); m = Mix(511, O.Nothing(), O.bare_rule(), None, 'E'); at, _, S, rows = m.lay; t0 = time.process_time(); D = []
    for k in range(3):
        for j in range(NP): K, sd, a, b, t, q1, q2, sp = m.fresh(k, j); h1, h2 = (np.moveaxis(q[3], -1, 0) for q in sp); far = sd >= J.RIM; L = m.last; D.append(((a[:, far] == h1[:, far]).all() and (b[:, far] == h2[:, far]).all() and (t[:, far] == h1[:, far]).all(), not set(L['pieces']) & set(L['hosts']), L['hosts'][0] != L['hosts'][1], K.sum() / max((sd <= 0).sum(), 1) > .95, (a[:, K] != t[:, K]).mean() > .5))
    dt = (time.process_time() - t0) / 24; [say(t, all(d[i] for d in D)) for i, t in enumerate(('6 px outside the outline the papyrus is untouched', "no piece comes from either spot's place", 'the two spots lie at two places', 'over 95 % of the outline carries a label', 'letter and twin on the same spot differ'))]
    X, L = m.at(1); X2, L2 = O.From(m, 1).at(0); say('all px finite, same batch when made again', np.isfinite(X).all() and (X == X2).all() and (L == L2).all()); say(f'{rows} rows, whole slices of 8', len(X) == rows and rows % 8 == 0)
    for a, r in S.items(): i, z = L[r[16:]][::2], L[r[16:]][1::2]; say(f'{a}: view 0 {"bare" if a == "NONE" else "ink"} only, view 1 bare only', len(r) == 32 and set(np.unique(i)) <= {0 if a == 'NONE' else 1, 255} and set(np.unique(z)) <= {0, 255} and (i != 255).any((1, 2)).all() and (z != 255).any((1, 2)).all())
    print(f'{dt:.2f} core s a new letter with twin; {sum(ok)} of {len(ok)} PASS; peak MB', O.small(99999)); sys.exit(0 if all(ok) else 1)


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'test': test()
    elif c == 'speed': m = Mix(511, O.Nothing(), O.bare_rule(), None, 'E'); m.at(0); t = time.process_time(); [m.at(k) for k in range(1, int(sys.argv[2]) + 1)]; print(f'{(time.process_time() - t) / int(sys.argv[2]):.2f} core s a batch')
    elif c == 'neff':          # the lead 22 Dec 12:49: how many equal letters are the ink crops worth, how often comes the most used one
        m = Mix(511, O.Nothing(), O.bare_rule(), None, 'E'); u = np.zeros(m.M.n); q = int(sys.argv[2])
        for k in range(q): m.fresh(k // NP, k % NP); [u.__setitem__(i, u[i] + a) for i, a in zip(m.last['letters'], m.last['area'])]
        own = np.array([(d <= 0).sum() for d in m.M.sd]); r = u / own; big = 8000 / q; print(f'{q} made letters: their ink is worth {u.sum() ** 2 / (u ** 2).sum():.0f} equal real letters of {m.M.n}; in all 8,000 each px of real ink comes {r.mean() * big:.1f} times on average, of the most used letter {r.max() * big:.0f} times (stretched from {q}, so the top is too high)')
    elif c == 'train': T.train('E', *sys.argv[2:8])
    else: sys.exit('test | speed N | neff N | train START K DEV OUT MINUTES DIR')
