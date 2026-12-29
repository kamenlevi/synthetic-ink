"""lab endless variety.py: how many truly different letters do N real ones give? No reader, no papyrus px: outlines and pieces only.

INK: every made letter = the set of 4 x 4 px cells of donor ink it holds. Shared = the largest part of its ink that lies in ONE earlier letter. OUTLINE: best overlap (IoU, moved by up to 12 px) with any earlier outline; beside it the same among the real letters."""
import sys, time; import numpy as np, cv2, join as J
n, sec = int(sys.argv[1]), float(sys.argv[2]); M = J.Maker(); g = np.random.default_rng(942000)
if len(sys.argv) > 3:
    q = np.sort(g.permutation(M.n)[:int(sys.argv[3])])
    for a in ('idx', 'win', 'place', 'yx', 'w', 'sd', 'sd4'): setattr(M, a, getattr(M, a)[q])
    M.n = len(q)
t0 = time.process_time(); C, O, NP, donors = [], [], [], []; use = np.zeros((M.n, 60, 60), int); small = lambda m: cv2.resize(m.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
for k in range(n):
    if time.process_time() - t0 > sec: break
    sd, _ = M.shape(g); P, U = M.cover(sd, g); c = set(); free = sd <= 0; NP.append(len(P)); donors.append(len({p[0] for p in P}))
    for i, y, x, f, A in P:
        a = A & free; free &= ~A; yy, xx = np.nonzero(a); yy, xx = yy + y, xx + x; yy, xx = (239 - yy if f & 1 else yy), (239 - xx if f & 2 else xx); z = np.unique(i * 3600 + yy // 4 * 60 + xx // 4); c.update(z.tolist())
    z = np.fromiter(c, int); use.ravel()[z] += 1; C.append(z); O.append(small(sd <= 0))
def shared(C):
    last = {}; o = []
    for k, z in enumerate(C):
        cnt = {}
        for v in z.tolist():
            for e in last.get(v, ()): cnt[e] = cnt.get(e, 0) + 1
            last.setdefault(v, []).append(k)
        o.append(max(cnt.values(), default=0) / max(len(z), 1))
    return np.array(o)
def iou(Q):
    Q = np.array(Q); o = np.zeros(len(Q)); s = Q.sum((1, 2)); F = np.fft.rfft2(np.pad(Q, ((0, 0), (0, 32), (0, 32)))); d = [(a % 64, b % 64) for a in range(-3, 4) for b in range(-3, 4)]
    for k in range(1, len(Q)): c = np.fft.irfft2(F[k] * F[:k].conj(), s=(64, 64)); m = np.max([c[:, a, b] for a, b in d], 0); o[k] = (m / (s[k] + s[:k] - m)).max()
    return o
S, U_ = shared(C), iou(O); N = len(C); real = [small(M.sd[i][56:184, 56:184] <= 0) for i in range(min(M.n, N))]; R = iou(real); ink = int(sum((cv2.resize((d <= 0).astype(np.float32), (60, 60), interpolation=cv2.INTER_AREA) > .5).sum() for d in M.sd)); per = np.mean([len(z) for z in C]); print(f'{M.n} real letters -> {N} made in {time.process_time() - t0:.0f} core s; pieces a letter {np.mean(NP):.1f}, different donors {np.mean(donors):.1f}'); print(f'ink stock {ink} cells of 4 x 4 px, a made letter holds {per:.0f}: the whole stock is worth {ink / per:.0f} letters without using any ink twice; used so far {(use > 0).sum() / ink:.0%}, busiest cell {use.max()} times')
for m in [v for v in (50, 100, 200, 400, 800, 1600) if v < N] + [N]: q = slice(m // 2, m); print(f'letters {m // 2} to {m}: ink shared with the nearest earlier one, mean {S[q].mean():.0%}, over half of it: {(S[q] > .5).mean():.0%} | outline overlap with the nearest, mean {U_[q].mean():.2f}, over .8: {(U_[q] > .8).mean():.0%}' + (f' | real letters {R[q].mean():.2f}, {(R[q] > .8).mean():.0%}' if m <= len(R) else ''))
