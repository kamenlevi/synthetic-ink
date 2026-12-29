"""self-test of mill.py: the rules a made letter must keep, each asked of the papyrus itself or of the recipes, not of the planner's own counts"""
import sys, time, mill as M, numpy as np
ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); B = M.Bank(); P = M.Plan(B, 7); Q = M.Paint(B); R = [P.next() for _ in range(60)]; N, E, D = M.N, M.E, M.D
# ledger recounted from the recipes alone
use = np.zeros(B.ink.shape, np.uint8); low = []
for r in R:
    sd = np.pad(M.signed(np.unpackbits(r['K']).reshape(N, N)), E, constant_values=99.)
    for w, y, x, f, v, by, bx, cy, cx, A in r['pieces']: A = np.unpackbits(A)[:D * D].reshape(D, D) > 0; q = (w, slice(y - E, y + E + 1), slice(x - E, x + E + 1)); t = sd[cy:cy + D, cx:cx + D]; k = M.turn(A & (t < M.RIM), f) & B.ink[q]; use[q] += k; b = M.turn(A, f); low.append(B.ink[v, by - E:by + E + 1, bx - E:bx + E + 1][b].sum())
say(f'the recipes alone give the same ledger; no ink px comes twice in {len(R)} letters (most {use.max()})', (use == P.use).all() and use.max() == 1); say("no ink under the twins' papyrus", max(low) == 0)
pl = lambda w: B.pl[w]; say("no piece, inked or bare, from either host's place; the two hosts lie at two places", all(pl(r['hosts'][0][0]) != pl(r['hosts'][1][0]) and all(pl(w) not in (pl(r['hosts'][0][0]), pl(r['hosts'][1][0])) for p in r['pieces'] for w in (p[0], p[4])) for r in R))
far = seen = lab = 0; gap = []
for r in R[:20]:
    a, b, q1, q2, K = Q.quick(r); o = np.unpackbits(r['K']).reshape(N, N) > 0; sd = M.signed(o); H = [np.asarray(B.V[h[0], :, h[1]:h[1] + N, h[2]:h[2] + N]) for h in r['hosts']]; F = sd >= M.RIM; far += (a[:, F] == H[0][:, F]).all() and (b[:, F] == H[1][:, F]).all(); seen += (a > 0).all() and (b > 0).all(); lab += K.sum() / o.sum() > .95; gap.append((a[:, K] != H[0][:, K]).mean())
say('from 6 px outside the outline on the papyrus is untouched', far == 20); say('no black px anywhere', seen == 20); say('over 95 % of the outline is labelled', lab == 20); say(f'inside the outline the papyrus is new ({np.mean(gap):.0%} of px differ from the host)', min(gap) > .8)
# one real stroke cut in overlapping pieces and joined again must come back
z = None
for w in range(B.n):
    y, x = np.nonzero(B.ink[w, 200:800:8, 200:800:8])
    if len(y) > 200: y, x = 200 + 8 * int(y[len(y) // 2]), 200 + 8 * int(x[len(x) // 2]); break
X, A, at = [], [], []; c0 = N // 2
for a, b in ((-20, -20), (-20, 20), (20, -20), (20, 20), (0, 0)): X.append(Q.px(w, y + a, x + b, 0, E + M.PAD)); A.append(M.DISK); at.append((c0 + a - E, c0 + b - E))
C, L = Q.fast(X, A, at); T = Q.px(w, y, x, 0, c0)[:N, :N]; k = L >= 0; d = np.abs(np.clip(np.rint(C), 0, 255) - T)[k].max(); say(f'a stroke cut into {len(set(L[k].tolist()))} pieces and joined again is the same stroke (largest gap {d:.1f} grey)', d <= 2)
P2 = M.Plan(B, 7); say('the same seed gives the same recipes', all(repr(P2.next()) == repr(r) for r in R[:12])); e = max(r['empty'] for r in R); say(f'outlines filled (at most {e} px empty)', e < 60)
print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(not all(ok))
