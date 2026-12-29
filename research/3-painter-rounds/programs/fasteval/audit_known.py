"""lab fasteval audit_known.py: known-answer test of the calibration's own code path (the lead's audit, after the read; NOT a second read: no arm is scored, only made-up ones beside PUB, on altered copies of 12 stored feature files).
A made-up signal d (2 PUB sd along one random direction of the 168 features) is added to the letters' own pixels in the copies. Made-up arms = PUB's stored batch sums with the INK class moved by +d (EASIER: its batches teach the signal), by -d (REVERSED), or untouched (SAME).
"""
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import probe as Q, numpy as np
tmp = sys.argv[1]; os.makedirs(tmp, exist_ok=True); h = 'P4A'; M = np.load(Q.pinned(f'{Q.BIG}/M_PUB_511.npz')); S, BL = {}, {}; rng = np.random.default_rng(7); u = rng.normal(size=Q.NC); u /= np.linalg.norm(u)
def moved(A, B, d):
    """batch sums after the ink class is moved by d: with A = w1 M1 + w0 M0 and B = w1 s1 - w0 s0 (M[-1] = s), the ink part of the last column is (A[:, -1] + B) / 2"""
    e = np.append(d, 0.); s1 = (A[:, -1] + B) / 2; return A + np.outer(e, s1) + np.outer(s1, e) + s1[-1] * np.outer(e, e), B + s1[-1] * e
for bi, bb in enumerate(Q.BBS):
    A0, B0 = M['A'][bi], M['B'][bi]; mu, sd = Q.scale(A0.sum(0)); d = 2 * u * sd; fs = []; keep = set()
    for f in sorted(glob.glob(f'{Q.BIG}/F_{h}_{bb}_*.npz'))[:12]:
        with np.load(Q.pinned(f)) as q: X, t = q['X'].astype(np.float32), q['tag']
        own = (t[:, 0] >= 0) & (t[:, 1] == 0); X[own] += d.astype(np.float32); keep |= set(t[own, 0].tolist()); g = f'{tmp}/{os.path.basename(f)}'; np.savez(g, X=X, tag=t); fs.append(g)
    for n, k in (('PUB', None), ('EASIER', 1), ('REVERSED', -1), ('SAME', 0)):
        ab = [(A0[b], B0[b]) if k is None else moved(A0[b], B0[b], k * d) for b in range(Q.NBL)]; A, B = sum(a for a, _ in ab), sum(b for _, b in ab); W = np.array([Q.solve(A, B, mu, sd)] + [Q.solve(A - a, B - b, mu, sd) for a, b in ab]); ix = sorted(keep); s = Q.letter_scores(fs, W, 807)[:, ix]; S.setdefault(n, []).append(s[0]); BL.setdefault(n, [[] for _ in range(Q.NBL)]); [BL[n][b].append(s[1 + b]) for b in range(Q.NBL)]
    [os.remove(g) for g in fs]
S = {h: {n: np.array(v) for n, v in S.items()}}; BL = {h: {n: np.array(v) for n, v in BL.items()}}; pl = {h: np.arange(len(ix)).astype(str)}; gap, _ = Q.table(S, pl, BL); ok = []
print(len(ix), 'letters in 12 windows, 3 readers; level of PUB on the copies', S[h]['PUB'].mean(1).round(4))
for n, w in (('EASIER', 1), ('REVERSED', -1), ('SAME', 0)): g = gap(n, 'PUB', h); e = np.array(g['each']); c = bool((e > 0).all() if w == 1 else (e < 0).all() if w == -1 else np.abs(e).max() == 0); ok.append(c); print(f'{n} - PUB: {g["value"]:+.4f}, each reader {e.round(4)} -> {"as planted" if c else "WRONG"}')
print('KNOWN-ANSWER TEST', 'PASS' if all(ok) else 'FAIL')
