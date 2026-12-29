"""'Use each bare spot less often' WITH the own-papyrus rule of today's list (the judge (44)) kept: every item stays in the very window it has today; only its spot inside that window is drawn anew. GEOMETRY ONLY. All items of a cell in one seeded random order, one crowding count; K draws (blank_for, 1,500 tries, items4L's number), the one with the fewest items already within 80 px; ties: the first. Item and halo unchanged, so no window, scroll, bin or dose moves: the papyrus can't come to differ with the label more than it does today.
Also printed: how many non-overlapping places (80 px apart) a window's letters could use at most, from greedy filling, so what crowding is forced by too little blank room.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import numpy as np, a3data as A, items3; from spread_items import near
if __name__ == '__main__':
    pack, split, root, c, ks = sys.argv[1:6]; P = items3.cg5.Pack(pack, int(c[0]), 'train'); I, _ = items3.load(f'{root}/ink_{c}', c); w = I[:, 6].astype(int); M = [items3.outline(P, r)[1] for r in I]; n = near(I[:, 6:9].astype(int)); f = lambda n: f'middle {np.median(n):.0f}, 99 % {np.percentile(n, 99):.0f}, most {n.max()}'; print(f'{c} today : within 80 px {f(n)}', flush=True)
    for K in map(int, ks.split(',')):
        rng = np.random.default_rng([2303, A.CELLS.index(c), K]); kept = {}; S = np.zeros((len(I), 3), int) - 1; S[:, 0] = w; none = 0
        for j in rng.permutation(len(I)):
            best = None; q = np.array(kept.get(w[j], [])).reshape(-1, 2)
            for _ in range(K):
                s = P.blank_for(M[j], rng, 1500, win=int(w[j]))
                if not s: continue
                u = int((np.abs(q - s[1:]).max(1) < 80).sum())
                if best is None or u < best[0]: best = (u, int(s[1]), int(s[2]))
                if u == 0: break
            if best is None: none += 1; best = (0, int(I[j, 7]), int(I[j, 8]))          # no spot in 1,500 tries: today's
            kept.setdefault(w[j], []).append(best[1:]); S[j, 1:] = best[1:]
        m = near(S); print(f'{c} K={K:3d}: within 80 px {f(m)} | kept at today\'s spot, none found: {none}', flush=True)
    u, k = np.unique(w, return_counts=True); room = []
    for a in u:
        j = np.flatnonzero(w == a); kept = []; miss = t = 0; rng = np.random.default_rng([2304, int(a)])
        while miss < 60:
            s = P.blank_for(M[j[t % len(j)]], rng, 1500, win=int(a)); t += 1
            if s and all(max(abs(s[1] - y), abs(s[2] - x)) >= 80 for y, x in kept): kept.append(s[1:]); miss = 0
            else: miss += 1
        room.append(len(kept))
    r = np.array(room); z = k / np.maximum(r, 1); o = np.argsort(-z)[:6]; print(f'{c} room: {r.sum()} separate places in {len(u)} windows for {len(I)} items = {len(I) / max(r.sum(), 1):.1f} each if spread evenly over all; fewest-room windows (items / places): ' + ', '.join(f'{k[i]}/{r[i]}' for i in o) + f' | items in windows with at least 20 items a place: {k[z >= 20].sum() / len(I):.2f}', flush=True)
