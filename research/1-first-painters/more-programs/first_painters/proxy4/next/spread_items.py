"""'Use each bare spot less often' on today's OWN items (the test rules points 6 and 7). GEOMETRY ONLY. Every item keeps its letter, its crop and its own halo (items3.outline); only its bare spot is drawn anew, by items3's own draw (windows by blank area squared, the letter's own window left out, blank_for with 4,000 tries).
ALL ITEMS OF A CELL GO IN ONE SEEDED RANDOM ORDER with one crowding count, so no bin or dose comes last. K draws; the spot with the fewest items already within 80 px is taken; ties: the first. K = 1 = today's law.
Printed: items within 80 px (middle / 99 % / most), busiest window; by size of halo; mean blank share of the chosen windows per strength bin and per dose step beside the whole cell's, with the 95 % range of that difference over 2,000 random re-labellings of the items (so: does the papyrus differ with the label?).
"""
import json, os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import numpy as np, a3data as A, items3
def near(S):
    n = np.zeros(len(S), int)
    for w in np.unique(S[:, 0]): i = np.flatnonzero(S[:, 0] == w); q = S[i, 1:]; n[i] = (np.abs(q[:, None] - q[None]).max(-1) < 80).sum(1)
    return n
def show(tag, S, I, share):
    n = near(S); h = I[:, 10]; Q = np.quantile(h, [0, .5, .75, 1]); v = share[S[:, 0]]; r = np.random.default_rng(7); print(f'{tag} within 80 px: middle {np.median(n):.0f}, 99 % {np.percentile(n, 99):.0f}, most {n.max()} | windows {len(np.unique(S[:, 0]))}, busiest {np.unique(S[:, 0], return_counts=True)[1].max() / len(S):.3f} | middle by halo: smaller half {np.median(n[h <= Q[1]]):.0f}, next quarter {np.median(n[(h > Q[1]) & (h <= Q[2])]):.0f}, largest quarter {np.median(n[h > Q[2]]):.0f}'); out = []
    dose = np.searchsorted([items3.QUOTA[d][0] for d in A.DOSES], np.arange(len(I)), side='right'); step = np.zeros(len(I), int)
    for k, d in enumerate(A.DOSES): step[items3.prefix(I, d)] = np.maximum(step[items3.prefix(I, d)], len(A.DOSES) - k)
    for nm, lab in (('bin', I[:, 0]), ('dose step', len(A.DOSES) - step)):
        for g in np.unique(lab): m = lab == g; d = v[m].mean() - v.mean(); z = np.array([v[r.permutation(len(v))[:m.sum()]].mean() for _ in range(2000)]) - v.mean(); lo, hi = np.percentile(z, [2.5, 97.5]); out.append(f"{nm} {g} ({m.sum()}) {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{'' if lo <= d <= hi else ' DIFFERS'}")
    print(f'      blank share of windows, cell {v.mean():.4f}; minus cell, range by luck: ' + ' | '.join(out), flush=True)
if __name__ == '__main__':
    pack, split, root, c, ks = sys.argv[1:6]; sp = json.load(open(split)); P = items3.cg5.Pack(pack, int(c[0]), 'train'); ok = items3.half(P, sp['cells'][c]['train']); share = np.array([1 - b[::4, ::4].mean() for b in P.bad]); fr = share ** 2 * ok; I, _ = items3.load(f'{root}/ink_{c}', c); show(f'{c} today ', I[:, 6:9].astype(int), I, share)
    for K in map(int, ks.split(',')):
        t = time.time(); rng = np.random.default_rng([2300, A.CELLS.index(c), K]); kept = {}; S = np.zeros((len(I), 3), int) - 1; none = 0
        for j in rng.permutation(len(I)):
            M = items3.outline(P, I[j])[1]; p = fr.copy(); p[I[j, 3]] = 0; P.pw = p / p.sum(); best = None
            for _ in range(K):
                s = P.blank_for(M, rng, 4000)
                if not s: continue
                q = kept.get(int(s[0])); u = 0 if not q else int((np.abs(np.array(q) - (s[1], s[2])).max(1) < 80).sum())
                if best is None or u < best[0]: best = (u, *map(int, s))
                if u == 0: break
            if best is None: none += 1; continue
            kept.setdefault(best[1], []).append(best[2:]); S[j] = best[1:]
        g = S[:, 0] >= 0; show(f'{c} K={K:3d}', S[g], I[g], share); print(f'      no spot found {none} | {time.time() - t:.0f} s', flush=True)
