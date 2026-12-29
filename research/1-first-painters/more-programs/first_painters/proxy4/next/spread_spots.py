"""Using each bare spot less often: a trial of the rule, GEOMETRY ONLY (no brightness, no label but 'fully blank', no reader). For 5,120 items a cell, letters in seeded random order: draw K allowed spots (today's own draw, P.blank_for, the same windows and weights) and take the one with the fewest items already within 80 px in the same window; ties: the first drawn. K = 1 is the plain draw.
Printed: items within 80 px of an item (itself included), middle / 99 % / most; the share of the busiest window; today's item list counted the same way.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import numpy as np, a3data as A, items3
def near(S):
    S = np.array(S); n = np.zeros(len(S), int)
    for w in np.unique(S[:, 0]): i = np.flatnonzero(S[:, 0] == w); q = S[i, 1:]; n[i] = (np.abs(q[:, None] - q[None]).max(-1) < 80).sum(1)
    return f'items within 80 px: middle {np.median(n):.0f}, 99 % {np.percentile(n, 99):.0f}, most {n.max()} | windows {len(np.unique(S[:, 0]))}, busiest holds {np.unique(S[:, 0], return_counts=True)[1].max() / len(S):.3f}'
if __name__ == '__main__':
    pack, split, root, d = sys.argv[1:5]; sp = json.load(open(split)); J = json.load(open(f'{d}/LETTERS.json'))['letters']
    for c in A.CELLS:
        P = items3.cg5.Pack(pack, int(c[0]), 'train'); ok = np.isin(P.names, sp['cells'][c]['train']); fr = np.array([1 - b[::8, ::8].mean() for b in P.bad]) ** 2 * ok; P.pw = fr / fr.sum(); L = [x for x in J if x['f'].startswith(c + '_')]; M = [np.load(f"{d}/{x['f']}")['M'] for x in L]; I, _ = items3.load(f'{root}/ink_{c}', c); print(f'{c}: {len(L)} letters, {int(ok.sum())} windows\n  today   {near([(int(r[6]), int(r[7]), int(r[8])) for r in I])}', flush=True)
        for K in (1, 8, 24):
            rng = np.random.default_rng([2226, A.CELLS.index(c), K]); kept = {}; out = []; miss = 0
            for t in range(5120):
                m = M[rng.integers(len(M))]; best = None
                for _ in range(K):
                    s = P.blank_for(m, rng, 400)
                    if not s: continue
                    q = kept.get(int(s[0])); u = 0 if not q else int((np.abs(np.array(q) - (s[1], s[2])).max(1) < 80).sum())
                    if best is None or u < best[0]: best = (u, int(s[0]), int(s[1]), int(s[2]))
                    if u == 0: break
                if best is None: miss += 1; continue
                kept.setdefault(best[1], []).append(best[2:]); out.append(best[1:])
            print(f'  K = {K:2d}  {near(out)} | no spot found {miss}', flush=True)
