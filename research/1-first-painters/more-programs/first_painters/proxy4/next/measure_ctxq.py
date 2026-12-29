"""CTX_Q for FE2 ((189) 2 (4)): the share of FE2's painted letters whose K canvas (bbox +- 24 px) already holds host real ink (window label > 0 and != 255, the label being a component-ID map;
5 x 5-dilated K excluded, as BASICS' real measure), on TRAINING draws of seed 511 (the gate reads seed 512), with no neighbours added (CTX_Q set to CTX_T, so the add probability is 0).
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms12 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('CTX_Q is measured on seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
Q.CTX_Q = Q.CTX_T; Q.MODE = 'FE2'; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
H = []
for e in Q.LOG:
    len(e['NB']) == 0 or sys.exit('a neighbour was added with the add probability 0')
    for K in (e['Ka'], e['Kb']):
        oth = ((e['box'] > 0) & (e['box'] != 255)) & ~cv2.dilate(K.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool); H.append(bool((Q.canvas(K) & oth).any()))
q = float(np.mean(H)); se = float(np.sqrt(q * (1 - q) / len(H))); print(f'CTX_Q (seed {s}, {len(H)} painted letters, host real ink in the K canvas): {q:.4f} (SE {se:.4f}); add probability (.44 - q) / (1 - q) = {(Q.CTX_T - q) / (1 - q):.4f}', flush=True)
json.dump(dict(q=q, se=se, n=len(H), seed=s, code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__))), open(a.out, 'w'), indent=1)
