"""(201) 461ff264 prep: FE3's host-context share q with the donor-label FRAGMENTS counted as context, on seed 511's training draws (300 pairs = 600 views, rng([seed, 8686, k, 0])), train3arms15's FE3 mode,
no neighbours added. Per view: main = the largest 8-connected component of K (ink.K's role); fragments = K minus main; context = host real ink (box > 0, != 255) outside main dilated 5x5 inside canvas(main),
OR any fragment pixel. Prints q_old (host only, the pinned CTX_Q's measure, on main's canvas), q_frag, the share of views with fragments, and p = (.44 - q) / ((1 - q) x .897) for q_frag.
"""
import sys, json, argparse, os, numpy as np, cv2; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import train3arms15 as Q
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'cell', 'seed', 'n', 'out')]; a = p.parse_args(); s, n = int(a.seed), int(a.n); s == 511 or sys.exit('seed 511 only')
cg5, px, a2, run = Q.A.frozen(); Q.stem3.add(px, a2); cv2.setNumThreads(2); S = json.load(open(a.split))
D, TU, W, src, ink = Q.T3.world(argparse.Namespace(pack=a.pack, split=a.split, ink=a.ink), px, a2, a.cell, s, S, True); seed = Q.M.ts(a.cell, s)
Q.CTX_Q = Q.CTX_T; Q.MODE = 'FE3'; Q.LOG = []; pl = Q.swapped(Q.L.pool0('S', a2, px, D, TU, W, a.cell, s, src, ink), ink, px, seed)
for k in range(n): pl.duo(np.random.default_rng([seed, 8686, k, 0]))
H_, F_, C_, NP = [], [], [], []
for e in Q.LOG:
    box = np.asarray(e['box'])
    for K in (np.asarray(e['Ka'], bool), np.asarray(e['Kb'], bool)):
        nl, lab, st, _ = cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8); mi = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); main = lab == mi; fr = K & ~main
        host = bool((((box > 0) & (box != 255)) & ~cv2.dilate(main.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~K & Q.canvas(main)).any())
        H_.append(host); F_.append(bool(fr.any())); C_.append(host or bool(fr.any())); NP.append(nl - 1)
q0, qf = float(np.mean(H_)), float(np.mean(C_)); O = dict(views=len(C_), q_host_main=q0, q_frag=qf, share_with_fragments=float(np.mean(F_)), mean_parts=float(np.mean(NP)), p_old=(.44 - .13) / ((1 - .13) * .897), p_frag=(.44 - qf) / ((1 - qf) * .897) if qf < .44 else 0.0, code=Q.A.md5f(Q.__file__), me=Q.A.md5f(os.path.abspath(__file__)))
[print(f'{k_}: {v}') for k_, v in O.items()]; json.dump(O, open(a.out, 'w'), indent=1)
