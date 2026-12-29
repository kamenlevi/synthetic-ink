"""who_is_letter.py SIDE N: in the painter's draws, how often is the piece the test takes as the letter (the largest) NOT the donor but its neighbour, and what do those letters look like? Donors only; report-only."""
import sys, os, json, re; s, N = sys.argv[1], int(sys.argv[2]); T = os.path.dirname(os.path.abspath(__file__)); H = os.path.dirname(T); sys.path.insert(0, H); import numpy as np, cv2, dv; from scipy import ndimage as ndi; cv2.setNumThreads(1)
t = open(f'{T}/diag_v6.py').read(); i = t.index('src = open'); j = t.index("print(f'{s} {\"\":9s}'"); exec(t[i:j]); B = []; edge = lambda k: bool(k[[0, -1]].any() or k[:, [0, -1]].any())
for nm, ok in (('v4', CUT | True), ('Ct', ~CUT)):
    it, sh = dv.bin_items(lab, ok & dv.usable(lab, MIN), D['SP'], I[:, 2]); cs = np.cumsum(sh); R = []
    for n in range(N):
        rd = np.random.default_rng([9090, n]); q = int(np.searchsorted(cs, rd.random(), 'right').clip(0, len(cs) - 1)); o = dv.draw_shape(rd, D, lab, lambda i: Z, None, 0, MIN, it[q])
        if o is None: continue
        W = dv.own_comp(o[1]); ys, xs = np.nonzero(W)
        if len(ys) < 100 or np.ptp(ys) > 88 or np.ptp(xs) > 88: continue
        i = o[0]; w = dv.own_comp(lab[i] == 1); nb = HN[i] and not (w & (L1[i] == 1)).any(); R.append((nb, nb and edge(w), *feats(W)))
    R = np.array(R, float); a = R[:, 0] > 0; print(f'{s} {nm:3s} letter = the neighbour, not the donor: {a.mean():.3f} of {len(R)}; of those, the neighbour itself is cut by the tile edge {R[a, 1].mean():.2f} | length^2 / area {R[a, 4].mean():.1f} against {R[~a, 4].mean():.1f}; roundness {R[a, 6].mean():.3f} / {R[~a, 6].mean():.3f}; convexity {R[a, 5].mean():.3f} / {R[~a, 5].mean():.3f}', flush=True)
