"""size_mix.py: does the size-class mix explain why painted letters are too tall and wide? Drawn donor outlines (v4, Ct, Ct + Nb) that pass the test's size rule, re-weighted to the class shares of the real letters after admission (lab inkphys RESULT_COUNTS.md e7601870, table 3b), once with the 12 classes and once with the real pieces outside the classes as a 13th group. Report-only, nothing fitted.
The painter has no donor outside its classes. Those real pieces are nearly all under the lowest class edge (between 100 px and the edge; 0 lie above the top edge, GUESS): their size is taken as class 1's scaled by sqrt(112 / class 1's mean area)."""
import sys, os, json; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, cv2, dv; cv2.setNumThreads(1); s, N = sys.argv[1], int(sys.argv[2])
RC = {'A': [69, 60, 62, 60, 64, 61, 65, 67, 61, 59, 53, 12, 29], 'B': [80, 46, 66, 50, 57, 49, 56, 43, 56, 55, 49, 8, 19]}[s]; RM = {'A': (36.4, 38.4), 'B': (35.7, 37.2)}[s]; assert sum(RC) == {'A': 722, 'B': 634}[s]
d = np.load(f'{H}/out/DONORS_{s}.npz'); lab = d['lab'].astype(np.uint8); I = d['I']; MIN = int(d['MIN']); D = {**dv.OFF, **json.load(open(f'{H}/dials/DIALS_{s}_v4ro1.json'))['dials']}; Z = np.zeros((160, 160), np.uint8); L1, CUT, c = dv.donor_only(lab, I[:, 9]); print(s, 'real, filed: h, w', RM)
for nm, LAB, ok in (('v4', lab, CUT | True), ('Ct', lab, ~CUT), ('Ct+Nb', L1, ~CUT)):
    it, sh = dv.bin_items(LAB, ok & dv.usable(LAB, MIN), D['SP'], I[:, 2]); cs = np.cumsum(sh); R = []
    for n in range(N):
        rd = np.random.default_rng([9090, n]); q = int(np.searchsorted(cs, rd.random(), 'right').clip(0, len(cs) - 1)); o = dv.draw_shape(rd, D, LAB, lambda i: Z, None, 0, MIN, items=it[q])
        if o is None: continue
        K = dv.own_comp(o[1]); ys, xs = np.nonzero(K)
        if len(ys) >= 100 and np.ptp(ys) <= 88 and np.ptp(xs) <= 88: R.append((q, len(ys), np.ptp(ys) + 1, np.ptp(xs) + 1))
    R = np.array(R, float); m = np.array([R[R[:, 0] == q, 1:].mean(0) for q in range(12)]); w = np.array(RC, float); f = (112 / m[0, 0]) ** .5; m13 = np.vstack([m, [112, m[0, 1] * f, m[0, 2] * f]])
    se = 1.96 * R[:, 2:].std(0) / len(R) ** .5; print(f'{s} {nm:6s} h, w as drawn', R[:, 2:].mean(0).round(1), '+-', se.round(1), '| with real class shares', (w[:12] @ m[:, 1:] / w[:12].sum()).round(1), '| and the pieces outside the classes', (w @ m13[:, 1:] / w.sum()).round(1), '| per class h', m[:, 1].round(0).astype(int).tolist(), 'w', m[:, 2].round(0).astype(int).tolist(), flush=True)
