"""admit.py SIDE N: per real size class, the share of DRAWN DONOR OUTLINES that pass the test's size rule (>= 100 px, extent <= 88), and mean area / height / width of those that pass, for v4, Ct, Ct + Nb. Donors only, the painter's own draws; the refusals by host window, empty CT and spot are not in it. Report-only."""
import sys, os, json; s, N = sys.argv[1], int(sys.argv[2]); H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, cv2, dv; cv2.setNumThreads(1)
d = np.load(f'{H}/out/DONORS_{s}.npz'); lab = d['lab'].astype(np.uint8); I = d['I']; MIN = int(d['MIN']); D = {**dv.OFF, **json.load(open(f'{H}/dials/DIALS_{s}_v4ro1.json'))['dials']}; Z = np.zeros((160, 160), np.uint8); L1, CUT, c = dv.donor_only(lab, I[:, 9])
for nm, LAB, ok in (('v4', lab, CUT | True), ('Ct', lab, ~CUT), ('Ct+Nb', L1, ~CUT)):
    it, sh = dv.bin_items(LAB, ok & dv.usable(LAB, MIN), D['SP'], I[:, 2]); cs = np.cumsum(sh); R = []
    for n in range(N):
        rd = np.random.default_rng([9090, n]); q = int(np.searchsorted(cs, rd.random(), 'right').clip(0, len(cs) - 1)); o = dv.draw_shape(rd, D, LAB, lambda i: Z, None, 0, MIN, items=it[q])
        if o is None: continue
        K = dv.own_comp(o[1]); ys, xs = np.nonzero(K); R.append((q, len(ys) >= 100 and np.ptp(ys) <= 88 and np.ptp(xs) <= 88, len(ys), np.ptp(ys) + 1, np.ptp(xs) + 1))
    R = np.array(R, float); p = R[:, 1] > 0; print(s, f'{nm:6s} pass per class', [round(float(p[R[:, 0] == q].mean()), 2) for q in range(12)], '| class share among those that pass', [round(float((R[p, 0] == q).mean()), 3) for q in range(12)], '| mean area, h, w', R[p][:, 2:].mean(0).round(1).tolist(), flush=True)
