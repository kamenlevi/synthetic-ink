"""diag_v6.py SIDE N: DONOR OUTLINES ONLY, drawn as the painter draws them, same random numbers per setting. Outline measures (lab inkphys feat.outline(), its own text), and NEIGHBOUR counts by the ONE definition lab inkphys used on the real crops (RESULT_COUNTS e7601870 (3a)): ink of any other piece, widened by 3 px, inside the 96 px crop centred on the letter.
fused = the 8-connected piece the test takes as the letter also holds neighbour px more than 2 px clear of the donor. Report-only; no real letter opened, nothing fitted."""
import sys, os, json, re; s, N = sys.argv[1], int(sys.argv[2]); H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, cv2, dv; from scipy import ndimage as ndi; cv2.setNumThreads(1); E8 = np.ones((3, 3), np.uint8)
src = open('LABS/inkphys/loop/feat.py').read(); g = dict(np=np, cv2=cv2, ndi=ndi); exec(re.search(r'^def outline\(K\):.*?(?=^def )', src, re.S | re.M).group(0), g); outline = g['outline']
d = np.load(f'{H}/../v5/out/DONORS_{s}.npz'); lab = d['lab'].astype(np.uint8); I = d['I']; MIN = int(d['MIN']); D = {**dv.OFF, **json.load(open(f'{H}/dials/DIALS_{s}_v4ro1.json'))['dials']}; Z = np.zeros((160, 160), np.uint8); L1, CUT, c = dv.donor_only(lab, I[:, 9]); HN = np.array([(lab[i] != L1[i]).any() for i in range(len(lab))]); M = ('ol_rough', 'ol_corners', 'ol_compact', 'solidity', 'ol_ecc', 'bh', 'bw', 'area')
def feats(K): ys, xs = np.nonzero(K); q = outline(K); p = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); q.update(area=float(len(ys)), bh=float(np.ptp(ys) + 1), bw=float(np.ptp(xs) + 1), solidity=len(ys) / max(cv2.contourArea(p), 1)); return [q[m] for m in M]
def full(o): z = np.zeros(o[1].shape, bool); y, x = o[2]; z[y:y + o[0].shape[0], x:x + o[0].shape[1]] = o[0]; return z
print(f'{s} {"":9s}', *(f'{m[-9:]:>9s}' for m in M), '| crops with a neighbour, within 20 px, median cover where some | fused, of all / of donors with a neighbour | n')
for nm, SH, CL, OWN, ok in (('v4', lab, lab, None, CUT | True), ('Ct', lab, lab, None, ~CUT), ('Ct+Nb2', lab, L1, L1, ~CUT), ('Ct+Nb1', L1, L1, None, ~CUT)):
    it, sh = dv.bin_items(CL, ok & dv.usable(CL, MIN), D['SP'], I[:, 2]); cs = np.cumsum(sh); F, Q = [], []
    for n in range(N):
        rd = np.random.default_rng([9090, n]); q = int(np.searchsorted(cs, rd.random(), 'right').clip(0, len(cs) - 1)); o = dv.draw_shape(rd, D, SH, lambda i: Z, None, 0, MIN, it[q], OWN)
        if o is None: continue
        i, U, tr = o[0], np.pad(o[1], 60), o[4]; K = dv.own_comp(U); ys, xs = np.nonzero(K)
        if len(ys) < 100 or np.ptp(ys) > 88 or np.ptp(xs) > 88: continue
        y, x = int(round(ys.mean())), int(round(xs.mean())); O = cv2.dilate((U & ~K).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=3).astype(bool); cr = O[y - 48:y + 48, x - 48:x + 48]; near = (cv2.dilate(K.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))).astype(bool) & O)[y - 48:y + 48, x - 48:x + 48]; fu = False
        if HN[i] and nm != 'Ct+Nb1':
            k = lab[i] == 1; yy, xx = np.nonzero(k); a = dv.transform(L1[i] == 1, Z, *tr, yy.mean(), xx.mean(), None, D['Ro'])
            if a is not None: A = full(a); W = full((o[1], o[2], o[3])); W = dv.own_comp(W); fu = bool((W & ~cv2.dilate(A.astype(np.uint8), E8, iterations=2).astype(bool)).any()) and bool((W & A).any())
        F.append(feats(K)); Q.append((cr.any(), near.any(), cr.mean(), fu, HN[i]))
    F, Q = np.array(F), np.array(Q, float); w = Q[:, 0] > 0; print(f'{s} {nm:9s}', *(f'{v:9.3f}' for v in F.mean(0)), f'| {w.mean():.3f}, {Q[:, 1].mean():.3f}, {np.median(Q[w, 2]) if w.any() else 0:.3f} | {Q[:, 3].mean():.3f} / {Q[Q[:, 4] > 0, 3].mean():.3f} | {len(F)}', flush=True)
