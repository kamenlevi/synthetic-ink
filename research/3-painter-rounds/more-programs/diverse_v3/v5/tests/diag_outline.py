"""diag_outline.py SIDE N: which painter step moves which outline measure? DONOR OUTLINES ONLY, drawn as the painter draws them (class, component, item, scale, turn, blur, stroke step; no host, no paint), under one changed setting at a time, same random numbers.
Measures = lab inkphys feat.outline() (its source text is run, md5 printed) + area, box, convexity; the loop's own admission rule on size (>= 100 px, box <= 89). No real letter is opened; the real means beside are the ones lab inkphys filed in RESULT_OUTLINE_PARTS.md. Report-only, no word, nothing fitted."""
import sys, os, json, re, hashlib; s, N = sys.argv[1], int(sys.argv[2]); H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, cv2, dv; from scipy import ndimage as ndi; cv2.setNumThreads(1)
F = 'LABS/inkphys/loop/feat.py'; src = open(F).read(); g = dict(np=np, cv2=cv2, ndi=ndi); exec(re.search(r'^def outline\(K\):.*?(?=^def )', src, re.S | re.M).group(0), g); outline = g['outline']
d = np.load(f'{H}/out/DONORS_{s}.npz'); lab = d['lab'].astype(np.uint8); I = d['I']; MIN = int(d['MIN']); D = json.load(open(f'{H}/dials/DIALS_{s}_v4ro1.json'))['dials']; Z = np.zeros((160, 160), np.uint8)
L1, CUT, c = dv.donor_only(lab, I[:, 9]); print(s, 'feat.py', hashlib.md5(src.encode()).hexdigest(), c)
REAL = {'A': dict(ol_rough=1.013, ol_corners=.494, ol_compact=15.9, solidity=1.016, ol_ecc=.683, bh=36.4, bw=38.4), 'B': dict(ol_rough=1.014, ol_corners=.496, ol_compact=15.9, solidity=1.015, ol_ecc=.690, bh=35.7, bw=37.2)}[s]
def feats(K):
    ys, xs = np.nonzero(K); q = outline(K); p = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); q.update(area=float(len(ys)), bh=float(np.ptp(ys) + 1), bw=float(np.ptp(xs) + 1), solidity=len(ys) / max(cv2.contourArea(p), 1)); return q
def run(LAB, ok, DD):
    items, sh = dv.bin_items(LAB, ok & dv.usable(LAB, MIN), DD['SP'], I[:, 2]); cs = np.cumsum(sh); R = []; cut = []
    for n in range(N):
        rd = np.random.default_rng([9090, n]); o = dv.draw_shape(rd, DD, LAB, lambda i: Z, None, 0, MIN, items=items[int(np.searchsorted(cs, rd.random(), 'right').clip(0, len(cs) - 1))])
        if o is None: continue
        K = dv.own_comp(o[1]); ys, xs = np.nonzero(K)
        if len(ys) < 100 or np.ptp(ys) > 88 or np.ptp(xs) > 88: continue
        R.append(feats(K)); cut.append(CUT[o[0]])
    return R, np.array(cut), [len(x) for x in items]
al = np.ones(len(lab), bool); D = {**dv.OFF, **D}; V = {'v4': (lab, al, D), 'Ct': (lab, ~CUT, D), 'Nb': (L1, al, D), 'Ct+Nb': (L1, ~CUT, D), 'v4 SW0': (lab, al, dict(D, SW=0.)), 'v4 SS0': (lab, al, dict(D, SS=0.)), 'v4 SR0': (lab, al, dict(D, SR=0.)), 'Ct+Nb SW0': (L1, ~CUT, dict(D, SW=0.))}
M = ('ol_rough', 'ol_corners', 'ol_compact', 'solidity', 'ol_ecc', 'bh', 'bw', 'area', 'ol_width_max', 'ol_holes'); print(f'{"":14s}', *(f'{m[-9:]:>10s}' for m in M), '   n'); print(f'{"real (filed)":14s}', *(f'{REAL[m]:10.3f}' if m in REAL else f'{"-":>10s}' for m in M)); O = {}
for nm, (LAB, ok, DD) in V.items():
    R, cut, nc = run(LAB, ok, DD); A = np.array([[r[m] for m in M] for r in R]); O[nm] = A.mean(0).tolist(); print(f'{nm:14s}', *(f'{v:10.3f}' for v in A.mean(0)), len(R), flush=True)
    if nm == 'v4': print(f'{"  +-1.96 se":14s}', *(f'{v:10.3f}' for v in 1.96 * A.std(0) / len(A) ** .5)); [print(f'{t:14s}', *(f'{v:10.3f}' for v in A[cut == q].mean(0)), int((cut == q).sum())) for t, q in (('  v4 whole', False), ('  v4 cut off', True))]
    if nm in ('v4', 'Ct', 'Ct+Nb'): print('   components per class', nc)
