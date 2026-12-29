"""sim.py SIDE N OUT.npz: donor outlines drawn as the painter draws them (v6apart's dials, one thing changed per setting), kept by the test's own size rule, measured with lab inkphys's outline(); compared with the FILED real means / SDs (OUTLINE_PARTS cf22PLACE_A1, already printed in RESULT_OUTLINE_PARTS). No real letter opened, nothing fitted, no classifier."""
import sys, os, json, re; s, N, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H + '/../v6'); import numpy as np, cv2, dv; from scipy import ndimage as ndi; cv2.setNumThreads(1)
src = open('LABS/inkphys/loop/feat.py').read(); g = dict(np=np, cv2=cv2, ndi=ndi); exec(re.search(r'^def outline\(K\):.*?(?=^def )', src, re.S | re.M).group(0), g); outline = g['outline']
M = ('area', 'bbox_h', 'bbox_w', 'solidity', 'ol_rough', 'ol_corners', 'ol_ecc', 'ol_compact', 'ol_width_max'); h = {'A': 'P4B', 'B': 'P4A'}[s]; J = json.load(open('LABS/inkphys/loop/r1/OUTLINE_PARTS_v2_v4ro1.json')); q2 = J[f'{h} v2']; RE = np.array([q2[m]['real'] for m in M]); SD = np.array([(q2[m]['painted'] - q2[m]['real']) / q2[m]['d'] for m in M])
def feats(K): ys, xs = np.nonzero(K); q = outline(K); p = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); q.update(area=float(len(ys)), bbox_h=float(np.ptp(ys) + 1), bbox_w=float(np.ptp(xs) + 1), solidity=len(ys) / max(cv2.contourArea(p), 1)); return [q[m] for m in M]
d = np.load(f'{H}/../v5/out/DONORS_{s}.npz'); I = d['I']; MIN = int(d['MIN']); D0 = {**dv.OFF, **json.load(open(f'{H}/../v6/dials/DIALS_{s}_v6apart.json'))['dials']}; z = np.load(f'{H}/out/NEW.npz'); m = z['meta']
old = d['lab'].astype(np.uint8); L1, CUT, _ = dv.donor_only(old, I[:, 9]); new = z['lab'].astype(np.uint8); N1, nc, _ = dv.donor_only(new, m[:, 4]); SH = np.concatenate([old, new]); OWN = np.concatenate([L1, N1]); ids = np.r_[I[:, 2], 100000 + np.arange(len(new))]; ok = dv.usable(OWN, MIN) & ~np.r_[CUT, nc | m[:, 5].astype(bool)]
grp = np.r_[['old'] * len(old), [f'{a[5:]}_{b}' for a, b in zip(z['scroll'][m[:, 0]], z['group'][m[:, 0]])]]; Z = np.zeros((160, 160), bool)
SETS = [('v6apart', grp == 'old', {})] + [(f'only {q}', grp == q, {}) for q in np.unique(grp) if q != 'old'] + [('old + new', grp != '', {})] + [(f'SR {v}', grp == 'old', dict(SR=float(v))) for v in (0, 5, 10, 15, 20)] + [(f'SW {v}', grp == 'old', dict(SW=float(v))) for v in (0, 1.5)] + [(f'SS {v}', grp == 'old', dict(SS=v)) for v in (0.,)] + [(f'Ro {v}', grp == 'old', dict(Ro=v)) for v in (1.5,)] + [('Wa .7', grp == 'old', dict(Wa=.7))]
R = {}
print(s, 'real', dict(zip(M, RE)), 'SD', np.round(SD, 3).tolist()); print(f'{"":24s}', *(f'{x[-8:]:>8s}' for x in M), '  sum d^2 | n')
for nm, use, ch in SETS:
    D = {**D0, **ch}; it, sh = dv.bin_items(OWN, ok & use, D['SP'], ids); cs = np.cumsum(sh); F, U = [], []
    for n in range(N):
        rd = np.random.default_rng([9191, n]); q = int(np.searchsorted(cs, rd.random(), 'right').clip(0, len(cs) - 1)); o = dv.draw_shape(rd, D, SH, lambda i: Z, None, 0, MIN, it[q], OWN)
        if o is None: continue
        K = dv.own_comp(np.pad(o[1], 2)); ys, xs = np.nonzero(K)
        if len(ys) < 100 or np.ptp(ys) > 88 or np.ptp(xs) > 88: continue
        F.append(feats(K)); U.append((o[0], q))
    F = np.array(F); R[nm] = F; R['i ' + nm] = np.array(U); e = (F.mean(0) - RE) / SD; print(f'{nm:24s}', *(f'{v:+8.3f}' for v in e), f'  {(e ** 2).sum():.3f} | {len(F)}', flush=True)
np.savez_compressed(out, ids=ids, grp=grp, M=np.array(M), RE=RE, SD=SD, **R)
