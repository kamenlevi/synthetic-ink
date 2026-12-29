"""per_donor.py NDRAW OUT.npz: every usable donor letter (old + new) drawn NDRAW times by the painter's own transform (v6apart's dials, both sides the same), measured with lab inkphys's outline(), with the test's own size rule as a flag. Donors only."""
import sys, os, json, re; NR, out = int(sys.argv[1]), sys.argv[2]; H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); import numpy as np, cv2, dv; from scipy import ndimage as ndi; from multiprocessing import Pool; cv2.setNumThreads(1)
src = open('LABS/inkphys/loop/feat.py').read(); g = dict(np=np, cv2=cv2, ndi=ndi); exec(re.search(r'^def outline\(K\):.*?(?=^def )', src, re.S | re.M).group(0), g); outline = g['outline']
M = ('area', 'bbox_h', 'bbox_w', 'solidity', 'ol_rough', 'ol_corners', 'ol_ecc', 'ol_compact', 'ol_width_max')
def feats(K): ys, xs = np.nonzero(K); q = outline(K); p = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)); q.update(area=float(len(ys)), bbox_h=float(np.ptp(ys) + 1), bbox_w=float(np.ptp(xs) + 1), solidity=len(ys) / max(cv2.contourArea(p), 1)); return [q[m] for m in M]
d = np.load(f'{H}/../v5/out/DONORS_A.npz'); I = d['I']; MIN = int(d['MIN']); D = {**dv.OFF, **json.load(open(f'{H}/../v6/dials/DIALS_A_v6apart.json'))['dials']}; z = np.load(f'{H}/out/NEW.npz'); m = z['meta']; Z = np.zeros((160, 160), bool)
old = d['lab'].astype(np.uint8); L1, CUT, _ = dv.donor_only(old, I[:, 9]); new = z['lab'].astype(np.uint8); N1, nc, _ = dv.donor_only(new, m[:, 4]); SH = np.concatenate([old, new]); OWN = np.concatenate([L1, N1]); ids = np.r_[I[:, 2], dv.NEWID + np.arange(len(new))]; ok = dv.usable(OWN, MIN) & ~np.r_[CUT, nc | m[:, 5].astype(bool)]; U = np.unique(ids[ok])
def one(u):
    its = np.flatnonzero((ids == u) & ok); r = []
    for n in range(NR):
        o = dv.draw_shape(np.random.default_rng([9292, int(u), n]), D, SH, lambda i: Z, None, 0, MIN, [its], OWN)
        if o is None: r.append([np.nan] * (len(M) + 1)); continue
        K = dv.own_comp(np.pad(o[1], 2)); ys, xs = np.nonzero(K); r.append(feats(K) + [float(len(ys) >= 100 and np.ptp(ys) <= 88 and np.ptp(xs) <= 88)])
    return r
if __name__ == '__main__':
    import multiprocessing as mp; mp.set_start_method('fork')
    with Pool(2) as p: R = np.array(p.map(one, U, chunksize=32))
    np.savez_compressed(out, comp=U, R=R, M=np.array(M), new=U >= dv.NEWID); print(R.shape, 'admitted', np.nanmean(R[..., -1]))
