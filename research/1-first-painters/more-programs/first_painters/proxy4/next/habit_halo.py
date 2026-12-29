""""""
import os, pickle, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [H, os.path.dirname(H)]; import cv2, numpy as np, kit3 as K; from multiprocessing import Pool
BINS = [(-99, -3), (-3, 0), (0, 2), (2, 5), (5, 8), (8, 11), (11, 14)]
def prof(m, sd, ok): far = ok & (sd > 14) & (sd <= 30); b = m[far].mean() if far.sum() > 60 else np.nan; return np.array([m[(sd > a) & (sd <= c) & (ok | (sd <= 0))].mean() - b if ((sd > a) & (sd <= c) & (ok | (sd <= 0))).sum() > 15 else np.nan for a, c in BINS])
S = lambda k: cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(k.astype(np.uint8), cv2.DIST_L2, 5)
def one(x):
    z = dict(np.load(f"{K._G['d']}/{x['f']}")); k, w = z['K'], K._G['q'][0]; M = lambda X, t: np.tensordot(w, (X.astype(np.float32) - np.float32(t[0])) / np.float32(t[1]), 1).astype(np.float32); sd = S(k); v, b = M(z['V'], z['st'][0]), M(z['B'], z['st'][1]); o = [prof(v, sd, z['free']), prof(b, sd, z['free'])]; ok = (sd <= 12) & (z['free'] | k); n = int(k.sum())
    for s, g in ((2., 1.41), (4., 1.59), (2., 4.), (4., 4.)): q = cv2.GaussianBlur(b, (0, 0), s); q = (q - q[ok].mean()) / q[ok].std(); f = np.where(ok, g * q - sd / 4, -np.inf); k2 = np.zeros_like(k); k2.ravel()[np.argpartition(-f.ravel(), n)[:n]] = True; o.append(prof(b, S(k2), z['free']))
    return np.array(o)
if __name__ == '__main__':
    d, hd = sys.argv[1:3]; T = K.load(d, 'TUNE'); J = T['J']
    with Pool(4, K.init, (d, [])) as p: O = np.array(p.map(one, J, chunksize=8))
    u, h = np.unique([x['place'] for x in J], return_inverse=True); W = K.Q1.weights(np.array([x['cls'] for x in J]), h, len(u)); print('px from the outline:'.ljust(38), ' '.join(f'{a}..{c}'.rjust(22) for a, c in BINS))
    for nm, i in (('REAL - bare', 0), ('redrawn 2 px, real brightness', 2), ('redrawn 4 px, real brightness', 3), ('redrawn 2 px, strong', 4), ('redrawn 4 px, strong', 5)):
        a = O[:, i] - O[:, 1]; ok = np.isfinite(a); v = (W @ np.where(ok, a, 0)) / (W @ ok); print(nm.ljust(38), ' '.join(f'{v[0, j]:+.3f} [{np.percentile(v[1:, j], 2.5):+.3f}, {np.percentile(v[1:, j], 97.5):+.3f}]'.rjust(22) for j in range(len(BINS))))
