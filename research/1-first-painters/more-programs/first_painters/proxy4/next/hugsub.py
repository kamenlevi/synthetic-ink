"""HUG1s, the painter lab's own implementation of the surface-following (hugging) sub-layer ink, for training (the test rules: 'HUG1s: hugpaint 276eb3e2 on each training host's own full-h relief').
I do not run another lab's code: this file re-implements hugpaint.py 276eb3e2's 'sub' mode and relief() from its documented rule, and is BRIDGED to it numerically by a pack that its
owner runs (hugpaint's outputs on made-up canvases; every value must match to 1e-4 in raw units, else STOP). numpy + cv2 only; pure.

relief(B, core, sig=2.) -> rho (h, w) float32: height(B) (= train3arms4.height with SIG = sig, all 17 layers) minus its mean over core, clipped to +-6 layers.
core_of(m) -> px of m more than 4 px from its edge (Euclidean, DIST_MASK_PRECISE on a 1-px padded mask: TRATIO's / hugpaint's rule).
delta(B, K, w, s, c, rho, prof, offs) -> D (17, h, w) float32, to be added to the host and rendered clip(rint(B + D)) as every arm:
  for each offset o with amount v: the ink amount a = c v m_o w(x) is put at the CONTINUOUS layer z(x) = round(s) + rho(x) + o, split between floor(z) and floor(z) + 1 with weights
  (1 - f, f) (partial volume); m_o = the mean over K of the bare host interpolated linearly at z(K px) (only K px whose floor(z), floor(z) + 1 lie in the volume, or z exactly the last layer);
  amounts landing outside layers 0..16 are dropped.
HUG1s = prof (.1867, .2104) at offs (+1, +2): R_W's s+0..s+3 mass .3971 placed on two layers above the surface, in R_W's ratio, following the host's own relief."""
import numpy as np, cv2
MAXD, L = 6., 17; PROF_H1, OFFS_H1 = (.1867, .2104), (1, 2)
def height(B, sig=2.):
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), sig) for x in B]); gr = np.diff(hs, axis=0); G = np.clip(gr if hs[:3].mean() < hs[-3:].mean() else -gr, 0, None)
    G = G * (G >= np.partition(G, -3, axis=0)[-3]); zz = np.arange(len(B), dtype=float); z = (G * (zz[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), sig)
def core_of(m): return cv2.distanceTransform(np.pad(np.asarray(m, bool), 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] > 4
def relief(B, core, sig=2.):
    h = height(B, sig); return np.clip(h - h[core].mean(dtype=np.float64), -MAXD, MAXD).astype(np.float32)
def delta(B, K, w, s, c, rho, prof=PROF_H1, offs=OFFS_H1):
    B = np.asarray(B, np.float32); n = B.shape[0]; D = np.zeros_like(B); r = int(round(s)); rho = np.asarray(rho, np.float64); w = np.asarray(w, np.float64)
    ky, kx = np.nonzero(K); ys, xs = np.nonzero(w > 0)
    for o, v in zip(offs, prof):
        if v == 0: continue
        zk = r + rho[ky, kx] + o; k0 = np.floor(zk).astype(int); fk = zk - k0; good = ((k0 >= 0) & (k0 + 1 < n)) | ((k0 == n - 1) & (fk == 0))
        if not good.any(): continue
        k1 = np.minimum(k0 + 1, n - 1); mo = float(((1 - fk[good]) * B[k0[good], ky[good], kx[good]] + fk[good] * B[k1[good], ky[good], kx[good]]).mean(dtype=np.float64))
        z = r + rho[ys, xs] + o; z0 = np.floor(z).astype(int); f = (z - z0).astype(np.float32); a = (c * v * mo * w[ys, xs]).astype(np.float32)
        for zz, ww in ((z0, 1 - f), (z0 + 1, f)):
            ok = (zz >= 0) & (zz < n) & (ww > 0)
            if ok.any(): np.add.at(D, (zz[ok], ys[ok], xs[ok]), a[ok] * ww[ok])
    return D
