"""hugpaint.py: THE surface-following (hugging) ink painter, shared by lab surface and lab hug (the test rules(b) / (168)). numpy + cv2 only; no reader, no I/O.

  delta(Xc, Kc, w, s, c, rho, prof, offs, mode='sub') -> D (float32, same shape as Xc), to be added to the host canvas then rendered (clip(rint(Xc + D)) where w > 0).
    Xc   (17, h, w) float32: the BARE host canvas (all layers).
    Kc   (h, w) bool: the letter outline K on the canvas (m_o is the host's mean over K, as MR's ADD form).
    w    (h, w) float: plane weight (TPLANT's LETTER w); painted where w > 0, amount scaled by w.
    s    float: the letter's surface (EDIT-FREE / ring rule); the base layer is round(s).
    c    float: dose (k); 1 = R_W's mean letter.
    rho  (h, w) float: the relief in layers, h(x, y) minus its CORE mean (relief() below; any scale lam x rho allowed).
    prof (n,) float, offs (n,) int: the amount per offset o; e.g. HUG1s = R_W's s+0..s+3 mass .3971 on o = +1, +2 as (.1867, .2104).
  mode 'sub' (deciding, (167)(b)): ink amount a = c prof[o] m_o w at the CONTINUOUS height z = round(s) + rho + o, split between floor(z) and floor(z) + 1 by linear weights
       (partial volume); m_o = the mean over K of the bare host linearly interpolated at z; parts outside layers 0..16 are dropped.
  mode 'rint' (beside): whole layers, z = round(s) + rint(rho) + o; m_o over K at those voxels (= surface.py 74212e2e hug_delta exactly).
  relief(Xc, core, s, sig=2.) -> rho: train3arms4.py 66653fa9 height() (SIG = sig, all layers), minus its mean over core, clipped to +-6 layers.
  core_of(Kc) -> CORE (K eroded 4 px, TRATIO's rule)."""
import numpy as np, cv2
MAXD = 6.
def height(B, sig=2.):
    """= train3arms4.height (66653fa9) with SIG = sig (bridged exactly in surface.py)"""
    hs = np.stack([cv2.GaussianBlur(np.asarray(x, np.float32), (0, 0), sig) for x in B]); gr = np.diff(hs, axis=0); sg = 1 if hs[:3].mean() < hs[-3:].mean() else -1
    G = np.clip(gr if sg > 0 else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); zz = np.arange(len(B), dtype=float)
    z = (G * (zz[:-1, None, None] + .5)).sum(0) / G.sum(0).clip(1e-6); return cv2.GaussianBlur(z.astype(np.float32), (0, 0), sig)
def core_of(Kc): return cv2.distanceTransform(np.pad(Kc, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1] > 4
def relief(Xc, core, s=None, sig=2.):
    h = height(Xc, sig); return np.clip(h - h[core].mean(dtype=np.float64), -MAXD, MAXD).astype(np.float32)
def delta(Xc, Kc, w, s, c, rho, prof, offs, mode='sub'):
    Xc = np.asarray(Xc, np.float32); L = Xc.shape[0]; D = np.zeros_like(Xc); r = int(round(s)); ys, xs = np.nonzero(w > 0); ky, kx = np.nonzero(Kc); rho = np.asarray(rho, np.float64)
    for d, v in zip(offs, prof):
        if v == 0: continue
        if mode == 'rint':
            dz = np.rint(rho).astype(int); zk = r + dz[ky, kx] + int(d); ok = (zk >= 0) & (zk < L)
            if not ok.any(): continue
            m = float(Xc[zk[ok], ky[ok], kx[ok]].mean(dtype=np.float64)); z = r + dz[ys, xs] + int(d); ok = (z >= 0) & (z < L); D[z[ok], ys[ok], xs[ok]] = c * v * m * w[ys[ok], xs[ok]]; continue
        zk = r + rho[ky, kx] + d; z0 = np.floor(zk).astype(int); f = zk - z0; ok = (z0 >= 0) & (z0 + 1 < L) | ((z0 == L - 1) & (f == 0))
        if not ok.any(): continue
        z1 = np.minimum(z0 + 1, L - 1); m = float(((1 - f[ok]) * Xc[z0[ok], ky[ok], kx[ok]] + f[ok] * Xc[z1[ok], ky[ok], kx[ok]]).mean(dtype=np.float64))
        z = r + rho[ys, xs] + d; z0 = np.floor(z).astype(int); f = (z - z0).astype(np.float32); a = (c * v * m * w[ys, xs]).astype(np.float32)
        for zz, ww in ((z0, 1 - f), (z0 + 1, f)):
            k = (zz >= 0) & (zz < L) & (ww > 0)
            if k.any(): np.add.at(D, (zz[k], ys[k], xs[k]), a[k] * ww[k])
    return D
