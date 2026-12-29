"""Per letter, near spot: Gram matrices of the paint's building blocks, so any dial setting can be solved without repainting (exact up to rounding and clipping at 0/255).
blocks: 0 host, 1 w*F1 (x-G1), 2 w*F2 (G1-G2), 3 w*M (G2-G4), 4 w. bands: FINE, MID + 8 narrow. regions: core, edge (sd -2..2). -> out/GR_<side>_<w>.npz: Q (n,2 regions,10 bands,17,5,5), m (n,2,17,5) means; same own power of the real letter R (n,2,10,17), rm (n,2,17)
"""
import sys; sys.path.insert(0, 'LABS/match/code'); from base import *; import cpaint as P
side, w0, nw = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); S = Side(side); I = np.arange(S.n)[w0::nw]; SG = [.7, 1., 1.4, 2., 2.8, 4., 5.6, 8.]
def bands(x): g = [x] + [P.G(x, s) for s in SG]; return [x - g[4], g[4] - g[6]] + [g[i] - g[i + 1] for i in range(8)]
Q = np.zeros((len(I), 2, 10, 17, 5, 5), np.float32); m_ = np.zeros((len(I), 2, 17, 5), np.float32); R = np.zeros((len(I), 2, 10, 17), np.float32); rm = np.zeros((len(I), 2, 17), np.float32)
for n, i in enumerate(I):
    A = S.x(i); sd = S.sd[i]; q = np.where(BOX, sd, 999.); reg = [core(sd), (q > -2) & (q <= 2) & ~S.bad[i]]; x = np.moveaxis(A[1], 0, -1).astype(np.float32); g1, g2, g4 = P.G(x, 1.), P.G(x, 2.), P.G(x, 4.); w = P.weight(sd)[..., None]; ok = x > 0
    B = [x, w * (x - g1) * ok, w * (g1 - g2) * ok, w * (g2 - g4) * ok, w * ok]; bb = [bands(b) for b in B]; r = np.moveaxis(A[0], 0, -1).astype(np.float32); rb = bands(r)
    for k, m in enumerate(reg):
        if not m.any(): Q[n, k] = np.nan; m_[n, k] = np.nan; R[n, k] = np.nan; rm[n, k] = np.nan; continue
        m_[n, k] = np.stack([b[m].mean(0) for b in B], -1); rm[n, k] = r[m].mean(0)
        for b in range(10): z = np.stack([c[b][m] for c in bb], -1); Q[n, k, b] = np.einsum('pli,plj->lij', z, z) / len(z); R[n, k, b] = (rb[b][m] ** 2).mean(0)
np.savez(f'{HERE}/out/GR_{side}_{w0}.npz', idx=I, Q=Q, m=m_, R=R, rm=rm); print(side, w0, len(I))
