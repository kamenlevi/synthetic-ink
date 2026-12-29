"""the painter lab: THE DOSE-8 BATCH OBJECT (the test rulesc 1, option (b)). DOSE 8 = 8 real + 13 blank + 16 pairs = 53 crops (blank share 24.5 %).
Built from the U4R0 world's own MixD (train3p4n, unchanged): batch k =
  slots 0-15  = train3p4n.MixD(real, paint, seed, 8, 8, 16).at(k)[0:16]   (PUB's batch k: real 0-7, blank 8-15; as every level),
  slots 16-20 = PUB's blank crops 8-12 of batch k + OFF (real.at(k + OFF)), OFF = 19 200 (= the run's step count, so no extra blank is a crop that
                training uses as a batch-k blank anywhere in the run; fixed, chosen before any DVA8 number exists),
  slots 21-52 = the 16 pairs of MixD(8, 8, 16).at(k) (MixB's own per-pair lines, rng([seed, 8686, k, i]); pairs 0-7 are DVA4's pairs 0-7 bit for bit).
"""
import numpy as np
OFF, R8, B8, P8, BX = 19200, 8, 8, 16, (8, 13)
class MixD8:
    def __init__(s, z):
        import train3p4n as N
        assert isinstance(z, N.MixD) and (z.R, z.B, z.P) == (8, 8, 8), 'REFUSED: not the U4R0 MixD(8, 8, 8)'
        s.real, s.paint, s.seed, s.k = z.real, z.paint, z.seed, 0; s.base = N.MixD(z.real, z.paint, z.seed, R8, B8, P8)
    def batch(s, rng): k = s.k; s.k += 1; return s.at(k)
    def at(s, k):
        X, Y = s.base.at(k); X1, Y1 = s.real.at(k + OFF); n0 = R8 + B8
        assert X.shape[0] == n0 + 2 * P8 and X1.shape[0] == 16, 'REFUSED: batch shapes'
        return np.concatenate([X[:n0], X1[BX[0]:BX[1]], X[n0:]]), np.concatenate([Y[:n0], Y1[BX[0]:BX[1]], Y[n0:]])
