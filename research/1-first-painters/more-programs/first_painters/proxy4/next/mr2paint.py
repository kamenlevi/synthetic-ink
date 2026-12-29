"""MR2's ONE shared paint function (the test rules: the painter lab's builder; lab bench imports this file unchanged, md5 asserted, for gates (a) / (b) with the outline K as the mask).
Imports numpy and cv2 only. Pure: no globals are read or written.

delta(X, m, s, k, prof, off0, gf, gm) -> (D, skipped)
  X     (17, h, w) host canvas, any real dtype; used as float64 internally (the bands are taken from this UNEDITED canvas)
  m     (h, w) bool, the mask painted (the painter lab trains with MX's paint mask m; lab bench's gates pass K)
  s     int, the rounded surface layer (the painter lab: train3arms4.mr_s, EDIT-FREE's ring rule); s < 0 -> nothing painted
  k     float, the dose: the letter's strength (the painter lab: MX's letter strength / KREF_2; gates: c = 1 or 2)
  prof  the brightness profile per offset (R_W, or R_W' for the meter's cross-fit half); off0 = its first offset (-3 for R_W, -7 for R_W')
  gf, gm  the band gains per offset (the pinned gains file's G_FINE / G_MIDDLE), same length as prof
  At each layer z = s + off0 + d inside 0..16, inside m:
     D[z] = k prof[d] mean_m X[z] + k (gf[d] - 1) FINE(X[z]) + k (gm[d] - 1) MIDDLE(X[z]),
     FINE = x - G1.2 x, MIDDLE = G1.2 x - G3.31 x (cv2.GaussianBlur, sigma in px, 2-D per layer). Outside m, D = 0.
  The dose is linear in k for brightness and texture alike ((152) the judge note, (153)).
  Rendering (the caller's): clip(rint(X + D), 0, 255). skipped = the offsets whose layer lies outside the volume ((150))."""
import numpy as np, cv2
def delta(X, m, s, k, prof, off0, gf, gm):
    D = np.zeros(np.shape(X), np.float64); m = np.asarray(m, bool); sk = []
    if s < 0 or not m.any(): return D, sk
    for d, (p, a, b) in enumerate(zip(prof, gf, gm)):
        z = int(s) + int(off0) + d
        if not 0 <= z < 17: sk.append(int(off0) + d); continue
        x = np.asarray(X[z], np.float64); g1 = cv2.GaussianBlur(x, (0, 0), 1.2); g3 = cv2.GaussianBlur(x, (0, 0), 3.31)
        D[z][m] = (k * p * x[m].mean() + k * (a - 1) * (x - g1) + k * (b - 1) * (g1 - g3))[m]
    return D, sk
