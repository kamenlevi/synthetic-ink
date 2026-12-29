"""lab ingredient look 3 edits (PF0_LOOK3.md): every edit changes a tile IN PLACE, inside the letter's mask Km only, and splices in no other
papyrus. A tile x is float32 (17 layers x 160 x 160); w = feather(Km): 0 outside Km, rising from the Km edge to 1 at 4 px inside
(w = distance inside Km / 4, clipped). An edit at strength s is  v = x + s * w * (T(x) - x).
  fine_xy   T = Gaussian blur in XY only, sigma 1.2 px per layer (ops.blur); depth untouched. sigma 1.2 puts the half amplitude at
            6.4 px, the FINE band's edge, so fine_xy and mid_xy split XY detail exactly: x = (x - G_1.2 x) + (G_1.2 x - G_4.7 x) + G_4.7 x
  mid_xy    T = x - (G_1.2(x) - G_4.7(x)): removes the 6.3-25 px band (Gaussian half-power edges 5.34 sigma = 6.4 / 25.1 px)
  z_blur    T = Gaussian along the 17 layers, sigma 1 layer (taps -3..3, edges replicated); XY untouched
  z_up / z_dn  T = the stack shifted by +k / -k layers (v[l] = x[l -+ k], edges replicated)
  qmatch    T = per layer, Km's values mapped rank for rank onto the quantiles of the surrounding bare ring (sd(K) in (8, 16] px and
            blank: papyrus 8 px or more from any ink label): every pixel keeps its rank, any shift of brightness, spread or tail goes
  core / rim weights (stage 2): c = clip((-sd - 1) / 2, 0, 1) (1 from 3 px inside the stroke outline), rim = 1 - c; both times w"""
import numpy as np, cv2
import ops as O
SIG_FINE, SIG_LO, SIG_HI, SIG_Z, TAPS, RING, RINGMIN = 1.2, 1.2, 4.7, 1.0, 3, 8, 64
def feather(Km): return np.clip(cv2.distanceTransform(Km.astype(np.uint8), cv2.DIST_L2, 5) / 4, 0, 1).astype(np.float32)
def core_w(sd): return np.clip((-sd - 1) / 2, 0, 1).astype(np.float32)
def ring_of(sd, blank_tile): return (sd > O.MPX) & (sd <= O.MPX + RING) & blank_tile
def zblur(x, s=SIG_Z):
    k = np.exp(-.5 * (np.arange(-TAPS, TAPS + 1) / s) ** 2); k /= k.sum(); L = x.shape[0]; o = np.zeros_like(x, dtype=np.float64)
    for j in range(-TAPS, TAPS + 1): o += k[j + TAPS] * x[np.clip(np.arange(L) + j, 0, L - 1)]
    return o.astype(np.float32)
def zshift(x, k): L = x.shape[0]; return x[np.clip(np.arange(L) - k, 0, L - 1)]
def qmatch(x, Km, ring):
    o = x.copy(); n, m = int(Km.sum()), int(ring.sum()); qa = (np.arange(n) + .5) / n; qr = (np.arange(m) + .5) / m
    for l in range(x.shape[0]):
        a = x[l][Km]; r = np.sort(x[l][ring]); b = np.empty(n, np.float32); b[np.argsort(a, kind='stable')] = np.interp(qa, qr, r); o[l][Km] = b
    return o
def T(name, x, Km, ring=None, k=2):
    if name == 'fine_xy': return O.blur(x, SIG_FINE)
    if name == 'mid_xy': return x - (O.blur(x, SIG_LO) - O.blur(x, SIG_HI))
    if name == 'z_blur': return zblur(x)
    if name == 'z_up': return zshift(x, k)
    if name == 'z_dn': return zshift(x, -k)
    if name == 'qmatch': return qmatch(x, Km, ring)
    raise KeyError(name)
def edit(name, x, Km, w, s=1., ring=None, k=2): return (x + s * w * (T(name, x, Km, ring, k) - x)).astype(np.float32)
