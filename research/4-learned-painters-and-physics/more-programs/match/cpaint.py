"""lab match cpaint.py: clear-ink paint. view = host + w(sd) * (gF[l] * FINE(host) + gM[l] * MID(host) + d[l]), FINE = x - G2, MID = G2 - G4, l = absolute layer 0..16.
w = DVA4's own edge curve (width-neutral). Empty px (0) stay empty. dials: dict gF, gM, d (17 each) + optional per-letter spread."""
import numpy as np, cv2
XS, YS = (-7, -5, -3, -1, 1, 3, 5, 7, 11), (1, .833, .769, .667, .583, .500, .389, .269, 0)
G = lambda a, s: cv2.GaussianBlur(a, (0, 0), s, borderType=cv2.BORDER_REFLECT_101)
def weight(sd): w = np.interp(sd, XS, YS).astype(np.float32); w[sd >= 11] = 0; return w
def parts(B):
    x = np.moveaxis(np.asarray(B), 0, -1).astype(np.float32); g2, g4 = G(x, 2.), G(x, 4.); return x, x - g2, g2 - g4
def view(x, F, M, w, D):
    y = x + w[..., None] * (F * np.asarray(D['gF'], np.float32) + M * np.asarray(D['gM'], np.float32) + np.asarray(D['d'], np.float32)); y[x == 0] = 0; return np.clip(np.rint(y), 0, 255)
def paint(B, sd, D): return np.moveaxis(view(*parts(B), weight(sd), D), -1, 0).astype(np.uint8)
