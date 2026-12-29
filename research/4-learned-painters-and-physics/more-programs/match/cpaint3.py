"""lab match cpaint3.py, version 3 = version 2 with a gain that depends on the papyrus itself: sum of detail x A(px), A = (ref / local FINE strength)^p x 1 / (1 + (dark / cd)^2) x 1 / (1 + (bright / cb)^2), dark / bright = FINE in units of its strength under the letter.
So smooth spots get more detail than rough ones, and the deepest dark gaps are not dug deeper. q: the direction the papyrus varies least in gets more of it (gain ratio (Jx / Jy)^(q/2)), axes = the crop's."""
import numpy as np, cv2
from cpaint import G, weight
from cpaint2 import wf, detail
G1 = lambda a, sx, sy: cv2.GaussianBlur(a, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REFLECT_101) if False else cv2.sepFilter2D(a, -1, _k(sx), _k(sy), borderType=cv2.BORDER_REFLECT_101)
def _k(s): return np.array([[1.]]) if s == 0 else cv2.getGaussianKernel(int(2 * np.ceil(3 * s) + 1), s)
def shaped(x, sd, D, N):
    """detail with the papyrus-dependent gain. N: dict p, cd, cb, q"""
    Y = detail(x, D); ok = (x > 0).astype(np.float32); f = (x - G(x, 2.)) * ok; m = wf(sd) > 0; ref = np.sqrt((f[m] ** 2).mean(0) + 1e-3); z = f / ref; A = 1.
    if N.get('q'):
        J = [(cv2.Sobel(f, cv2.CV_32F, a, 1 - a, ksize=3)[m] ** 2).mean(0) for a in (1, 0)]; r = (J[0] / np.maximum(J[1], 1e-6)) ** (N['q'] / 2); r = np.clip(r, .25, 4); hx, hy = Y - G1(Y, 1.4, 0), Y - G1(Y, 0, 1.4); Y = Y + (hx * (1 / np.sqrt(r) - 1) + hy * (np.sqrt(r) - 1))
    if N.get('p'): loc = np.sqrt(G(f * f, 3.) / np.maximum(G(ok, 3.), .05) + 1e-3); A = np.clip((ref / loc) ** N['p'], .2, 4.)
    if N.get('cd'): A = A / (1 + (np.minimum(z, 0) / N['cd']) ** 2)
    if N.get('cb'): A = A / (1 + (np.maximum(z, 0) / N['cb']) ** 2)
    return Y * A
def change(x, sd, D, N, a=1., c=1., Y=None):
    Y = shaped(x, sd, D, N) if Y is None else Y; return a * wf(sd)[..., None] * Y * np.asarray(D.get('s', np.ones(17)), np.float32) + c * weight(sd)[..., None] * np.asarray(D['d'], np.float32) * (x > 0)
def paint(B, sd, D, N, a=1., c=1.):
    x = np.moveaxis(np.asarray(B), 0, -1).astype(np.float32); y = np.clip(np.rint(x + change(x, sd, D, N, a, c)), 0, 255); y[(x > 0) & (y < 1)] = 1; return np.moveaxis(y, -1, 0).astype(np.uint8)
