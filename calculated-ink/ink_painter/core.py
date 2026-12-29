"""The mathematics of the painter. Nothing here knows anything about ink.

A stack is an array [17 layers, y, x], one voxel apart along the sheet's normal,
the sheet in the middle, the written side towards high layers.

"Statistics" are a field of 17 x 17 matrices, one for each wave of a 24 px
window: how strong the wave is in every layer, and how it hangs together
between every pair of layers.
"""
import cv2
import numpy as np

LAYERS = 17
WINDOW = 24            # px of the windows in which the pattern is measured
COARSE = 6.            # what is smoother than this (sigma, px) is not touched
PAD = 32               # px added before every Fourier step
F4 = np.float32

_h = np.hanning(WINDOW + 2)[1:-1]
TAPER = np.outer(_h, _h).astype(F4)
TAPER_POWER = float((TAPER ** 2).sum())


def blur(a, sigma):
    return cv2.GaussianBlur(a.astype(F4), (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def fine(V):
    """What is left of every layer once its smooth part is taken away."""
    return V - np.stack([blur(a, COARSE) for a in V])


def shift_layers(V, up, reach=4):
    """Move every column of the stack up by `up` layers (a map, not whole numbers).

    A long Lanczos kernel, because a short one would blur the fine pattern."""
    X, n = V.astype(F4), len(V)
    z = np.arange(n, dtype=F4)[:, None, None] - up[None]
    k = np.floor(z).astype(int)
    t = (z - k).astype(F4)
    y, x = np.indices(up.shape)
    out, weight = np.zeros_like(z), np.zeros_like(z)
    for i in range(1 - reach, reach + 1):
        u = t - i
        c = np.sinc(u) * np.sinc(u / reach)
        q = k + i
        q = np.where(q < 0, -q - 1, q)
        q = np.where(q >= n, 2 * n - 1 - q, q)
        out += c * X[np.clip(q, 0, n - 1), y[None], x[None]]
        weight += c
    return out / weight


# ------------------------------------------------- fields of Hermitian matrices

def _dagger(U):
    return np.conj(np.swapaxes(U, -1, -2))


def power(S, p, floor=1e-5):
    w, U = np.linalg.eigh(S)
    w = np.maximum(w, w.max(-1, keepdims=True) * floor)
    return (U * (w ** p)[..., None, :]) @ _dagger(U)


def root(S):
    w, U = np.linalg.eigh(S)
    return (U * np.sqrt(np.maximum(w, 0))[..., None, :]) @ _dagger(U)


def log(S):
    w, U = np.linalg.eigh(S)
    return (U * np.log(np.clip(w, .02, 50.))[..., None, :]) @ _dagger(U)


def exp(S):
    w, U = np.linalg.eigh(S)
    return (U * np.exp(np.clip(w, -4, 4))[..., None, :]) @ _dagger(U)


def least_change(H, S):
    """The linear step that turns a pattern with statistics H into one with S and
    moves it as little as possible (optimal transport between Gaussian fields).
    Every fibre stays where it lies."""
    h, i = power(H, .5), power(H, -.5)
    return i @ power(h @ S @ h, .5, 1e-12) @ i


# ------------------------------------------------------- patterns and statistics

def statistics(F, places):
    """Mean cross-spectrum of a fine pattern F over 24 px windows at `places`."""
    p = np.stack([F[:, y:y + WINDOW, x:x + WINDOW] for y, x in places])
    p = p - p.mean((2, 3), keepdims=True)
    f = np.fft.rfft2(p * TAPER)
    return np.einsum("nayx,nbyx->yxab", f, f.conj()) / len(places) / TAPER_POWER


def inside(mask, share=.97):
    """Upper left px of all windows that lie in the mask."""
    m = cv2.boxFilter(mask.astype(F4), -1, (WINDOW, WINDOW), anchor=(0, 0),
                      normalize=True, borderType=cv2.BORDER_CONSTANT)
    h, w = mask.shape
    return m[:h - WINDOW + 1, :w - WINDOW + 1] > share


def on_grid(A, h, w):
    """A field measured on 24 px windows, read off on the waves of an h x w image."""
    N = WINDOW
    F = np.empty((N, N) + A.shape[2:], np.complex64)
    F[:, :N // 2 + 1] = A
    ky = (-np.arange(N)) % N
    for kx in range(N // 2 + 1, N):
        F[:, kx] = np.conj(A[ky, N - kx])
    fy, fx = np.fft.fftfreq(h) * N, np.fft.rfftfreq(w) * N
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    wy = (fy - y0).astype(F4)[:, None, None, None]
    wx = (fx - x0).astype(F4)[None, :, None, None]

    def at(a, b):
        return F[np.ix_((y0 + a) % N, (x0 + b) % N)]
    return ((1 - wy) * ((1 - wx) * at(0, 0) + wx * at(0, 1))
            + wy * ((1 - wx) * at(1, 0) + wx * at(1, 1)))


def apply(T, H):
    """Send the pattern T [17, h, w] through the field of matrices H."""
    f = np.einsum("yxab,byx->ayx", H, np.fft.rfft2(T))
    return np.fft.irfft2(f, s=T.shape[1:]).astype(F4)


def smooth_step(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def distance(mask):
    """px to the nearest True px (0 inside)."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def signed_distance(mask):
    """Below 0 inside the mask, above 0 outside."""
    return np.where(mask, -distance(~mask), distance(mask)).astype(F4)
