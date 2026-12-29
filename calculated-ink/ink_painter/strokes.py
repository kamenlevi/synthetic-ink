"""Outlines of pen strokes made up by lot: bars, bows, hooks and rings.

Sizes are for a scan of about 9.4 um: 28 to 60 px wide, 60 to 260 px long, as a
pen of .25 to .55 mm would draw. No real letter is read or copied. For another
voxel size give `scale` = 9.362 / your voxel size in um."""
import numpy as np
from scipy import ndimage as ndi


def _draw(X, Y, width, n):
    """Fill every px nearer to the bent line than half its width there."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    im = np.zeros((n, n), bool)
    for i in range(len(X) - 1):
        ax, ay, bx, by, r = X[i], Y[i], X[i + 1], Y[i + 1], width[i] / 2
        y0, y1 = int(max(min(ay, by) - r - 1, 0)), int(min(max(ay, by) + r + 2, n))
        x0, x1 = int(max(min(ax, bx) - r - 1, 0)), int(min(max(ax, bx) + r + 2, n))
        box = np.s_[y0:y1, x0:x1]
        dx, dy = bx - ax, by - ay
        t = np.clip(((xx[box] - ax) * dx + (yy[box] - ay) * dy) / max(dx * dx + dy * dy, 1e-9), 0, 1)
        im[box] |= (xx[box] - ax - t * dx)**2 + (yy[box] - ay - t * dy)**2 <= r * r
    return im


def one_stroke(rng, scale=1.):
    n = int(360 * max(scale, .2))
    w = float(np.clip(rng.normal(44, 8), 28, 60)) * scale
    L = float(rng.uniform(60, 260)) * scale
    a = rng.choice([0, np.pi / 2, np.pi / 4, -np.pi / 4]) + rng.normal(0, .25)
    kind = rng.choice(["bar", "bow", "hook", "ring"], p=[.45, .3, .15, .1])
    t = np.linspace(-.5, .5, 60)
    if kind == "bar":
        x, y = t * L, rng.normal(0, .06) * L * np.sin(np.pi * (t + .5))
    elif kind == "bow":
        r = L / rng.uniform(1.2, 3.5)
        x, y = r * np.sin(t * L / r), r * (1 - np.cos(t * L / r))
    elif kind == "hook":
        x = np.where(t < .15, t * L, .15 * L + (t - .15) * L * .3)
        y = np.where(t < .15, 0, (t - .15) * L * .9)
    else:
        r = rng.uniform(38, 80) * scale
        th = 2 * np.pi * (t + .5) * rng.uniform(.7, 1.)
        x, y = r * np.cos(th), r * np.sin(th) * rng.uniform(.8, 1.1)
    x, y = x - x.mean(), y - y.mean()
    X = x * np.cos(a) - y * np.sin(a) + n / 2
    Y = x * np.sin(a) + y * np.cos(a) + n / 2
    width = w * (1 + .15 * np.sin(2 * np.pi * (t * rng.uniform(.5, 1.5) + rng.random())))
    im = _draw(X, Y, width, n)
    ys, xs = np.nonzero(im)
    return im[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def lay_strokes(free, rng, share=.15, margin=12, gap=20, tries=400, scale=1.):
    """Lay strokes by lot on the px where `free` is True until `share` of them is inked."""
    ok = ndi.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1] > margin
    out = np.zeros(free.shape, bool)
    taken = np.zeros(free.shape, bool)
    want = share * free.sum()
    for _ in range(tries):
        if out.sum() >= want:
            break
        s = one_stroke(rng, scale)
        h, w = s.shape
        if h >= free.shape[0] - 2 or w >= free.shape[1] - 2:
            continue
        y, x = int(rng.integers(0, free.shape[0] - h)), int(rng.integers(0, free.shape[1] - w))
        box = np.s_[y:y + h, x:x + w]
        if not ok[box][s].all() or taken[box][s].any():
            continue
        out[box] |= s
        taken = ndi.distance_transform_edt(~out) <= gap
    return out
