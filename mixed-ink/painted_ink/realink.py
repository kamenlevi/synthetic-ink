"""The sheet, the donors, and whole strokes moved.

  Donor          a crop with real ink out of your library (see library.py)
  fit_papyrus()  a bare place bent to the donor's sheet, greys and grain fitted by depth
  move()         a whole real stroke with its rim, joined 8 to 16 px outside the stroke

Any outline of your own is laid by newshape.py.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .cuts import blend, blur, cheapest_cut, difference, distance
from .face import halfway_face

LAYERS = 17                       # what the library's stacks hold, the sheet near layer 8
DEPTHS = range(-8, 15)            # layers below the face at which greys are compared
f4 = np.float32

INK, BARE = 1, 2                  # marks of a donor; 0 = not sure


@dataclass
class Donor:
    """A crop with real ink: greys, the written face, what is ink, what is bare."""
    stack: np.ndarray             # uint8 [17, h, w], 0 = no data
    face: np.ndarray              # float32 [h, w]
    marks: np.ndarray             # uint8 [h, w]: 1 ink, 2 bare, 0 not sure
    fibres: float                 # > 0 the grain runs along x, < 0 along y
    source: str = ""

    @property
    def scroll(self):
        return self.source.split("/")[0]


@dataclass
class Laid:
    inked: np.ndarray             # uint8, the place with ink
    twin: np.ndarray              # uint8, the same prepared place without ink
    key: np.ndarray               # uint8: 1 ink, 0 bare, 255 unknown (the join and its rim)
    side: np.ndarray              # bool: columns that come from the donors
    face: np.ndarray              # float32, where the sheet's written face lies now


# ---------------------------------------------------------------- the sheet

def _sm(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def smooth_face(f, ok, s=5.):
    o = ok.astype(f4)
    return _sm(np.where(ok, f, 0).astype(f4), s) / (_sm(o, s) + 1e-3)


def sheet_face(V, mid=9.5):
    """The written face of the sheet near layer 8 -> face, where it is really found."""
    f = halfway_face(V, 78., mid=mid)
    ok = np.isfinite(f)
    m = smooth_face(np.where(ok, f, 0), ok)
    ok &= (np.abs(np.where(ok, f, 0) - m) < 2.5) & (np.abs(m - 8) <= 4)
    return np.where(ok, f, 0).astype(f4), ok


def _everywhere(f, ok, s=9.):
    """a face known in parts -> known everywhere, smooth"""
    o = ok.astype(f4)
    a = blur(np.where(ok, f, 0).astype(f4), s) / (blur(o, s) + 1e-4)
    mean = float(f[ok].mean())
    w = np.clip(blur(o, s) * 4, 0, 1)
    return (w * a + (1 - w) * mean).astype(f4)


def slide(V, up, a=4):
    """Every column moved up by `up` layers with a long (Lanczos) kernel, so the fine grain stays sharp."""
    X = V.astype(f4)
    n = len(V)
    z = np.arange(n, dtype=f4)[:, None, None] - up[None]
    k = np.floor(z).astype(int)
    t = (z - k).astype(f4)
    y, x = np.indices(up.shape)
    out, weight = np.zeros_like(z), np.zeros_like(z)
    for i in range(1 - a, a + 1):
        u = t - i
        c = np.sinc(u) * np.sinc(u / a)
        q = k + i
        q = np.where(q < 0, -q - 1, q)
        q = np.where(q >= n, 2 * n - 1 - q, q)
        out += c * X[np.clip(q, 0, n - 1), y[None], x[None]]
        weight += c
    return out / weight


def _greys(V, below, where, least=300):
    """mean grey at every depth below the face"""
    out = {}
    for d in DEPTHS:
        a = (below == d) & where
        if a.sum() > least:
            out[d] = V[a].mean()
    return out


def fibre_direction(V, face, bare):
    """> 0: the grain at the face runs along x, < 0: along y"""
    X = V.astype(f4)
    y, x = np.indices(face.shape)
    P = []
    for u in np.arange(-1., 3.):
        z = np.clip(face - u, 0, len(V) - 1.001)
        k = z.astype(int)
        a = z - k
        P.append(X[k, y, x] * (1 - a) + X[k + 1, y, x] * a)
    P = np.stack(P).astype(f4)
    o = bare.astype(f4)
    n = _sm(o, 5.) + 1e-3
    q = _sm(np.stack([p - _sm(p * o, 5.) / n for p in P]).mean(0), 1.)
    a, b = np.diff(q, axis=0)[:, :-1], np.diff(q, axis=1)[:-1]
    k = bare[:-1, :-1]
    a, b = (a[k]**2).mean(), (b[k]**2).mean()
    return float((a - b) / (a + b))


def fit_papyrus(place, donor):
    """The bare place in the donor's frame -> float stack, the face it has now.

    `donor` must have the place's size (see `embed`)."""
    X = donor.stack
    bare = donor.marks == BARE
    ok = (X > 0).all(0) & (donor.face > 1)
    f = np.where(ok, donor.face, 0)
    f = _everywhere(f, ok)
    f = np.where(ok, donor.face, f).astype(f4)
    f = blur(f, 1.5)
    f0, k0 = sheet_face(place)
    here = _everywhere(f0, k0, 5.)
    A = slide(place, (f - here).astype(f4))
    z = np.arange(len(place), dtype=f4)[:, None, None]
    below = np.rint(f[None] - z).astype(int)
    dv = X.astype(f4)
    of_place = _greys(A, below, np.ones_like(bare)[None])
    of_donor = _greys(dv, below, bare[None])
    ks = sorted(set(of_place) & set(of_donor))
    depth = np.clip(f[None] - z, ks[0], ks[-1])
    lo = np.interp(depth, ks, [of_place[d] for d in ks])
    # the grain: as strong as on the donor's bare papyrus, in the six layers under the face
    near = (below >= 0) & (below <= 5)
    fine = lambda V: np.stack([q - blur(q, 5.) for q in V])
    a, b = fine(A)[near].std(), fine(dv)[near & bare[None]].std()
    gain = float(np.clip(b / a, .6, 1.7))
    return ((A - lo) * gain + np.interp(depth, ks, [of_donor[d] for d in ks])).astype(f4), f


# ---------------------------------------------------------------- small helpers

def to_grey(a):
    return np.clip(np.rint(a), 1, 255).astype(np.uint8)


def ellipse(n):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def grow(m, n):
    return cv2.dilate(m.astype(np.uint8), ellipse(n)) > 0


def pieces(m, least=200):
    """the pieces of a shape of `least` px or more; slivers under 5 px width are taken off"""
    q = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, ellipse(5))
    n, label, stat, _ = cv2.connectedComponentsWithStats(q, connectivity=4)
    return np.isin(label, 1 + np.flatnonzero(stat[1:, 4] >= least)) if n > 1 else q > 0


def put(A, dy, dx, shape, fill=0):
    """out[y, x] = A[y + dy, x + dx]"""
    y, x = np.arange(shape[0]) + dy, np.arange(shape[1]) + dx
    ky, kx = (y >= 0) & (y < A.shape[-2]), (x >= 0) & (x < A.shape[-1])
    out = np.full(A.shape[:-2] + tuple(shape), fill, A.dtype)
    out[..., np.ix_(ky, kx)[0], np.ix_(ky, kx)[1]] = A[..., y[ky][:, None], x[kx][None]]
    return out


def embed(d, dy, dx, shape):
    """the donor's crop brought under a place of another size"""
    return Donor(put(d.stack, dy, dx, shape), put(d.face, dy, dx, shape), put(d.marks, dy, dx, shape), d.fibres, d.source)


def best_fit(o, ink):
    """Where in a donor's ink does the outline find most? -> share covered, dy, dx"""
    a, b = o[::2, ::2].astype(f4), ink[::2, ::2].astype(f4)
    n = (a.shape[0] + b.shape[0],) * 2 if o.shape[0] == o.shape[1] else (a.shape[0] + b.shape[0], a.shape[1] + b.shape[1])
    c = np.fft.irfft2(np.fft.rfft2(b, s=n) * np.conj(np.fft.rfft2(a, s=n)), s=n)
    i = int(c.argmax())
    y, x = divmod(i, n[1])
    y = int(y - n[0] if y >= b.shape[0] else y)
    x = int(x - n[1] if x >= b.shape[1] else x)
    return float(c.flat[i] / a.sum()), 2 * y, 2 * x


# ---------------------------------------------------------------- a whole stroke, moved

def main_stroke(marks, margin=22, least=600):
    """the donor's strokes that lie well inside its crop"""
    m = pieces(marks == INK, least)
    m[:margin] = m[-margin:] = False
    m[:, :margin] = m[:, -margin:] = False
    return grow(pieces(m, least), 5)


def all_ink(m, marks):
    """all sure ink of the crop: letters keep their neighbours"""
    inside = np.zeros_like(m)
    inside[8:-8, 8:-8] = True
    return grow(pieces((marks == INK) & inside, 150), 5) | m


def move(place, donor, stroke=None, far=60, lo=8, hi=16):
    """Lay the donor's stroke, untouched, on the bare place (same size as the donor's crop).

    It brings its rim and every px that is not surely bare, up to `far` px away.
    The cut runs `lo` to `hi` px outside of that."""
    m = main_stroke(donor.marks) if stroke is None else stroke
    base, f = fit_papyrus(place, donor)
    ink = all_ink(m, donor.marks)
    X = donor.stack
    full = (X > 0).all(0)
    keep = ink | ((distance(ink) <= far) & (donor.marks != BARE) & full)
    out = distance(keep)
    T = X.astype(f4)
    cost = np.where(full, difference(T, base, f), 400.)
    middle = np.zeros_like(m)
    middle[3:-3, 3:-3] = True
    inner = (out <= lo) & full
    outer = (out >= hi) | ~middle
    side = cheapest_cut(cost, inner & ~outer, outer) & full
    W = blend(np.where(full[None], T, base), base, side, (.5, .8, 1.6, 3.2), 4.)
    key = np.zeros(m.shape, np.uint8)
    key[side & (donor.marks != BARE)] = 255              # came with the stroke, but nobody is sure of it
    key[(distance(side) <= 6) & (distance(~side) <= 6)] = 255      # the join
    key[ink & side] = 1
    return Laid(to_grey(W), to_grey(base), key, side, f)


# ---------------------------------------------------------------- for the command line

def paint_moved(place, library, rng, tries=20):
    """One whole real stroke by lot on a bare place of the donors' size -> Laid, donor used."""
    for i in rng.permutation(len(library))[:tries]:
        d = library[int(i)]
        m = main_stroke(d.marks)
        if m.sum() >= 900 and place.shape == d.stack.shape:
            return move(place, d, m), [d.source]
    return None, []
