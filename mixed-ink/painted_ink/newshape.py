"""Any outline, filled with real ink, on any bare papyrus.

  1. cover    the outline is covered with patches of real ink. The first patch stays
              as it was scanned; the others are brought into its frame (depth, greys,
              grain) and sewn on along cheapest cuts.
  2. papyrus  the bare place is fitted to that ink: bent to the same depth, then
              given, spot by spot and layer by layer through the whole stack, the greys
              and the grain of the papyrus that lay beside the ink at home.
  3. set in   ink and papyrus are joined along the cheapest line.

Ink reaches further than its label: about 10 px at home. So a patch brings 10 px round
its label with it, and the ink is laid 10 px wider than the outline.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .cuts import blend, blur, cheapest_cut, difference, distance, levels
from .realink import BARE, INK, Donor, Laid, _everywhere, best_fit, ellipse, pieces, put, sheet_face, slide, to_grey

f4 = np.float32
REACH = 10                        # px that ink reaches beyond its label
IN, OUT = 2, 5                    # the rim's cut runs between IN px inside and OUT - 1 px outside of that
RING = 20                         # px round the outline that the key leaves open
NEAR, FAR = 12, 60                # px from the ink: the papyrus beside it
SPOT = 14.                        # px over which "spot by spot" is measured
BELOW = np.arange(-4., 9.)        # depths below the face, in layers


def grow(m, n):
    """n px wider"""
    return cv2.dilate(m.astype(np.uint8), ellipse(2 * n + 1)) > 0


# ---------------------------------------------------------------- what papyrus is like

def bands(V):
    """a stack split into four pattern sizes and the broad shades"""
    L = levels(V)
    return [a - b for a, b in zip(L[:-1], L[1:])], L[-1]


def along(V, face):
    """greys along the face -> [depths, h, w]"""
    X = V.astype(f4)
    y, x = np.indices(face.shape)
    out = []
    for u in BELOW:
        z = np.clip(face - u, 0, len(V) - 1.001)
        k = z.astype(int)
        a = z - k
        out.append(X[k, y, x] * (1 - a) + X[k + 1, y, x] * a)
    return np.stack(out).astype(f4)


def about(V, face, m):
    """greys by depth, and grain (log of its strength) by size and depth, over the px m"""
    P = along(V, face)
    q = np.broadcast_to(m, P.shape)
    X = np.where(q, P, (P * q).sum((1, 2), keepdims=True) / max(1, m.sum()))
    b, _ = bands(X.astype(f4))
    e = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return X[:, m].mean(1), np.stack([np.log((a[:, e]**2).mean(1) + .05) for a in b])


def refit(A, face, now, want, most=1.6):
    """greys and grain of a stack brought from `now` to `want`, both from about()"""
    z = np.arange(len(A), dtype=f4)[:, None, None]
    u = np.clip(face[None] - z, BELOW[0], BELOW[-1])
    b, W = bands(A.astype(f4))
    W = W + np.interp(u, BELOW, want[0] - now[0]).astype(f4)
    for i in range(4):
        gain = np.clip(np.exp((want[1][i] - now[1][i]) / 2), 1 / most, most)
        W = W + b[i] * np.interp(u, BELOW, gain).astype(f4)
    return W.astype(f4)


# ---------------------------------------------------------------- the ink

def turn(A, t):
    """mirrored up-down (1), left-right (2), both (3): the fibres keep their direction"""
    A = A[..., ::-1, :] if t & 1 else A
    return A[..., ::-1] if t & 2 else A


@dataclass
class Patch:
    """a donor put under the place"""
    stack: np.ndarray
    face: np.ndarray
    full: np.ndarray              # the scan has data here
    ink: np.ndarray               # its ink, REACH px beyond the label
    label: np.ndarray
    like: tuple                   # about() of the bare papyrus round the ink
    source: str


def home(d):
    """about() of a donor's bare papyrus, measured once"""
    if not hasattr(d, "_like"):
        k = sheet_face(d.stack, 8.)[1]
        d._like = about(d.stack, d.face, (d.marks == BARE) & k & (d.stack > 0).all(0))
        d._reach = grow(d.marks == INK, REACH)
    return d._like


def patch(d, t, dy, dx, shape):
    get = lambda A: put(turn(A, t), dy, dx, shape)
    X, f = get(d.stack), get(d.face)
    full = (X > 0).all(0) & (f > 1)
    like = home(d)
    return Patch(X.astype(f4), f, full, get(d._reach) & full, get(d.marks == INK) & full, like, d.source)


CHOICE = 3                        # a patch is drawn by lot from this many best donors


def candidates(left, donors, like, least):
    """the donors (four ways round) that cover the open part best; papyrus unlike `like` counts against them"""
    out = []
    for i, d in enumerate(donors):
        own = home(d)
        off = .08 * np.abs(own[1] - like[1]).mean() + .004 * np.abs(own[0] - like[0]).mean()
        for t in range(4):
            share, dy, dx = best_fit(left, turn(d._reach, t))
            if share >= least:
                out.append((share - off, i, t, dy, dx))
    return sorted(out, key=lambda a: -a[0])[:CHOICE]


def into_frame(p, face, like):
    """a patch bent to the frame's face and brought to its greys and grain"""
    there = _everywhere(np.where(p.full, p.face, 0), p.full, 5.)
    X = filled(p.stack, p.full)
    return refit(slide(X, (face - there).astype(f4)), face, p.like, like)


def sew(T, got, A, g, face):
    """A (known where g) joined to T (known where got) along the cheapest cut, then size by size"""
    new, both = g & ~got, g & got
    side = new
    if both.sum() > 80:
        cost = np.where(both, difference(T, A, face), 1.)
        side = (cheapest_cut(cost, new, ~g | (got & (distance(new) > 9))) & g) | new
    known = got | g

    def fade(V, k):                                     # past the known px the stack fades on
        c = blur(k.astype(f4), 2.5) + 1e-3
        return np.where(known[None], np.where(k[None], V, np.stack([blur(a * k, 2.5) for a in V]) / c[None]), 0).astype(f4)
    W = blend(fade(A, g), fade(T, got), side, (.5, .8, 1.4, 2.4), 3.2, BACK)
    W = np.where((got & (distance(side) > 8))[None], T, W)          # farther off nothing is touched
    return np.where(known[None], W, 0).astype(f4), known


BACK = (0, 0, 0, .6)              # only the broadest grain is brought back to strength at a join


def filled(V, k, s=5.):
    """px outside k filled from their surroundings: an empty border would count as a hard edge, that is as grain"""
    w = blur(k.astype(f4), s)
    far = np.clip(w * 20, 0, 1)
    mean = (V * k).sum((1, 2)) / max(1, k.sum())
    return np.stack([np.where(k, a, blur(a * k, s) / (w + 1e-3) * far + m * (1 - far)) for a, m in zip(V, mean)]).astype(f4)


class Beside:
    """what the papyrus beside the ink is like at home: greys and grain round every spot, layer by layer"""

    def __init__(self, shape):
        self.weight = np.zeros(shape[1:], f4)
        self.greys = np.zeros(shape, f4)
        self.grain = np.zeros((4,) + tuple(shape), f4)

    def add(self, V, m, full):
        V = filled(V, full)
        m = m & (distance(~full) > 6)
        self.weight += blur(m.astype(f4), SPOT)
        split = bands(V)[0]
        for k in range(len(V)):
            self.greys[k] += blur(V[k] * m, SPOT)
            for i in range(4):
                self.grain[i, k] += blur(split[i][k]**2 * m, SPOT)


@dataclass
class Covered:
    stack: np.ndarray             # the ink, 0 where nothing is known
    got: np.ndarray               # bool, where it is known
    outline: np.ndarray           # the outline as far as it could be covered
    face: np.ndarray
    like: tuple
    beside: Beside = None         # the papyrus beside the ink of all patches
    used: list = field(default_factory=list)


def beside_ink(p):
    d = distance(p.label)
    return p.full & (d > NEAR) & (d <= FAR)


def cover(outline, donors, like, rng, least=.96):
    """The outline filled with real ink -> Covered, or None.

    `donors`: a list to choose from; `like`: about() of the place, so that ink from like papyrus is taken."""
    shape = outline.shape
    n, label = cv2.connectedComponents(grow(outline, REACH + OUT + 3).astype(np.uint8), connectivity=8)
    strokes = sorted((outline & (label == i) for i in range(1, n)), key=lambda m: -m.sum())
    out = None
    beside = Beside((len(donors[0].stack),) + shape)
    for m in strokes:
        wide = grow(m, REACH)
        want, core = grow(wide, OUT + 3), grow(wide, 2)
        big = max(1., m.sum() / 7000)
        T, got = np.zeros((len(donors[0].stack),) + shape, f4), np.zeros(shape, bool)
        used, frame = [], None if out is None else (out.face, out.like)
        while (core & ~got).sum() > .03 * core.sum() and len(used) < 5 * big:
            left = core & ~got
            rest = used[-min(4, len(donors) // 2):] if used else []          # not the same donor again at once
            free = [d for d in donors if d.source not in rest]
            c = candidates(left, free, like if frame is None else frame[1], (.15 if used else .35) / big)
            if not c:
                break
            _, i, t, dy, dx = c[int(rng.integers(len(c)))]
            p = patch(free[i], t, dy, dx, shape)
            g = p.ink & want
            if (g & left).sum() < 50:
                break
            if frame is None:                            # the first patch sets the frame and stays untouched
                frame = (_everywhere(np.where(p.full, p.face, 0), p.full), p.like)
                A = p.stack
            else:
                A = into_frame(p, *frame)
            if got.any():
                T, got = sew(T, got, A, g, frame[0])
            else:
                T, got = np.where(g[None], A, 0).astype(f4), g
            beside.add(A, beside_ink(p), p.full)
            used.append(p.source)
        if not used or (m & ~got).sum() > (1 - least) * m.sum():
            continue
        m = m & (cv2.morphologyEx(got.astype(np.uint8), cv2.MORPH_CLOSE, ellipse(5)) > 0)
        if out is None:
            out = Covered(T, got, m, *frame, beside)
        else:
            out.stack, out.got, out.outline = np.where(got[None], T, out.stack), out.got | got, out.outline | m
        out.used += used
    return out


# ---------------------------------------------------------------- the papyrus

def fit_place(place, ink, rounds=2):
    """The bare place fitted to the ink -> float stack."""
    ok = (place > 0).all(0)
    f0, k0 = sheet_face(place)
    here = _everywhere(f0, k0 & ok)
    X = filled(place.astype(f4), ok)
    A = slide(X, (ink.face - here).astype(f4))
    # greys and grain by depth below the face, for the whole place at once
    A = refit(A, ink.face, about(np.clip(A, 1, 255), ink.face, ok), ink.like)
    # then spot by spot, in every layer of the stack
    o = ok.astype(f4)
    no = blur(o, SPOT) + 1e-3
    b = ink.beside.weight
    trust = b / (b + .015)                              # 0 where the ink's homes have no papyrus to show
    at_place = lambda v: blur(v * o, SPOT) / no
    broad = lambda e: np.stack([e[max(0, k - 1):k + 2].mean(0) for k in range(len(e))])
    n = len(place)
    greys = ink.beside.greys / (b + 1e-3)
    grain = [broad(g / (b + 1e-3)) for g in ink.beside.grain]
    for _ in range(rounds):
        A = A + np.stack([trust * (greys[k] - at_place(A[k])) for k in range(n)])
        b4, W = bands(A.astype(f4))
        for v, e in zip(b4, grain):
            now = broad(np.stack([at_place(a**2) for a in v]))
            W = W + v * np.clip(np.exp(trust[None] * .5 * (np.log(e + .05) - np.log(now + .05))), .5, 2.2)
        A = W.astype(f4)
    return A


def set_in(ink, base):
    """The ink joined to the fitted papyrus along the cheapest rim -> stack, the ink's side."""
    wide = grow(ink.outline, REACH)
    got = ink.got & grow(wide, OUT + 3)
    A = np.where(got[None], ink.stack, base)
    outer = (distance(wide) >= OUT) | ~got
    side = cheapest_cut(np.where(got, difference(A, base, ink.face), 400.), (distance(~wide) > IN) & got & ~outer, outer) & got
    k = blur(got.astype(f4), 2.)[None] + 1e-3
    v = np.clip(k * 3, 0, 1)
    A = np.where(got[None], ink.stack, np.stack([blur(a * got, 2.) for a in ink.stack]) / k * v + base * (1 - v))
    return blend(A.astype(f4), base, side, (.5, .7, 1.1, 1.8), 2.2, BACK), side


def paint(place, outline, library, rng, tries=4):
    """Any outline on any bare place with ink from the library -> Laid, donors used (or None, [])."""
    gone = (place == 0).any(0)                          # no data: stays so, and nothing is laid there
    outline = (np.asarray(outline) > 0) & ~gone
    if not outline.any():
        return None, []
    f, k = sheet_face(place)
    if (k & ~gone).sum() < 2000:
        return None, []
    like = about(place, _everywhere(f, k & ~gone), k & ~gone)
    ink = None
    for scroll in rng.permutation(sorted({d.scroll for d in library}))[:tries]:
        ink = cover(outline, [d for d in library if d.scroll == scroll], like, rng)
        if ink is not None:
            break
    if ink is None:
        return None, []
    base = fit_place(place, ink)
    W, side = set_in(ink, base)
    key = np.where(distance(outline) <= RING, 255, 0).astype(np.uint8)
    key[ink.outline & side] = 1
    key[gone] = 255
    inked, twin = to_grey(W), to_grey(base)
    inked[:, gone] = twin[:, gone] = place[:, gone]
    return Laid(inked, twin, key, side, ink.face), ink.used
