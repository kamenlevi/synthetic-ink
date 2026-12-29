"""Calculated ink on real bare papyrus.

1. You give a real bare place of a scan (17 layers) and any outline.
2. The painter measures the fine pattern of THIS papyrus: how strong every wave
   is in every layer, and how all pairs of layers hang together.
3. It draws a kind of ink by lot, between two of 887 real strokes that were
   measured beforehand. A kind of ink is only a change: what ink did to the
   pattern of its own papyrus, and its grey by depth.
4. Inside the outline this papyrus is changed the same way. Of all steps that
   give the wanted statistics the smallest is taken, so every fibre stays where
   it lies.
5. Under real ink the papyrus's own pattern runs on with .84 of its strength in
   the front layers, not with all of it. That small missing share is drawn anew
   over the WHOLE window, ink and bare alike, so that nothing in the making tells
   ink from bare papyrus.

No ink asked for (an empty outline): `inked` and `bare` are the same to the last
grey.
"""
from collections import namedtuple

import cv2
import numpy as np

from . import core as C
from .face import FACE, whole_face
from .kinds import Kinds

DEPTHS = np.arange(-4., 9.)        # layers under the face at which `grey` was measured
OWN = .35                          # share of what is special in one stroke (few windows, half of it is chance)
SHOWS = np.r_[np.full(9, .84), .92, np.ones(7)].astype(C.F4)   # how much of the papyrus's pattern runs on under real ink
STRENGTHS = (.7, 3.5)              # 1 = ordinary ink of these scrolls

Painted = namedtuple("Painted", "inked bare key info")


class Painter:
    def __init__(self, kinds=None):
        self.kinds = kinds or Kinds()
        self._mean_change = {}

    def mean_change(self, scroll):
        if scroll not in self._mean_change:
            i = C.power(self.kinds.mean_bare[scroll], -.5)
            self._mean_change[scroll] = C.log(i @ self.kinds.mean_ink[scroll] @ i)
        return self._mean_change[scroll]

    # ------------------------------------------------------------ the papyrus

    def papyrus(self, F, ok, home):
        """Statistics of the very papyrus that is painted on, leaning a little on the
        mean of a measured scroll."""
        good = C.inside(ok)
        step = 6
        while good[::step, ::step].sum() > 900:
            step += 2
        at = np.argwhere(good[::step, ::step]) * step
        mean = self.kinds.mean_bare[home]
        if len(at) < 20:
            return mean
        w = len(at) / (len(at) + 60.)
        return w * C.statistics(F, at) + (1 - w) * mean

    # ------------------------------------------------------------ the kind of ink

    def kind_by_lot(self, rng, H, strength, spread=0., scrolls=None):
        """A new kind of ink, between two measured ones: -> statistics of inked papyrus, grey by depth, notes"""
        K = self.kinds
        may = np.flatnonzero(np.isin(K.scroll, scrolls)) if scrolls else np.arange(len(K))
        i, j = (int(q) for q in rng.choice(may, 2))
        w = float(rng.uniform(0, 1))
        g = strength * float(np.exp(rng.normal() * spread))
        a, b = K.scroll[i], K.scroll[j]
        change = (g * (w * self.mean_change(a) + (1 - w) * self.mean_change(b))
                  + OWN * (w * K.own_change(i) + (1 - w) * K.own_change(j)))
        h = C.power(H, .5)
        power = np.einsum("yxaa->", H.real)

        def grey(k):
            s = K.scroll[k]
            rough = float(np.clip(np.sqrt(power / K.rough[k]), .5, 2.))
            return (g * K.mean_grey[s] + OWN * (K.grey[k] - K.mean_grey[s])) * rough
        return h @ C.exp(change) @ h, w * grey(i) + (1 - w) * grey(j), dict(strokes=(i, j), share=round(w, 2), strength=round(g, 2))

    @staticmethod
    def edge(outline, rng):
        """Where the ink fades out. Every stroke gets its own edge by lot: half way 2 to 12 px
        outside its outline, over 5 to 16 px."""
        n, c = cv2.connectedComponents(outline.astype(np.uint8))
        a = np.zeros(outline.shape, C.F4)
        for k in range(1, n):
            half, width = float(rng.uniform(2, 12)), float(rng.uniform(5, 16))
            a = np.maximum(a, C.smooth_step((half + width / 2 - C.signed_distance(c == k)) / width))
        return a.astype(C.F4)

    # ------------------------------------------------------------ paint

    def paint(self, stack, outline, seed=0, strength=None, spread=0., scrolls=None, home=None, face=None):
        """stack     uint8 [17, y, x], bare papyrus; 0 = no data
        outline   bool [y, x], where ink shall lie
        seed      a number or a numpy Generator; another seed is another ink
        strength  1 = ordinary ink; None = by lot from .7 to 3.5, evenly in the logarithm
        scrolls   take the ink's kind from these scrolls only ("0139", "0009B", "0841")
        home      the measured scroll whose papyrus is most like yours; None = PHerc 0139, or the first of your own kinds
        -> Painted(inked, bare, key, info); key: 1 ink, 0 bare, 255 not sure"""
        V, m = np.asarray(stack), np.asarray(outline) > 0
        if V.ndim != 3 or len(V) != C.LAYERS or V.dtype != np.uint8:
            raise ValueError(f"need 17 layers of 8 bit greys, found {V.shape} {V.dtype}")
        if m.shape != V.shape[1:]:
            raise ValueError(f"stack {V.shape[1:]} and outline {m.shape} differ in size")
        if min(m.shape) < 64 or max(m.shape) > 640:
            raise ValueError("paint windows of 64 to 640 px; cut larger pieces into windows")
        if home is None:
            home = "0139" if "0139" in self.kinds.scrolls else self.kinds.scrolls[0]
        rng = np.random.default_rng(seed)
        if strength is None:
            strength = float(np.exp(rng.uniform(*np.log(STRENGTHS))))
        ok = V.min(0) > 0
        if ok.mean() < .5:
            raise ValueError("more than half of this window has no data")
        f = whole_face(V)[0] if face is None else np.asarray(face, C.F4)
        X = np.where(ok[None], V, V[:, ok].mean(1)[:, None, None]).astype(C.F4)
        F = C.fine(C.shift_layers(X, (FACE - f).astype(C.F4)))
        H = self.papyrus(F, ok, home)
        S, grey, info = self.kind_by_lot(rng, H, strength, spread, scrolls)
        h, w = m.shape
        P = np.pad(F, ((0, 0), (0, C.PAD), (0, C.PAD)), mode="reflect")
        s = SHOWS[:, None, None]
        new = C.apply(rng.normal(size=P.shape).astype(C.F4), C.on_grid(C.root(H).astype(np.complex64), *P.shape[1:]))
        B = s * P + np.sqrt(1 - s * s) * new                    # the same papyrus, a small share drawn anew
        A = C.apply(B, C.on_grid(C.least_change(H, S).astype(np.complex64), *P.shape[1:]))[:, :h, :w]
        B = B[:, :h, :w]
        g = np.interp(FACE - np.arange(C.LAYERS, dtype=C.F4), DEPTHS, grey).astype(C.F4)[:, None, None]
        uneven = 1 + .2 * C.blur(rng.normal(size=m.shape), 9.) * 9 * 3.5       # ink isn't equally thick everywhere
        e = self.edge(m, rng)[None]

        def back(T):
            Y = X + C.shift_layers(T.astype(C.F4), (f - FACE).astype(C.F4))
            return np.where(ok[None], np.clip(np.rint(Y), 1, 255), 0).astype(np.uint8)
        key = np.where(m, 1, np.where(C.distance(m) >= 20 if m.any() else True, 0, 255)).astype(np.uint8)
        key[~ok] = 255
        return Painted(back(B - F + e * (A - B + g * uneven[None])), back(B - F), key, info)
