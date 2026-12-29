"""Measure the ink of your own scroll and paint with it.

    kinds = measure([(stack, inkmap), ...], scroll="9999")      # inkmap: 1 ink, 0 bare, 255 not sure
    Painter(kinds) ...                                          # or kinds.save(folder)

Every pair is one real stroke with bare papyrus beside it: 17 layers, about 160 px
wide, at least 900 px of ink and 900 px of bare papyrus. Take 25 strokes or more:
a single stroke holds few windows of 24 px, so what is special in it is half chance.

The 887 kinds that come with the painter were measured by the same steps on 160 px
crops, but on an older estimate of the written face, .1 to .5 layers further in. Give
a face of your own as a third item, (stack, inkmap, face), if you have a better one."""
import cv2
import numpy as np

from . import core as C
from . import kinds as K
from .face import FACE, spread_face, whole_face
from .painter import DEPTHS


def along(V, f):
    """Greys at DEPTHS layers under the face f."""
    X, out = V.astype(C.F4), []
    y, x = np.indices(f.shape)
    for u in DEPTHS:
        z = np.clip(f - u, 0, len(V) - 1.001)
        k = z.astype(int)
        a = z - k
        out.append(X[k, y, x] * (1 - a) + X[k + 1, y, x] * a)
    return np.stack(out)


def one_stroke(V, inkmap, face=None, most=60):
    """-> statistics of ink and of the bare papyrus beside it, windows used for each, grey by depth; None if there is too little"""
    ok = V.min(0) > 0
    if face is None:
        try:
            f, _ = whole_face(V)
        except ValueError:          # no clear face: leave this stroke out
            return None
    else:
        ok &= np.nan_to_num(face) > 1
        f = spread_face(face, ok, 5.)
    X = np.where(ok[None], V, V[:, ok].mean(1)[:, None, None]).astype(C.F4)
    S = C.shift_layers(X, (FACE - f).astype(C.F4))
    ink = cv2.morphologyEx((inkmap == 1).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    ink, bare = ink & ok, (inkmap == 0) & ok
    if ink.sum() < 900 or bare.sum() < 900:
        return None
    F, out = C.fine(S), []
    for m, step in ((ink, 3), (bare, 5)):
        at = np.argwhere(C.inside(m)[::step, ::step]) * step
        if len(at) < 8:
            return None
        at = at[np.random.default_rng(0).permutation(len(at))[:most]]
        out += [C.statistics(F, at), len(at)]
    G = along(np.clip(V, 1, 255), f if face is None else spread_face(face, ok, 9.))
    ink = (inkmap == 1) & ok
    return (*out, G[:, ink].mean(1) - G[:, bare].mean(1))


class Measured(K.Kinds):
    """A set of kinds held in memory; use it like the one that comes with the painter."""

    def __init__(self, scroll, ink, n_ink, bare, n_bare, grey):
        self.scroll = np.array([str(scroll)] * len(ink))
        self.scrolls = [str(scroll)]
        self.mean_ink = {str(scroll): ink.mean(0)}
        self.mean_bare = {str(scroll): bare.mean(0)}
        self.grey = np.asarray(grey, np.float32)
        self.mean_grey = {str(scroll): np.median(self.grey, 0)}

        def lean(S, n, mean):          # few windows: lean on the scroll's mean
            w = (n / (n + 25.))[:, None, None, None, None]
            return w * S + (1 - w) * mean
        ink = lean(ink, np.asarray(n_ink, float), self.mean_ink[str(scroll)])
        bare = lean(bare, np.asarray(n_bare, float), self.mean_bare[str(scroll)])
        self.rough = np.einsum("nyxaa->n", bare.real)
        m = C.power(self.mean_bare[str(scroll)], -.5)
        mean = C.log(m @ self.mean_ink[str(scroll)] @ m)
        self.changes = []
        for a, b in zip(ink, bare):
            i = C.power(b, -.5)
            self.changes.append(C.log(i @ a @ i) - mean)

    def own_change(self, k):
        return self.changes[k]

    def save(self, folder):
        K.save(folder, self.scroll, self.grey, self.rough, self.changes, self.mean_ink, self.mean_bare, self.mean_grey)


def measure(pairs, scroll="mine"):
    rows = [r for r in (one_stroke(*p) for p in pairs) if r is not None]
    if len(rows) < 8:
        raise ValueError(f"only {len(rows)} strokes had enough ink and bare papyrus; 25 or more are good")
    a, n, b, k, g = (np.array(v) for v in zip(*rows))
    return Measured(scroll, a, n, b, k, g)
