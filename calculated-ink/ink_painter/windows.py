"""Endless training windows: every one with a new ink, new strokes and an answer key."""
import numpy as np

from . import core as C
from .painter import Painter
from .strokes import lay_strokes


def cut_outline(maps, rng, size, share=(.08, .40), tries=400):
    """Strokes as writing stands: a cut out of one of your own label maps
    (1 = ink, 0 = bare, 255 = not sure), turned or flipped, up to 15 % larger or
    smaller, with 8 to 40 % ink."""
    import cv2
    for _ in range(tries):
        L = maps[int(rng.integers(len(maps)))]
        n = int(round(size * rng.uniform(.87, 1.15)))
        if min(L.shape) <= n:
            continue
        y, x = (int(rng.integers(0, s - n)) for s in L.shape)
        c = np.asarray(L[y:y + n, x:x + n])
        if not share[0] < (c == 1).mean() < share[1] or (c == 255).mean() > .5:
            continue
        m = cv2.resize((c == 1).astype(C.F4), (size, size), interpolation=cv2.INTER_AREA) > .5
        m = np.rot90(m, int(rng.integers(4)))
        return (m[:, ::-1] if rng.random() < .5 else m).copy()
    raise ValueError("no cut with 8 to 40 % ink found in these label maps")


def windows(papyrus, n, size=128, seed=0, maps=None, strength=None, painter=None, margin=16, scale=1., **how):
    """Yield n times (inked, bare, key, notes).

    papyrus   list of bare stacks uint8 [17, y, x], each at least size + 2 * margin px wide
    maps      your label maps for the outlines; without them pen strokes made up by lot
    The painter works on a frame of `margin` px more than you get, so no edge shows."""
    rng = np.random.default_rng(seed)
    P = painter or Painter()
    s = size + 2 * margin
    big = [V for V in papyrus if min(V.shape[1:]) >= s]
    if not big:
        raise ValueError(f"every piece of papyrus is smaller than {s} px")
    made = tries = 0
    while made < n:
        tries += 1
        if tries > 20 * n + 100:
            raise ValueError("these pieces of papyrus have too many holes, or no face was found in them")
        i = int(rng.integers(len(big)))
        y, x = (int(rng.integers(0, d - s + 1)) for d in big[i].shape[1:])
        W = big[i][:, y:y + s, x:x + s]
        ok = W.min(0) > 0
        if ok.mean() < .98:
            continue
        m = cut_outline(maps, rng, s) if maps else lay_strokes(ok, rng, share=float(rng.uniform(.1, .35)), margin=2, scale=scale)
        c = np.s_[margin:margin + size, margin:margin + size]
        if m[c].mean() < .05:
            continue
        try:
            p = P.paint(W, m, rng, strength, **how)
        except ValueError:
            continue
        made += 1
        yield p.inked[(slice(None),) + c], p.bare[(slice(None),) + c], p.key[c], dict(p.info, papyrus=i, y=y + margin, x=x + margin)
