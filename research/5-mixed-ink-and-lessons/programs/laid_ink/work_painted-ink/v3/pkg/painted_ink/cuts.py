"""Join two stacks without a seam.

First the cheapest cut: the line along which the two papyri differ least, found
as the minimum cut of a graph over the pixels. Then every pattern size is joined
over a width of its own: fine grain over a hair, broad shades over a wide band.
"""
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

SIZES = (.8, 1.6, 3.2, 6.4)       # px; between these the patterns are split


def blur(a, s):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), s, borderType=cv2.BORDER_REFLECT)


def distance(m):
    """px to the nearest True"""
    return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5)


def difference(A, B, face):
    """How badly two stacks fit, column by column; layers near the face count most."""
    z = np.arange(len(A), dtype=np.float32)[:, None, None]
    w = np.exp(-.5 * ((face[None] - z - 1.5) / 3.)**2)
    return blur((np.abs(A - B) * w).sum(0) / w.sum(0), .8) + 1.


def cheapest_cut(cost, inner, outer):
    """`inner` px belong to the ink's stack, `outer` px to the place; in the band
    between them the cheapest line is found. -> bool, True on the ink's side"""
    n = cost.size
    idx = np.arange(n).reshape(cost.shape)
    band = ~(inner | outer)
    near = cv2.dilate(band.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    c = np.clip(cost * 20, 1, 20000)
    rows, cols, caps = [], [], []
    straight = [(np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:])]
    slanted = [(np.s_[:-1, :-1], np.s_[1:, 1:]), (np.s_[:-1, 1:], np.s_[1:, :-1])]
    for pairs, length in ((straight, 1), (slanted, 1.41)):
        for a, b in pairs:
            k = near[a] & near[b]
            w = (c[a] + c[b])[k].astype(np.int32)
            w = (w / length).astype(np.int32) + 1
            p, q = idx[a][k], idx[b][k]
            rows += [p, q]
            cols += [q, p]
            caps += [w, w]
    never = 2**29
    source, sink = n, n + 1
    p, q = idx[inner & near], idx[outer & near]
    rows += [np.full(len(p), source), q]
    cols += [p, np.full(len(q), sink)]
    caps += [np.full(len(p), never), np.full(len(q), never)]
    graph = csr_matrix((np.concatenate(caps).astype(np.int32), (np.concatenate(rows), np.concatenate(cols))), shape=(n + 2, n + 2))
    rest = graph - maximum_flow(graph, source, sink, method="dinic").flow
    rest.data = np.where(rest.data > 0, 1, 0)
    rest.eliminate_zeros()
    side = np.zeros(n + 2, bool)
    side[breadth_first_order(rest, source, return_predecessors=False)] = True
    return (side[:n].reshape(cost.shape) & near) | (inner & ~near) | inner


def levels(V):
    """a stack and its four smoother copies"""
    return [V, *[np.stack([blur(a, s) for a in V]) for s in SIZES]]


def blend(ink, place, side, widths, last, back=(0, 0, 0, 0)):
    """`ink` where `side` is True, `place` elsewhere; pattern size i joined over widths[i] px.

    A mixture of two papyri has weaker grain than either; back[i] = 1 brings size i back to full strength."""
    b = side.astype(np.float32)
    I, P = levels(ink), levels(place)
    out = 0
    for i, s in enumerate(widths):
        v = blur(b, s)[None]
        w = v * (I[i] - I[i + 1]) + (1 - v) * (P[i] - P[i + 1])
        out = out + (w / np.sqrt(v**2 + (1 - v)**2)**back[i] if back[i] else w)
    v = blur(b, last)[None]
    return out + v * I[4] + (1 - v) * P[4]
