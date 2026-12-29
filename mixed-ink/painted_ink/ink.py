"""Paint calculated ink onto real bare papyrus.

Ink is laid as a thin film of matter on the written face of the sheet. The film
is passed through the scan's own response (response.py) and the result is ADDED
to the real stack. Nothing is cut out and nothing is pasted, so there is no
seam. Where no ink reaches, the stack keeps its bytes.
"""
import numpy as np
from scipy import fft as sf
from scipy import ndimage as ndi

from . import face as FA
from . import response as RE

DEFAULTS = dict(
    mass=25.,         # film mass inside the outline, grey x voxels
    vary=.5,          # spread of the mass inside a stroke, share of the mean
    grain=3.,         # size of that spread's spots (px)
    edge=1.5,         # softness of the outline (px)
    depth=.15,        # middle of the film, voxels outward from the face; negative = soaked in
    soak=.3,          # its spread in depth (voxels)
    cover=0.,         # share of the papyrus' own fine pattern that the ink hides
    ownb=(),          # strength of the ink's own pattern in waves of 2-4, 4-8, 8-17, 17-34 px
    thick=1.,         # thickness (voxels) of the skin in which that happens
    bind=0.,          # share by which ink evens out loose fibres round the face
    plate=0.,         # > 0: the film is cracked into plates of this size (px)
    crack=1.,         # width of the cracks (px)
    lost=0.,          # share of the plates that have come off
    pvar=.4,          # spread of the plates' thickness
    massrange=(),     # (lo, hi): every stroke draws its own mass, log-even
    soakrange=(),     # (lo, hi): every stroke draws its own soak, log-even
    platep=1.,        # share of the strokes that are cracked at all
    strength=1.,      # one factor on everything
    side=1,           # +1: written face looks to high layer numbers, -1: to low ones
    thr=78.,          # grey half way between air and papyrus
    mid=7.5,          # the layer near which the sheet is sought
    reach=5,          # how far from there (layers)
    face="threshold", # "threshold" or "halfway" (crowded rolls)
    shift=0.,         # moves the face outward (layers)
    scan=None,        # the scan's own numbers, see response.DEFAULT_SCAN
)
R = 7                 # half width of the response cube (voxels)


def settings(recipe=None, **changes):
    p = dict(DEFAULTS, **(recipe or {}))
    p.update(changes)
    unknown = set(p) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    return p


def find_face(V, p):
    find = {"threshold": FA.threshold_face, "halfway": FA.halfway_face}[p["face"]]
    f = find(V, p["thr"], p["mid"], p["reach"], p["side"])
    return f + p["side"] * p["shift"] if p["shift"] else f


def _field(shape, sigma, rng):
    """Smooth random picture with mean 0 and spread 1."""
    g = rng.standard_normal(shape).astype(np.float32)
    g = ndi.gaussian_filter(g, sigma, mode="wrap") if sigma > 0 else g
    return g / g.std()


def _plates(shape, size, crack, lost, pvar, rng, q=4):
    """Thickness of a cracked film, mean 1; drawn on a grid q times finer."""
    from scipy.spatial import cKDTree
    h, w = shape
    g = size * .93
    ny, nx = int(h / (g * .866)) + 6, int(w / g) + 6
    i, j = np.indices((ny, nx))
    P = np.stack([(i - 2.5) * g * .866, (j - 2.5 + .5 * (i % 2)) * g], -1).reshape(-1, 2)
    P = P + rng.normal(0, .22 * g, (ny * nx, 2))
    y, x = np.meshgrid((np.arange(h * q) + .5) / q - .5, (np.arange(w * q) + .5) / q - .5, indexing="ij")
    a, b = (ndi.zoom(_field((h // 2 + 2, w // 2 + 2), max(size / 8, .6), rng), 2 * q, order=1)[:h*q, :w*q] * .1 * size
            for _ in range(2))
    d, k = cKDTree(P).query(np.stack([y + a, x + b], -1).reshape(-1, 2), k=2)
    gap = (d[:, 1] - d[:, 0]) / 2
    s = np.sqrt(np.log(1 + pvar**2))
    t = np.exp(s * rng.standard_normal(len(P)) - s * s / 2) * (rng.random(len(P)) >= lost)
    c = crack / 2 * np.exp(.4 * rng.standard_normal(len(P)))
    T = np.where(gap > (c[k[:, 0]] + c[k[:, 1]]) / 2, t[k[:, 0]], 0)
    T = T.reshape(h, q, w, q).mean((1, 3)).astype(np.float32)
    return T / max(T.mean(), 1e-3)


def _film(f, outline, p, rng):
    """Mass of the film in every column."""
    m = outline.astype(np.float32)
    if p["edge"]:
        m = ndi.gaussian_filter(m, p["edge"])
    M = p["mass"] * m
    if p["vary"]:
        s = np.sqrt(np.log(1 + p["vary"]**2))
        M = M * np.exp(s * _field(m.shape, p["grain"], rng) - s * s / 2)
    return np.where(np.isfinite(f), M, 0)


def _matter(V, scan):
    """The stack taken back through the scan's response, as far as it can be seen."""
    L, h, w = V.shape
    pad = 8
    P = np.pad(V.astype(np.float32), ((pad, pad), (0, 0), (0, 0)), mode="edge")
    s = [sf.next_fast_len(k, real=True) for k in P.shape]
    f = [np.fft.fftfreq(k) for k in s[:2]] + [np.fft.rfftfreq(s[2])]
    r = np.sqrt(f[0][:, None, None]**2 + f[1][None, :, None]**2 + f[2][None, None, :]**2).astype(np.float32)
    T = 1 / (1 + (r / .27)**8)
    K = RE.scan_filter(scan)(r)
    back = sf.irfftn(sf.rfftn(P, s) * (T / np.maximum(K, .2)).astype(np.float32), s)
    return back[pad:pad+L, :h, :w].astype(np.float32)


def _skin_pattern(V, f, p):
    """The papyrus' own fine pattern at the film's depth, and where it is known."""
    G = _matter(V, p["scan"])
    ok = np.isfinite(f) & (V.min(0) > 0)
    z = np.clip(np.where(ok, f, 0) + p["side"] * p["depth"], 0, len(V) - 1.001)
    i = z.astype(int)
    y, x = np.indices(ok.shape)
    H = G[i, y, x] * (1 - z + i) + G[i + 1, y, x] * (z - i)
    slow = ndi.gaussian_filter(np.where(ok, H, 0), 6) / (ndi.gaussian_filter(ok * 1., 6) + 1e-3)
    return np.where(ok, H - slow, 0).astype(np.float32), ok


def _around(outline, room):
    """Box round the outline, as (y0, y1, x0, x1)."""
    y, x = np.nonzero(outline)
    return (max(y.min() - room, 0), min(y.max() + room + 1, outline.shape[0]),
            max(x.min() - room, 0), min(x.max() + room + 1, outline.shape[1]))


def _soft(o, p):
    o = o.astype(np.float32)
    return ndi.gaussian_filter(o, p["edge"]) if p["edge"] else o


def _hide_and_replace_pattern(M, V, f, outline, p, rng):
    """Ink hides part of the fibres' fine pattern and brings a pattern of its own."""
    y0, y1, x0, x1 = _around(outline, 40)
    box = np.s_[y0:y1, x0:x1]
    H, ok = _skin_pattern(V[:, y0:y1, x0:x1], f[box], p)
    rng.standard_normal(H.shape)          # one unused draw, kept so that a seed gives the tested bytes
    N = np.zeros(H.shape, np.float32)
    for (u, v), strength in zip(((2.1, 4.3), (4.3, 8.5), (8.5, 17.), (17., 34.)), p["ownb"]):
        if strength:
            e = rng.standard_normal(H.shape).astype(np.float32)
            e = (ndi.gaussian_filter(e, u * .187, mode="wrap") if u > 2.2 else e) - ndi.gaussian_filter(e, v * .187, mode="wrap")
            N = N + strength / p["thick"] * e / e.std()
    M = M.copy()
    M[box] += np.where(ok, _soft(outline[box], p) * p["thick"] * (N - p["cover"] * H), 0)
    return M


def _bind_fibres(D, V, f, outline, p):
    """Ink glues loose fibres down: the pattern round the face gets weaker."""
    y0, y1, x0, x1 = _around(outline, 24)
    box = np.s_[y0:y1, x0:x1]
    G = _matter(V[:, y0:y1, x0:x1], p["scan"])
    ok = np.isfinite(f[box])
    fs = ndi.gaussian_filter(np.where(ok, f[box], 0), 3) / (ndi.gaussian_filter(ok * 1., 3) + 1e-3)
    d = (fs[None] - np.arange(len(V))[:, None, None]) * p["side"]
    window = 1 / (1 + np.exp(-(d + 2.5) / .3)) / (1 + np.exp((d - 1.5) / .3))
    o = np.where(ndi.gaussian_filter(ok * 1., 3) > .3, _soft(outline[box], p), 0)
    D[R:R+len(V), y0:y1, x0:x1] += -min(p["bind"], 1.) * window * o[None] * (G - ndi.gaussian_filter(G, (0, 6, 6)))
    return y0, y1, x0, x1


def _one_box(V, outline, p, seed, f):
    """What the ink of one box adds to the stack, and the film's mass a column."""
    k = p["strength"]
    p = dict(p, mass=p["mass"] * k, cover=min(p["cover"] * k, 1.), ownb=tuple(a * k for a in p["ownb"]), bind=p["bind"] * k)
    rng = np.random.default_rng(seed)
    cracked = _plates(outline.shape, p["plate"], p["crack"], p["lost"], p["pvar"],
                      np.random.default_rng(rng.integers(2**32))) if p["plate"] else None
    M = _film(f, outline, p, rng)
    if cracked is not None:
        M = M * cracked
    L = len(V)
    D = np.zeros((L + 2 * R,) + M.shape, np.float32)      # matter added, with room above and below
    known = outline.any() and np.isfinite(f).any()
    y, x = np.nonzero(M > 1e-3)
    if (p["cover"] or p["ownb"]) and known:
        M = _hide_and_replace_pattern(M, V, f, outline, p, rng)
        y, x = np.nonzero(np.abs(M) > 1e-3)
    bound = _bind_fibres(D, V, f, outline, p) if p["bind"] and known else None
    if not len(y):
        if bound is None:
            return np.zeros(V.shape, np.float32), M
        yb, xb = np.array([bound[0], bound[1] - 1]), np.array([bound[2], bound[3] - 1])
    else:
        yb, xb = y, x
    # lay the film: a few thin sheets round its middle, each shared by two layers
    z = f[y, x] + p["side"] * p["depth"]
    n = (5 if p["soak"] <= .9 else 2 * int(np.ceil(1.6 * p["soak"] / .4)) + 1) if p["soak"] else 1
    q = np.linspace(-1.6, 1.6, n) if n > 1 else np.zeros(1)
    w = np.exp(-q * q / 2)
    w /= w.sum()
    for a, b in zip(q, w):
        t = np.clip(z + a * p["soak"], -R, L + R - 1.001)
        i = np.floor(t).astype(int)
        u = t - i
        np.add.at(D, (i + R, y, x), M[y, x] * b * (1 - u))
        np.add.at(D, (i + R + 1, y, x), M[y, x] * b * u)
    # through the scan's response
    a0, a1, b0, b1 = max(yb.min() - R, 0), yb.max() + R + 1, max(xb.min() - R, 0), xb.max() + R + 1
    if bound:
        a0, a1, b0, b1 = min(a0, bound[0]), max(a1, bound[1]), min(b0, bound[2]), max(b1, bound[3])
    c = D[:, a0:a1, b0:b1]
    K = RE.kernel(p["scan"], R)
    s = [sf.next_fast_len(c.shape[i] + 2 * R, real=True) for i in range(3)]
    o = sf.irfftn(sf.rfftn(c, s) * sf.rfftn(K, s), s)
    o = o[R:R+c.shape[0], R:R+c.shape[1], R:R+c.shape[2]][R:R+L]
    out = np.zeros(V.shape, np.float32)
    h = out[:, a0:a1, b0:b1]
    h[...] = o[:, :h.shape[1], :h.shape[2]]
    return out, D.sum(0)


def change(V, outline, recipe=None, seed=0, room=48, **changes):
    """What ink adds to a stack.

    V        uint8 [layers, y, x], 0 = no data
    outline  bool or 0..1 [y, x]
    Returns (added greys [layers, y, x], film mass [y, x], face [y, x])."""
    p = settings(recipe, **changes)
    outline = np.asarray(outline)
    if V.ndim != 3 or outline.shape != V.shape[1:]:
        raise ValueError("need a stack [layers, y, x] and an outline [y, x] of the same size")
    f = find_face(V, p)
    H, W = outline.shape
    lab, n = ndi.label(outline > 0)
    if n == 0:
        return np.zeros(V.shape, np.float32), np.zeros((H, W), np.float32), f
    boxes = []
    for b in ndi.find_objects(lab):
        boxes.append((max(b[0].start - room, 0), min(b[0].stop + room, H), max(b[1].start - room, 0), min(b[1].stop + room, W)))
    area = sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in boxes)
    if ((n == 1 and area > .6 * H * W) or area > 1.2 * H * W) and not (p["soakrange"] or p["platep"] < 1 or p["massrange"]):
        d, M = _one_box(V, outline, p, seed, f)
        return d, M, f
    # every stroke in a box of its own, with lots of its own
    out = np.zeros(V.shape, np.float32)
    M = np.zeros((H, W), np.float32)
    for i, (ss, (y0, y1, x0, x1)) in enumerate(zip(np.random.SeedSequence(seed).spawn(n), boxes)):
        box = np.s_[y0:y1, x0:x1]
        o = np.where(lab[box] == i + 1, outline[box], 0)
        q = dict(p)
        if p["massrange"]:
            q["mass"] = float(np.exp(np.random.default_rng(ss.spawn(1)[0]).uniform(*np.log(p["massrange"]))))
        if p["soakrange"]:
            q["soak"] = float(np.exp(np.random.default_rng(ss.spawn(1)[0]).uniform(*np.log(p["soakrange"]))))
        if p["platep"] < 1 and p["plate"] and np.random.default_rng(ss.spawn(1)[0]).random() >= p["platep"]:
            q.update(plate=0., lost=0., vary=.5)
        d, m = _one_box(V[:, y0:y1, x0:x1], o, q, ss, f[box])
        out[:, y0:y1, x0:x1] += d
        M[box] += m
    return out, M, f


def paint(V, outline, recipe=None, seed=0, **changes):
    """-> (inked stack uint8, answer key uint8 [y, x], film mass, face)

    Answer key: 1 = ink was laid, 0 = untouched papyrus,
    255 = neither (the rim that the scan's blur reaches, or no face found)."""
    V = np.asarray(V)
    if V.dtype != np.uint8:
        raise ValueError("need a uint8 stack")
    outline = np.asarray(outline)
    d, M, f = change(V, outline, recipe, seed, **changes)
    inked = np.where(np.abs(d) < .02, V, np.clip(np.rint(V + d), 1, 255))
    inked = np.where(V > 0, inked, 0).astype(np.uint8)
    key = np.zeros(outline.shape, np.uint8)
    key[(inked != V).any(0) | (outline > 0)] = 255
    key[(outline > 0) & np.isfinite(f)] = 1
    return inked, key, M, f
