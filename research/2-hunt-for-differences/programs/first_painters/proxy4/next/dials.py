"""Painter v2 candidates: the saved painted letters (A's deltas, no new painting) with dials drawn per letter from real ink's measured spread (our 'dials like RGB', via the lead 15:11). Array maths only.
A version V = one set of dials per group 'painter scroll' (G) and per 'scroll class' (S):
 depth c, a      shift of the layers ~ normal(c, a), rounded at random          lobe (17)  fixed correction of the depth profile per unit of strength (real's shape, deep dark lobe included)
 halo h, hs      share of the ink spread sideways (blur 4 px, kept inside the painted halo)
 patch p, ps     strong and weak stretches: ink x (1 + p z), z a smooth random field (6 px)
 smooth b, bs    share of the papyrus's own 2-8 px texture taken away under the ink, at the ink's depth (negative = added)
 strength t, ts  target strength in IQR units ~ normal(t, ts), never below 'floor'; the ink is scaled to it last
draw() gives one letter's dials from its own random stream; wide > 1 stretches every spread ('wider than real'); on = the dials in use."""
import cv2, numpy as np; DIALS = ('depth', 'lobe', 'halo', 'patch', 'smooth', 'strength'); blur = lambda a, s: cv2.GaussianBlur(np.ascontiguousarray(a), (0, 0), s, borderType=cv2.BORDER_REFLECT)
stack = lambda A, s: np.stack([blur(x, s) for x in A])
def mv(d, k):
    o = np.zeros_like(d); n = len(d)
    if abs(k) < n: o[max(k, 0):n + min(k, 0)] = d[max(-k, 0):n - max(k, 0)]
    return o
def draw(V, grp, sc, cls, r, wide=1.):
    """all random numbers are drawn in the same order whatever dials are on"""
    g, s, z = V['G'][grp], V['S'][f'{sc} {cls}'], r.standard_normal(5); u = r.random(); seed = int(r.integers(2 ** 62)); on = V['on']; n = lambda m, d, i: g[m] + wide * g[d] * z[i]
    return dict(k=int(np.floor(n('c', 'a', 0) + u)) if 'depth' in on else 0, lobe=np.array(g['lobe']) if 'lobe' in on else None, h=float(np.clip(n('h', 'hs', 1), 0, 1)) if 'halo' in on else 0., p=float(max(n('p', 'ps', 2), 0)) if 'patch' in on else 0., b=float(np.clip(n('b', 'bs', 3), -1, 1)) if 'smooth' in on else 0., t=float(max(s['t'] + wide * s['ts'] * z[4], V['floor'])) if 'strength' in on else None, seed=seed)
def ink(D, M, K, B, iqr, w, d):
    """D (17, px of M) saved delta in grey values; M halo, K outline (160,160); B (17,160,160) bare papyrus; iqr of its window; w depth weights (unit length) -> values to add inside M, grey values (17, px of M)"""
    E = np.zeros(B.shape, np.float32); E[:, M] = D; E = mv(E, d['k']); kf = K.astype(np.float32); s = lambda E: float((w @ E[:, K].mean(1)) / iqr)
    if d['lobe'] is not None: soft = blur(kf, 1.); E = E + (max(s(E), 0) * iqr * d['lobe'].astype(np.float32))[:, None, None] * soft
    if d['h']: E = (1 - d['h']) * E + d['h'] * stack(E, 4.) * 1.6
    if d['p']: z = blur(np.random.default_rng(d['seed']).standard_normal(K.shape).astype(np.float32), 6.); z = (z - z[K].mean()) / z[K].std(); E = E * np.clip(1 + d['p'] * z, 0, 4)
    if d['t'] is not None: E = E * np.clip(d['t'] / max(s(E), 1e-2), 0, 12)
    if d['b']: H = B.astype(np.float32); H = stack(H, 2.) - stack(H, 8.); soft = blur(kf, 1.); H -= ((H * soft)[:, K].sum(1) / soft[K].sum())[:, None, None]; v = (np.abs(w) / np.abs(w).max()).astype(np.float32); E = E - d['b'] * v[:, None, None] * H * soft
    return E[:, M]
def crop(B, M, e): X = np.array(B); X[:, M] = np.clip(np.rint(X[:, M].astype(np.float64) + e), 0, 255).astype(np.uint8); return X
