"""DR3, the PHYSICS BRUSH, version 2. No number, range or check here uses argus3. But the family was first written AFTER its author had read argus3 ceilings and joint-search runs, and it reuses DR2's sign pair, so by the process test of the judge the test rules it is NOT a blind design: tag it like DR2.
v3: every fitted number comes only from split-A windows clean (< 1 %, both ways) of DEV, TEST, the reserve windows, the fold-in TEST and the proxy windows (data/DESIGN_CLEAN.json).
v2: body and coat are scaled by data/brush_scale.json (brush_scale.py), because v1 counted the surface brightening twice (strong +3.6 grey at the surface, measured +1.5).
Numbers (split A, data/brush_boot.npz from brush_boot.py): mean depth profile of real ink minus blanks relative to the local surface, as 400 surface-component bootstrap replicates per strength (mid, strong). Fine-scale surface coat from topo.py: density peak +4.0 (strong), +2.0 (mid) grey.
What is NOT measured, and is declared: faint = FAINT (.4) x the strong profile (faint ink itself is unreadable here); letter strength factor log-uniform .5-2 (about the CIs of the means); letter-to-letter spread is not identifiable (no CI excludes 0), so each letter draws one bootstrap replicate instead.
Edit D of a letter at signed distance d from its outline and depth z from the surface:
  body : replicate profile P(z), z -9..+1, fading to 0 above, follows the smooth surface (sigma 3 + 4 px)
  coat : Gaussian film (centre -1.2, sd 1 layer) following the fine surface (sigma 1 px), so the density step gets sharper
  edge : logistic across the outline, centre 5 px outside, width 1.5 px (measured: the effect starts 5-8 px outside the teacher outline)
  lift : surface raised by N(measured, .06) layers for strong, N(0, .06) otherwise (minor term)
  pressure : D x |f|, f a smooth random field (sigma 8-20 px), mean |f| = 1
ink = x + |f| D, null = x + f D, one shared integer size per voxel: the arms differ only in direction (DR2's construction).
warp(m, seed): letter variety, ranges fixed here before any proxy read: rotation +-12 deg, scale .85-1.15, shear +-.10, elastic sigma 10-16 px with peak shift 1.5-4 px, stroke width -1.5..+2.5 px. Changes the label, so it needs a crop set with its own masks."""
import sys, json, os; sys.path.insert(0, 'LABS/TUNERS/code'); import numpy as np, zlib; from scipy import ndimage as ndi
_B = np.load('LABS/TUNERS/data/brush_boot.npz'); FAINT = .4; COAT = dict(strong=4., mid=2., faint=FAINT * 4.); _S = 'LABS/TUNERS/data/brush_scale.json'; SC = json.load(open(_S)) if os.path.exists(_S) else None; AM = (2. - .5) / np.log(4.); G = ndi.gaussian_filter; _rng = lambda *k: np.random.default_rng(zlib.crc32('|'.join(map(str, ('DR3',) + k)).encode()))
def surface(x, s, post):
    L = len(x); Z = np.arange(L)[:, None, None]; p = G(x.astype('f4'), (0, s, s)); pk = p[6:15].max(0); kp = p[6:15].argmax(0) + 6; far = np.where((Z > kp) & (Z <= kp + 10), p, 1e6); km = far.argmin(0); mn = np.take_along_axis(far, km[None], 0)[0]; lv = (pk + mn) / 2; k = np.minimum((Z * ((p >= lv) & (Z >= kp) & (Z < km))).max(0), L - 2); v0, v1 = (np.take_along_axis(p, (k + a)[None], 0)[0] for a in (0, 1)); h = k + np.clip((v0 - lv) / np.maximum(v0 - v1, 1e-3), 0, 1); h = np.where(pk - mn < 6, 13.5, h); return G(h, post) if post else h
def edit(b, m, st, g, body=None, coat=None, plain=False):
    """b (28, H, W) uint8 -> float edit D, before the pressure field"""
    k = 'mid' if st == 'mid' else 'strong'; P = _B[k][g.integers(len(_B[k]))] * (FAINT if st == 'faint' else 1.); zz = _B['Z']; amp = np.exp(g.uniform(np.log(.5), np.log(2.))) / AM; body = SC[k]['body'] if body is None else body; coat = SC[k]['coat'] if coat is None else coat; P = P * body; hs, hf = surface(b, 3, 4), surface(b, 1, 0); hf = np.clip(hf, hs - 2, hs + 2); Z = np.arange(28)[:, None, None]
    D = np.interp((Z - hs).ravel(), zz, P, left=0, right=0).reshape(b.shape) + coat * COAT[st] * np.exp(-.5 * (Z - hf + 1.2) ** 2); D = D * 1 / (1 + np.exp(np.clip((Z - hs - 1.) / .35, -30, 30)))      # nothing is added in the air
    lift = g.normal(float(_B['lift'][0]) if st == 'strong' else 0., .06); amp, lift = (1., 0.) if plain else (amp, lift); x = b.astype('f4'); up = np.roll(x, 1, 0); up[0] = x[0]; D = amp * D + lift * (up - x) * np.exp(-.5 * ((Z - hs) / 3.) ** 2)
    sd = np.where(m, ndi.distance_transform_edt(m) - .5, .5 - ndi.distance_transform_edt(~m)); return D / (1 + np.exp(-np.clip((sd + 5) / 1.5, -30, 30))) * (sd > -12) * (b.max(0) > 0)
def pair(b, m, seed, st=None):
    g = _rng(seed); st = st or ('faint', 'mid', 'strong')[int(g.integers(3))]; D = edit(b, m, st, g); f = G(g.standard_normal(m.shape), g.uniform(8, 20)); f = f - f[m].mean(); f = np.clip(f / np.abs(f[m]).mean(), -3, 3); A = np.abs(f) * D; mag = np.floor(np.abs(A) + g.random(A.shape)).astype('i2'); x = b.astype('i2'); mag = np.minimum(mag, np.minimum(x, 255 - x)); s = np.sign(A).astype('i2')
    return (x + s * mag).astype('u1'), (x + s * np.where(f >= 0, 1, -1).astype('i2') * mag).astype('u1')
def syn(b, m, seed, strength=None): return pair(b, m, seed, strength)[0]
def null(b, m, seed, strength=None): return pair(b, m, seed, strength)[1]
def warp(m, seed):
    g = _rng('warp', seed); H, W = m.shape; yy, xx = np.mgrid[0:H, 0:W].astype(float); cy, cx = (a.mean() for a in np.nonzero(m)); t = np.deg2rad(g.uniform(-12, 12)); s = g.uniform(.85, 1.15); k = g.uniform(-.1, .1); A = np.linalg.inv(s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.array([[1, k], [0, 1]])); y, x = yy - cy, xx - cx; e = [G(g.standard_normal((H, W)), g.uniform(10, 16)) for _ in range(2)]; a = g.uniform(1.5, 4.)
    sd = np.where(m, ndi.distance_transform_edt(m) - .5, .5 - ndi.distance_transform_edt(~m)); q = ndi.map_coordinates(sd, [A[0, 0] * y + A[0, 1] * x + cy + a * e[0] / np.abs(e[0]).max(), A[1, 0] * y + A[1, 1] * x + cx + a * e[1] / np.abs(e[1]).max()], order=1, mode='nearest') * s; return q > -g.uniform(-1.5, 2.5)
def syn_warp(b, m, seed, strength=None): q = warp(m, seed); return pair(b, q, seed, strength)[0], q      # crop AND the mask used
def null_warp(b, m, seed, strength=None): q = warp(m, seed); return pair(b, q, seed, strength)[1], q
