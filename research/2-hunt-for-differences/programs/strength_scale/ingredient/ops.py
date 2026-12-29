"""lab ingredient operators (PF0_INGREDIENT.md s.6): removals, grafts and twins on one letter's 160 px tile.
Tiles: float32 (17, 160, 160). Masks: (160, 160) bool. A version differs from its base only inside Km = K + 8 px.
  removal of a part P:  op(P, base=letter tile, other=its fill)      -> the part moved to the fill's
  graft of P:           op(P, base=fill tile,   other=letter tile)   -> the letter's part put into the fill
  bare twin:            the removal applied to the bare target and its fill;  graft twin: the graft taken from the bare target
  EQ twin:              eq(version, base): the same amount of change, random phases, zone means removed, no alignment
Zones and layers: swap() = glass33.swap (the painter lab 10134789) line for line; toy_test.py asserts equality. BANDS (DEPARTURE from PF0 s.6,
toy test v1): glass33's Gaussian differences are not projections, so swapping a band between two BARE patches loses 12 % of the
fine and 42 % of the middle band's energy (logs/toy_test_v1.json, bandtest). Bands are therefore ideal Fourier projections of the
difference field at glass33's nominal scales (cut-offs f = 1 / (2 pi sigma), sigma 1 and 4 px: wavelengths 6.3 and 25 px):
fine above .159 cycles / px, middle .040-.159, coarse below .040 (with the mean). They sum to the field exactly and are idempotent."""
import numpy as np, cv2
MPX = 8
BANDS = ('fine', 'mid', 'coarse'); ZONES = ('edge', 'core', 'halo'); LAYERS = ('top7', 'other10')
GPARTS = {'fine': 0, 'mid': 1, 'coarse': 2, 'edge': 3, 'core': 4, 'halo': 5, 'top7': 6, 'other10': 7}   # glass33.PARTS order
REMOVALS = ('fine', 'mid', 'coarse', 'bright', 'contrast', 'core', 'edge', 'halo', 'top7', 'fibre', 'shuffle')
GRAFTS = ('fine', 'mid', 'coarse', 'bright', 'shuffle')
def blur(a, s): return np.moveaxis(cv2.GaussianBlur(np.ascontiguousarray(np.moveaxis(a, 0, -1)), (0, 0), s, borderType=cv2.BORDER_REFLECT), -1, 0)
def sdist(K): return cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(K.astype(np.uint8), cv2.DIST_L2, 5)
def q8(v): return np.clip(np.rint(v), 0, 255).astype(np.uint8)
N_ = 160; _fr = np.hypot(np.fft.fftfreq(N_)[:, None], np.fft.fftfreq(N_)[None]); F1, F2 = 1 / (2 * np.pi), 1 / (8 * np.pi)
_H = ((_fr > F1).astype(float), ((_fr > F2) & (_fr <= F1)).astype(float), (_fr <= F2).astype(float))
def fband(x, i):
    """band i (0 fine, 1 middle, 2 coarse) of x (..., 160, 160): ideal Fourier projection"""
    return np.real(np.fft.ifft2(np.fft.fft2(x) * _H[i])).astype(np.float32)
def bandswap(a, b, i, M):
    """a with band i of (b - a) added inside M (the difference field is 0 outside M)"""
    return np.where(M, a + fband(np.where(M, b - a, 0).astype(np.float32), i), a)
def swap(a, b, i, M, sd, q):
    """glass33.swap with the part as its index: a with part i of b inside M (a == b outside M is not required)"""
    if i < 3: d = b - a; l1, l4 = blur(d, 1.), blur(d, 4.); e = (d - l1, l1 - l4, l4)[i]; return np.where(M, a + e, a)
    if i < 6: z = (np.abs(sd) <= 3, sd < -3, sd > 3)[i - 3] & M; return np.where(z, b, a)
    top = np.zeros(17, bool); top[np.argsort(-np.abs(q))[:7]] = True; top = top if i == 6 else ~top; return np.where(top[:, None, None] & M, b, a)
class Ctx:
    """geometry of one letter: K, Km, sd, zones, the per-layer ink profile q (letter minus its donor, mean over K), seeds"""
    def __init__(s, K, letter=None, donor=None, key=(0,)):
        s.K = K.astype(bool); s.sd = sdist(s.K).astype(np.float32); s.Km = s.sd <= MPX; s.key = tuple(int(k) for k in key)
        s.zones = ((np.abs(s.sd) <= 3) & s.Km, (s.sd < -3) & s.Km, (s.sd > 3) & s.Km)
        s.q = np.zeros(17, np.float32) if letter is None else (letter[:, s.K] - donor[:, s.K]).mean(1)
        s.perm = np.random.default_rng([9601, *s.key]).permutation(int(s.K.sum()))
def _zmean(x, z): return x[:, z].mean(1)[:, None] if z.any() else np.zeros((x.shape[0], 1), x.dtype)
def bright(base, other, c):
    """per layer and zone, base's mean set to other's; pattern kept"""
    o = base.copy()
    for z in c.zones:
        if z.any(): o[:, z] += _zmean(other, z) - _zmean(base, z)
    return o
def texture(x): return x - blur(x, 4.)
def contrast(base, other, c):
    """per layer and zone, the spread of base's < 4 px texture set to other's; arrangement kept"""
    tb, to = texture(base), texture(other); o = base.copy()
    for z in c.zones:
        if z.sum() < 2: continue
        sb, so = tb[:, z].std(1), to[:, z].std(1); r = np.where(sb > 1e-6, so / np.maximum(sb, 1e-6), 1.).astype(np.float32); o[:, z] += tb[:, z] * (r[:, None] - 1)
    return o
def fibre(base, c):
    """the < 4 px texture of every 8 x 8 block rotated by 90 degrees (inside Km); orientation broken, place kept within 8 px"""
    lo = blur(base, 4.); t = base - lo; r = t.reshape(17, 20, 8, 20, 8).transpose(0, 1, 3, 2, 4); r = np.rot90(r, 1, axes=(3, 4)).transpose(0, 1, 3, 2, 4).reshape(17, 160, 160)
    return np.where(c.Km, lo + r, base)
def shuffle(base, src, c):
    """K's 17-layer columns of src, shuffled by one permutation, put into base's K"""
    o = base.copy(); o[:, c.K] = src[:, c.K][:, c.perm]; return o
def op(name, base, other, c, mode):
    """one version: mode 'rm' (base = letter-like tile, other = its fill) or 'gr' (base = fill, other = the source of the part)"""
    if name in BANDS: return bandswap(base, other, BANDS.index(name), c.Km)
    if name in GPARTS: return swap(base, other, GPARTS[name], c.Km, c.sd, c.q)
    if name == 'bright': return bright(base, other, c)
    if name == 'contrast': return contrast(base, other, c)
    if name == 'fibre': assert mode == 'rm'; return fibre(base, c)
    if name == 'shuffle': return shuffle(base, base if mode == 'rm' else other, c)
    raise KeyError(name)
def eq(version, base, c, tag):
    """EQ twin: the change field (version - base) inside Km with random phases (one phase field for all 17 layers, seed
    [9701, letter key, tag]), masked to Km, each zone's per-layer mean removed, each layer rescaled to the same sum of squares"""
    d = np.where(c.Km, version - base, 0).astype(np.float64); amp = np.abs(np.fft.fft2(d)); g = np.random.default_rng([9701, *c.key, int(tag)])
    ph = np.angle(np.fft.fft2(g.standard_normal(d.shape[1:]))); s = np.real(np.fft.ifft2(amp * np.exp(1j * ph)[None])); s = np.where(c.Km, s, 0)
    for z in c.zones:
        if z.any(): s[:, z] -= s[:, z].mean(1)[:, None]
    n0, n1 = np.sqrt((d ** 2).sum((1, 2))), np.sqrt((s ** 2).sum((1, 2))); s *= np.where(n1 > 1e-9, n0 / np.maximum(n1, 1e-9), 0.)[:, None, None]
    return (base + s).astype(np.float32)
TAG = {n: i for i, n in enumerate(REMOVALS)}
def removal_set(O, OF, c, names):
    """{'rm_<p>': version, 'eq_<p>': its EQ twin} of the letter O (fill OF), float32"""
    o = {}
    for p in names: v = op(p, O, OF, c, 'rm'); o[f'rm_{p}'] = v; o[f'eq_{p}'] = eq(v, O, c, TAG[p])
    return o
def bare_set(Tg, TF, c, names): return {f'bt_{p}': op(p, Tg, TF, c, 'rm') for p in names}
def graft_set(OF, O, Tg, c, names):
    """{'gr_<p>': the letter's part in ownfill, 'gt_<p>': the same graft taken from the bare target}"""
    o = {}
    for p in names: o[f'gr_{p}'] = op(p, OF, O, c, 'gr'); o[f'gt_{p}'] = op(p, OF, Tg, c, 'gr')
    return o
def plant(S, O1, D1, c1):
    """planted letter (C4): bare tile S plus the COARSE band of a 0139 letter's (own - donor) inside its Km"""
    d = np.where(c1.Km, O1 - D1, 0).astype(np.float32); return np.where(c1.Km, S + fband(d, 2), S).astype(np.float32)
