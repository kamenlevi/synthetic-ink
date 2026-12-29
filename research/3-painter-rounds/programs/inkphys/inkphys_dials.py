"""lab inkphys inkphys_dials.py: painter dials for lab diverse v3 (NIGHT_PLAN_1220 L2 + 'Update 23:5x' priority 1). numpy + cv2 only; no file I/O; deterministic given rng.
Arrays follow dv.py: host B = (17, H, W) uint8/float SV box (9.362 um voxels, layer axis 0), K = (H, W) bool outline. Every dial is OFF by default; OFF = returns the neutral value.
Status per dial (see CONTROLS_DIALS.txt for the one quick check each):
  scan_filter / physical_ink   depth + edge as physics: a true-ink slab hugging the host's own surface, through the scan's transfer function.  TF constants are REPRESENTATIVE, not identified:
                               the bare-papyrus step allows a family (0211 protocol: r 0.6-1.3, depth-frame sD_eff 12-18 um; Paris4: r 0.6-1.3, sD 5-12 um); r <= 0.3 excluded (skeptic regrid,
                               skeptic/SKEPTIC_REPORT.md). Defaults r 1.0 / sD 15 (0211) and r 1.0 / sD 8 (PARIS4, bare P4A step SURFSTEP_P4A). Physics-motivated alternative r 1.25, sD 18 via overrides.
                               sD is a surface-frame DEPTH response (may include relief); applying it in-plane is an ASSUMPTION (in-plane TF unmeasured).
  halo_weight                  edge weight with an exponential outside tail beyond the stroke (reach up to 24 px), tail length lam px. Tail shape is a choice: a ~10 px Gaussian spread also gives real's ring (skeptic item 8). UNPROVEN on readers.
  grain_field                  ink grain = white noise inside the slab through the scan TF (the scan sets the grain's spectrum); amplitude z is a free dial. UNPROVEN (real per-letter grain not measurable).
  damage_field                 cracks along the fibre axes + pits + edge flaking, a loss multiplier on the paint (label unchanged). UNPROVEN.
  strength_spread              per-letter log-normal multiplier on the law's strength, clipped; UNPROVEN (real per-letter dose spread not measurable, RESULT_VARIETY Table 3).
  elastic_warp                 smooth random displacement of K (and any co-registered mask) for G2: every draw a new outline; amplitude in px. Checked on shape distance (canon24 soft IoU).
"""
import numpy as np
import cv2

VS = 9.362
HC = 12.39842
SCANS = {  # effective object -> SV transfer per scan (tf.py chain); r = ink delta/beta over db used; sD = effective blur (um) incl. detector
    '0211':   dict(E=113.0, z=1.2, p=9.362, db=1000.0, c=4.0, sig=1.2, r=1.0, sD=15.0, pipe='tri', status='REPRESENTATIVE point of an unidentified family (r 0.6-1.3, sD 12-18 um) on the bare 0139 papyrus step (SURFSTEP.json; air level 43.7 assumed, result reference-dependent); in-plane = assumption'),
    'PARIS4': dict(E=78.0, z=0.22, p=2.4, db=1000.0, c=4.0, sig=1.2, r=1.0, sD=8.0, pipe='p4', status='REPRESENTATIVE: best of the original grid on the bare P4A papyrus step (SURFSTEP_P4A.json, 236 645 blocks; family r 0.6-1.3, sD 5-12 um); in-plane = assumption'),
}

# ------------------------------------------------------------------ transfer function on the SV grid
def _Hscan(k, S):
    lam = HC / S['E'] * 1e-10; a = S['db'] * lam * S['z'] * np.pi * 1e12; s_um = S['sig'] * S['p']; k2 = k * k
    return (np.sinc(k * S['p']) ** 3 * np.exp(-2 * np.pi ** 2 * S['sD'] ** 2 * k2) * (1 + S['r'] * a * k2) / (1 + a * k2)
            * (1 + S['c'] * (1 - np.exp(-2 * np.pi ** 2 * s_um ** 2 * k2))))

def _Hsv(k, S, axis):
    if S['pipe'] == 'tri': return np.sinc(k * VS) ** 2
    return np.sinc(k * 9.6) * np.sinc(k * VS) ** 2 if axis == 'xy' else np.sinc(k * 2.4) ** 2 * np.sinc(k * VS)

def H3(shape, scan='0211', **over):
    """3D transfer function on an SV grid of shape (L, H, W), voxel 9.362 um (Nyquist-limited: the SV band only)"""
    S = dict(SCANS[scan], **over)
    kz = np.fft.fftfreq(shape[0], VS)[:, None, None]; ky = np.fft.fftfreq(shape[1], VS)[None, :, None]; kx = np.fft.rfftfreq(shape[2], VS)[None, None, :]
    k = np.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    return _Hscan(k, S) * _Hsv(np.abs(kz), S, 'z') * _Hsv(np.abs(ky), S, 'xy') * _Hsv(np.abs(kx), S, 'xy')

def scan_filter(field, scan='0211', pad=(6, 24, 24), **over):
    """apply the scan's transfer function to an additive field (L, H, W); zero padding (the field is local paint); DC gain 1"""
    f = np.asarray(field, np.float64)
    P = np.pad(f, [(p, p) for p in pad]); H = H3(P.shape, scan, **over)
    g = np.fft.irfftn(np.fft.rfftn(P) * H, s=P.shape)
    return g[pad[0]:pad[0] + f.shape[0], pad[1]:pad[1] + f.shape[1], pad[2]:pad[2] + f.shape[2]]

# ------------------------------------------------------------------ the host's own surface, per pixel
def surface_map(B, smooth_px=3.0, fallback=None):
    """sub-voxel surface depth per pixel: first crossing of the half level between the air floor (min of the smoothed column) and the column's papyrus max,
    on the in-plane Gaussian-smoothed host. Papyrus assumed toward larger layer index if the last layers are brighter than the first (else flipped). -> (H, W) float, nan where undefined"""
    A = np.asarray(B, np.float32)
    As = np.stack([cv2.GaussianBlur(a, (0, 0), smooth_px) for a in A]) if smooth_px > 0 else A
    flip = As[-3:].mean() < As[:3].mean()
    if flip: As = As[::-1]
    lo = As[:3].min(0); hi = As.max(0); half = lo + (hi - lo) / 2
    above = As >= half[None]; i = np.argmax(above, 0)
    ok = above.any(0) & (hi - lo >= 10) & (i >= 1)
    ii = np.clip(i, 1, A.shape[0] - 1); y0 = np.take_along_axis(As, (ii - 1)[None], 0)[0]; y1 = np.take_along_axis(As, ii[None], 0)[0]
    s = (ii - 1) + (half - y0) / np.maximum(y1 - y0, 1e-6)
    s = np.where(ok, s, np.nan)
    if flip: s = (A.shape[0] - 1) - s
    if fallback is not None: s = np.where(np.isfinite(s), s, fallback)
    return s, bool(flip)

def slab(shape, surf, w, t_vox=1.0, top_off=0.5, into=+1):
    """(L, H, W) field: value w(x, y) on depths [surf + top_off, surf + top_off + t_vox] (into = +1: toward larger layer index), with fractional voxel coverage"""
    L = shape[0]; z = np.arange(L, dtype=np.float64)[:, None, None]
    good = np.isfinite(surf); surf = np.where(good, surf, -1e6)
    a = surf[None] + into * top_off; b = a + into * t_vox
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    cov = np.clip(np.minimum(z + .5, hi) - np.maximum(z - .5, lo), 0, None)
    return cov * np.where(good, w, 0)[None]

def physical_ink(B, K, w, amp, scan='0211', t_vox=1.0, top_off=0.5, s_fallback=None, smooth_px=3.0, **over):
    """the additive paint (L, H, W) in grey: amp (log-dose, as fe3's k x A) x the host's mean grey on the slab layers x scan_filter(slab hugging the host surface).
    w: edge weight (H, W) (e.g. dv.w_dv or halo_weight). Returns (O, info)."""
    s, flip = surface_map(B, smooth_px, s_fallback)
    into = -1 if flip else +1
    F = slab(B.shape, s, np.asarray(w, np.float64), t_vox, top_off, into)
    Ff = scan_filter(F, scan, **over)
    Bf = np.asarray(B, np.float64); K = np.asarray(K, bool)
    zc = np.nanmedian(s[K]) if np.isfinite(s[K]).any() else (s_fallback if s_fallback is not None else B.shape[0] // 2)
    zl = int(np.clip(round(zc + into * (top_off + t_vox / 2)), 0, B.shape[0] - 1))
    mo = float(Bf[zl][K].mean()) if K.any() else float(Bf[zl].mean())
    return amp * mo * Ff, dict(surface_median=float(zc), flip=flip, layer_ref=zl, mo=mo, s_defined=float(np.isfinite(s[K]).mean()) if K.any() else 0.0)

# ------------------------------------------------------------------ halo: an exponential outside tail
XS_FE = (-7, -5, -3, -1, 1, 3, 5, 7, 11); YS_FE = (1, .833, .769, .667, .583, .500, .389, .269, 0)   # = train3arms15 (pinned by the test rules)
def signed_distance(K):
    K = np.asarray(K, bool)
    din = cv2.distanceTransform(np.pad(K, 1).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    dout = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return dout.astype(np.float64) - din.astype(np.float64)

def halo_weight(K, lam=0.0, start=7.0, reach=24.0, g=1.0):
    """FE's edge curve inside sd <= start (stretched by g as dv.w_dv), then w(start) x exp(-(sd - start) / lam) out to reach px. lam = 0 -> FE's curve clipped at 11 (OFF = Round 2)."""
    sd = signed_distance(K)
    w = np.interp(sd / g, XS_FE, YS_FE); w[sd >= XS_FE[-1] * g] = 0
    if lam > 0:
        w0 = float(np.interp(start / g, XS_FE, YS_FE)); out = sd > start
        w[out] = w0 * np.exp(-(sd[out] - start) / lam); w[sd > reach] = 0
    return w

# ------------------------------------------------------------------ grain, damage, strength
def grain_field(shape, rng, z=0.0, scan='0211', corr_vox=0.0):
    """multiplier field 1 + z x G, G = unit-SD white noise (optionally pre-smoothed corr_vox) through the scan TF: the grain's spectrum is the scan's. z = 0 -> ones."""
    if z <= 0: return np.ones(shape)
    n = rng.standard_normal(shape)
    if corr_vox > 0: n = np.stack([cv2.GaussianBlur(a, (0, 0), corr_vox) for a in n])
    G = scan_filter(n, scan, pad=(0, 0, 0)); G = (G - G.mean()) / max(G.std(), 1e-12)
    return np.clip(1 + z * G, 0, None)

def damage_field(K, rng, n_cracks=0, n_pits=0, flake=0.0, crack_w=(1.0, 3.0), pit_r=(2.0, 6.0), fibre_axes=(0.0, 90.0)):
    """loss multiplier (H, W) on the paint: cracks = straight bands of width U[crack_w] along a fibre axis (+- 10 deg) through a random K px, loss U[.6, 1];
    pits = discs of radius U[pit_r] centred in K, loss U[.5, 1]; flake = share of the stroke's outer 2 px rim removed in random patches. All zero -> ones."""
    K = np.asarray(K, bool); f = np.ones(K.shape)
    ys, xs = np.nonzero(K)
    if not len(ys): return f
    Y, X = np.mgrid[:K.shape[0], :K.shape[1]]
    for _ in range(int(n_cracks)):
        q = rng.integers(len(ys)); ang = np.deg2rad(rng.choice(fibre_axes) + rng.uniform(-10, 10)); wd = rng.uniform(*crack_w)
        d = np.abs((Y - ys[q]) * np.cos(ang) - (X - xs[q]) * np.sin(ang)); f[d < wd / 2] *= 1 - rng.uniform(.6, 1)
    for _ in range(int(n_pits)):
        q = rng.integers(len(ys)); rr = rng.uniform(*pit_r); f[(Y - ys[q]) ** 2 + (X - xs[q]) ** 2 < rr * rr] *= 1 - rng.uniform(.5, 1)
    if flake > 0:
        sd = signed_distance(K); rim = (sd > -2.5) & (sd <= 0)
        n = cv2.GaussianBlur(rng.standard_normal(K.shape), (0, 0), 3.0); cut = np.quantile(n[rim], 1 - flake) if rim.any() else np.inf
        f[rim & (n > cut)] = 0
    return f

def strength_spread(k, rng, sd_log=0.0, lo=0.2, hi=4.0):
    """k x exp(N(0, sd_log)), clipped to [lo, hi] x k. sd_log = 0 -> k"""
    if sd_log <= 0: return k
    return float(k * np.clip(np.exp(rng.normal(0, sd_log)), lo, hi))

# ------------------------------------------------------------------ elastic warp (G2)
def elastic_warp(K, rng, amp_px=0.0, smooth_px=12.0, extra=None):
    """smooth random displacement (Gaussian-filtered white noise, scaled so its RMS = amp_px) applied to K (nearest) and to extra masks / fields (linear). amp 0 -> unchanged."""
    K = np.asarray(K)
    if amp_px <= 0: return (K, extra) if extra is not None else K
    H, W = K.shape
    dy = cv2.GaussianBlur(rng.standard_normal((H, W)), (0, 0), smooth_px); dx = cv2.GaussianBlur(rng.standard_normal((H, W)), (0, 0), smooth_px)
    s = np.sqrt((dy ** 2 + dx ** 2).mean()); dy *= amp_px / max(s, 1e-12); dx *= amp_px / max(s, 1e-12)
    Y, X = np.mgrid[:H, :W].astype(np.float32)
    my, mx = (Y + dy).astype(np.float32), (X + dx).astype(np.float32)
    Kw = cv2.remap(K.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(K.dtype)
    if extra is None: return Kw
    ex = [cv2.remap(np.asarray(e, np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for e in extra]
    return Kw, ex

def canon24(K):
    """= diverse_v3 dv.canon24 (variety.canon pooled to 24 x 24)"""
    K = np.asarray(K, bool); ys, xs = np.nonzero(K); cy, cx = int(round(ys.mean())), int(round(xs.mean())); C = np.zeros((192, 192), np.float32)
    y0, x0 = cy - 96, cx - 96; sy0, sx0 = max(y0, 0), max(x0, 0); sy1, sx1 = min(y0 + 192, K.shape[0]), min(x0 + 192, K.shape[1])
    C[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = K[sy0:sy1, sx0:sx1]; return C.reshape(24, 8, 24, 8).mean((1, 3)).ravel()

def shape_dist(K1, K2):
    a, b = canon24(K1), canon24(K2); return float(1 - np.minimum(a, b).sum() / max(np.maximum(a, b).sum(), 1e-9))
