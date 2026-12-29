"""the painter lab G1 'shell operator' (F-shell): synthetic ink as a REMAP of the TARGET's own papyrus fine band, per relative depth shell.
No foreign texture is pasted and nothing is added on top of the papyrus: the target's own denoised fine band F~ is rank-transported
(blank -> ink quantiles, fitted per strength bin and shell on fold-A public TRAIN windows) and only that change is added, so the original
voxel noise is kept.
  h(x, y)  local surface height: sigma-1 (3-D) smoothed SV; per column the papyrus peak p_max in [s0 - 7, s0 + 1] (in the 'air high' frame)
           and the air minimum p_min in (peak, peak + 10]; h = the sub-voxel half-max crossing ((p_max + p_min) / 2) of the rising edge
           seen from the air side (largest z below the air minimum with p >= level, linear interpolation); columns with contrast < 6 -> NaN,
           filled by normalised convolution (sigma 8); then sigma-2 in-plane smoothing (NaN-aware). Air side: data convention verified on
           public D1 TRAIN windows: papyrus at LOW layer index, air at HIGH (56 / 62 windows; 0500P2 segment PLACE is flipped);
           'auto' decides per volume from the mean profile over allowed px (layer s0 - 2.5 vs s0 + 2.5: papyrus is the brighter side).
  r        = sgn * (z - h), sgn = +1 if air is at high z, else -1: r > 0 towards air, r < 0 into the papyrus. Public s0 = 13.5, 0211 s0 = 11:
           since r is relative to the target's OWN measured h, the depth registration on 0211 comes from 0211's surface, not from a layer index.
  B        per-layer normalised convolution background (cbank estimator: sigma 12 blended into sigma 36 where the sigma-12 support < .05) of the
           'ok' px (public: teacher-blank papyrus; a target: the allow px).  F = SV - B;  F~ = G_sigma1(SV) (3-D) - B (denoised fine band).
  Q_{st,k} monotone quantile map (blank F~ -> ink F~ at shell k), stored as quantile pairs (qb, qi) on a p-grid; delta(x) = interp(x, qb, qi - qb)
           (constant shift beyond the fitted range), linear in r between integer shells, 0 outside [rmin - 1, rmax + 1].
  out      = SV + [p(z - sgn dz) - p(z)] + w * s' * delta_{st}(r', F~')   (float); dz = w s' dh[st] = the measured mean rise of the
           half-max surface over real ink (fold A; h_shift, applied to the denoised p only, so voxel noise is kept), r' = sgn (z - h - dz),
           F~' = p(z - sgn dz) - B. Registration: Q is fitted with EVERY column (ink and blank) registered on its OWN measured h, as on a target.
           w = soft stroke footprint = clip((tv - 64) / 64, 0, 1) x the bank component's taper
           weight (other ink removed), s' = dose (1 = fitted map), then seeded stochastic rounding of touched voxels only. Dose 0 -> out == bg.
plant_shell(bg, allow, bank, cfg, rng, qmaps) -> (out uint8, truth uint8, units, masks): the gen.plant contract (gen.py docstring); geometry
  (rotation / scale / x_scale / placement / truth / masks) reuses gen.warp / gen.positions read-only.
qmaps: load_qmaps(path) of the .npz written by code/shell_run.py fit (md5 checked against cfg['qmaps_md5'] if given)."""
import os, json, hashlib
import numpy as np, cv2
from scipy import ndimage as ndi
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen
SHELL_VERSION = 'g1-v01'
ST = ('faint', 'mid', 'strong'); SI = {s: i for i, s in enumerate(ST)}
DEFAULT = dict(dose=1.0, dose_by_strength=None, air='auto', surf=None, strength_mix={'faint': .45, 'mid': .35, 'strong': .20}, units_per_window=8,
               rot_deg_sd=4.0, rot90=False, flip=False, letter_scale=1.0, x_scale=1.0, min_allow=0.98, gap_px=8, layout='scatter',
               row_period=[430, 530], col_gap=[6, 40], rounding='stochastic', h_contrast=6.0, h_shift=True, qmaps_md5=None)
def cfg_full(cfg): return dict(DEFAULT, **cfg)
def file_md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()

# ------------------------------------------------------------------ measurement primitives (shared by the pre-checks, the fit and the operator)
def bg_nc(svf, ok):
    """cbank / r2diag estimator: per-layer sigma-12 normalised convolution of ok px, blended into sigma 36 where the sigma-12 support < .05."""
    okf = ok.astype(np.float32); out = []
    for sig in (12.0, 36.0):
        wt = cv2.GaussianBlur(okf, (0, 0), sig); B = np.empty(svf.shape, np.float32)
        for l in range(svf.shape[0]): B[l] = cv2.GaussianBlur(svf[l] * okf, (0, 0), sig) / np.maximum(wt, 1e-3)
        out.append((B, wt))
    (B12, w12), (B36, _) = out; al = np.clip(w12 / .05, 0, 1)[None]; return al * B12 + (1 - al) * B36
def smooth3(svf, s=1.0):
    """3-D Gaussian sigma s (z by a 1-D filter, in-plane by cv2)."""
    g = ndi.gaussian_filter1d(svf, s, axis=0, mode='nearest')
    return np.stack([cv2.GaussianBlur(x, (0, 0), s, borderType=cv2.BORDER_REFLECT) for x in g])
def nc_fill(v, ok, s):
    okf = (ok & np.isfinite(v)).astype(np.float32); vv = np.where(okf > 0, v, 0).astype(np.float32)
    num = cv2.GaussianBlur(vv, (0, 0), s); den = cv2.GaussianBlur(okf, (0, 0), s); return num / np.maximum(den, 1e-6), den
def air_side(svf, ok, s0):
    """+1 if air is at HIGH layer index (papyrus below), -1 if at low; from the mean profile over ok px (s0 - 2.5 vs s0 + 2.5)."""
    m = ok if ok is not None and ok.any() else np.ones(svf.shape[1:], bool); p = svf[:, m].mean(1); z = np.arange(len(p))
    lo, hi = np.interp(s0 - 2.5, z, p), np.interp(s0 + 2.5, z, p); return (1 if lo >= hi else -1), float(hi - lo)
def surface_h(p, sgn, s0, contrast=6.0, s_plane=2.0):
    """p = sigma-1 smoothed SV (L, H, W). Returns h (H, W) float32 in the ORIGINAL layer index, frac of valid columns."""
    L = p.shape[0]; q = p if sgn > 0 else p[::-1]; s = s0 if sgn > 0 else (L - 1) - s0
    z = np.arange(L)[:, None, None]
    lo, hi = max(0, int(np.floor(s - 7))), min(L - 2, int(np.ceil(s + 1)))
    zpk = lo + np.argmax(q[lo:hi + 1], 0)                                       # papyrus peak below the surface
    big = np.where((z > zpk[None]) & (z <= zpk[None] + 10), q, np.inf); zmn = np.argmin(big, 0)   # air minimum above it
    pk = np.take_along_axis(q, zpk[None], 0)[0]; mn = np.take_along_axis(q, zmn[None], 0)[0]; lev = (pk + mn) / 2
    cond = (q >= lev[None]) & (z >= zpk[None]) & (z < zmn[None])
    zc = (L - 1) - np.argmax(cond[::-1], 0)                                     # largest z with p >= level below the air minimum
    a = np.take_along_axis(q, zc[None], 0)[0]; b = np.take_along_axis(q, np.minimum(zc + 1, L - 1)[None], 0)[0]
    hh = zc + np.clip((a - lev) / np.maximum(a - b, 1e-6), 0, 1)
    ok = (pk - mn >= contrast) & (zmn > zpk)
    hh = np.where(ok, hh, np.nan).astype(np.float32)
    f8, _ = nc_fill(hh, ok, 8.0); hh = np.where(ok, hh, f8)
    hs, _ = nc_fill(hh, np.isfinite(hh), s_plane)
    if sgn < 0: hs = (L - 1) - hs
    return hs.astype(np.float32), float(ok.mean())
def shells(X, h, sgn, rgrid):
    """X (L, H, W) sampled at z = h + sgn * r for each r (linear in z; NaN outside) -> (nr, H, W) float32."""
    L = X.shape[0]; out = np.empty((len(rgrid),) + X.shape[1:], np.float32)
    for i, r in enumerate(rgrid):
        zz = h + sgn * r; z0 = np.floor(zz).astype(np.int64); f = (zz - z0).astype(np.float32); bad = (zz < 0) | (zz > L - 1)
        z0c = np.clip(z0, 0, L - 1); z1c = np.clip(z0 + 1, 0, L - 1)
        a = np.take_along_axis(X, z0c[None], 0)[0]; b = np.take_along_axis(X, z1c[None], 0)[0]
        o = a * (1 - f) + b * f; o[bad] = np.nan; out[i] = o
    return out
def prepare(bg, ok, s0, air='auto', contrast=6.0, okB=None):
    """Target context: smoothed volume, B (from okB, default ok), F~, h, air side."""
    svf = bg.astype(np.float32); sgn, slope = (air_side(svf, ok, s0) if air == 'auto' else ((1 if air == 'high' else -1), None))
    p = smooth3(svf, 1.0); h, vfrac = surface_h(p, sgn, s0, contrast)
    B = bg_nc(svf, ok if okB is None else okB); Ft = p - B
    return dict(svf=svf, p=p, B=B, Ft=Ft, h=h, sgn=sgn, slope=slope, h_valid=vfrac, s0=s0)

# ------------------------------------------------------------------ quantile maps
def load_qmaps(path, want_md5=None):
    m = file_md5(path)
    if want_md5: assert m == want_md5, f'qmaps md5 {m} != {want_md5}'
    z = np.load(path); return dict(qb=z['qb'].astype(np.float64), qi=z['qi'].astype(np.float64), rgrid=z['rgrid'].astype(np.float64),
                                   dh=(z['dh'].astype(np.float64) if 'dh' in z.files else np.zeros(3)), meta=json.loads(str(z['meta'])), md5=m)
def delta_field(Ft, r, st, Q):
    """Per-voxel change Q_{st}(r, F~) - F~ (float32, same shape), linear in r between integer shells, 0 beyond rmin - 1 / rmax + 1."""
    rg = Q['rgrid']; k = SI[st]; out = np.zeros(Ft.shape, np.float32); fr = r - rg[0]; i0 = np.floor(fr).astype(np.int64); f = (fr - i0).astype(np.float32)
    nr = len(rg)
    for i in range(-1, nr):
        sel = i0 == i
        if not sel.any(): continue
        x = Ft[sel]; d = np.zeros(x.shape, np.float32)
        if i >= 0: d += (1 - f[sel]) * np.interp(x, Q['qb'][k, i], Q['qi'][k, i] - Q['qb'][k, i]).astype(np.float32)
        if i + 1 < nr: d += f[sel] * np.interp(x, Q['qb'][k, i + 1], Q['qi'][k, i + 1] - Q['qb'][k, i + 1]).astype(np.float32)
        out[sel] = d
    return out
def zshift_smooth(p, dz, sgn):
    """p (L, h, w) shifted towards the air side by dz (h, w) layers: p'(z) = p(z - sgn * dz), linear in z, edge-clamped."""
    L = p.shape[0]; zz = np.arange(L, dtype=np.float32)[:, None, None] - sgn * dz[None]; zz = np.clip(zz, 0, L - 1)
    z0 = np.floor(zz).astype(np.int64); z1 = np.minimum(z0 + 1, L - 1); f = zz - z0
    return np.take_along_axis(p, z0, 0) * (1 - f) + np.take_along_axis(p, z1, 0) * f
def apply_unit(out, ctx, wv, Y, X, st, dose, Q, h_shift=True):
    """In place on out[:, Y:Y+h, X:X+w]; wv (h, w) soft footprint in [0, 1]. Two terms, both x w x dose:
    (1) surface shift (h_shift): the DENOISED target p is moved towards the air by dz = w * dose * dh[st] (the measured mean rise of the
        half-max surface on real ink, fold A); only p changes, so the target's own voxel noise SV - p is kept;
    (2) shell remap: delta(r, F~') with F~' = p_shifted - B and r = sgn * (z - (h + dz)) (the target's own surface, moved by dz)."""
    if dose == 0 or not (wv > 0).any(): return
    h, w = wv.shape; L = out.shape[0]; ys, xs = slice(Y, Y + h), slice(X, X + w); sgn = ctx['sgn']
    dz = (wv * float(dose) * float(Q['dh'][SI[st]]) if h_shift else np.zeros_like(wv)).astype(np.float32)
    p = ctx['p'][:, ys, xs]; ps = zshift_smooth(p, dz, sgn) if h_shift else p
    Ft = ps - ctx['B'][:, ys, xs]
    r = sgn * (np.arange(L, dtype=np.float32)[:, None, None] - (ctx['h'][ys, xs] + dz)[None])
    m = np.broadcast_to(wv[None] > 0, r.shape)
    d = np.zeros(r.shape, np.float32); d[m] = delta_field(Ft[m], r[m], st, Q)
    out[:, ys, xs] += (ps - p) + float(dose) * wv[None] * d
def soft_w(tv, weight):
    return (np.clip((tv.astype(np.float32) - 64) / 64, 0, 1) * weight).astype(np.float32)

# ------------------------------------------------------------------ the generator contract
def plant_shell(bg, allow, bank, cfg, rng, qmaps, zero_dose=False, n=None):
    """bg (L, H, W) uint8 real papyrus; allow (H, W) bool where planted halos may land (also the px B is estimated from); bank gen.Bank
    (read-only); qmaps = load_qmaps(...). Returns out uint8, truth uint8 (source teacher field on the planted halo, other ink removed),
    units [dict], masks [(H, W) bool exact planted ink per component]. Same cfg + rng state + inputs -> byte-identical output."""
    cfg = cfg_full(cfg); gcfg = gen.cfg_full({k: cfg[k] for k in ('rot_deg_sd', 'rot90', 'flip', 'letter_scale', 'x_scale', 'min_allow', 'gap_px',
                                                                    'layout', 'row_period', 'col_gap')})
    if cfg['qmaps_md5']: assert qmaps['md5'] == cfg['qmaps_md5'], 'qmaps md5 does not match the config'
    L, H, W = bg.shape; s0 = cfg['surf'] if cfg['surf'] is not None else (13.5 if L == 28 else 11.0 if L == 23 else (L - 1) / 2)
    truth = np.zeros((H, W), np.uint8); used = np.zeros((H, W), bool); units, masks, todo = [], [], []
    strengths = list(cfg['strength_mix']); p = np.array([cfg['strength_mix'][s] for s in strengths], float); p /= p.sum(); state = {}
    for _ in range(cfg['units_per_window'] if n is None else n):              # phase 1: sample + place (no image content needed)
        st = strengths[rng.choice(len(strengths), p=p)]
        if not bank.by[st]: continue
        u = bank.load(bank.by[st][int(rng.integers(len(bank.by[st])))])
        other3 = ndi.binary_dilation(u['other'], iterations=3); tv = np.where(other3, 0, u['tv']).astype(np.uint8)
        wv = soft_w(tv, u['weight']) * u['dil']
        Rw, mw, geo = gen.warp(wv[None], dict(mask=u['mask'], dil=u['dil'] & (u['weight'] > 0), tv=tv), gcfg, rng)
        wvw = np.clip(Rw[0], 0, 1); mk, dl, tvw = mw['mask'].astype(bool), mw['dil'].astype(bool), mw['tv']; wvw = wvw * dl
        dose = float(cfg['dose_by_strength'][st]) if cfg['dose_by_strength'] else float(cfg['dose'])
        if zero_dose: dose = 0.0
        h, w = mk.shape
        if h >= H or w >= W: continue
        for y0, x0 in gen.positions(H, W, h, w, gcfg, rng, state):
            if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W: continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() >= cfg['min_allow'] and not used[y0:y0 + h, x0:x0 + w][dl].any():
                todo.append((wvw, y0, x0, st, dose, dl))
                tr = truth[y0:y0 + h, x0:x0 + w]; np.maximum(tr, np.where(dl, tvw, 0).astype(np.uint8), out=tr)
                used[y0:y0 + h, x0:x0 + w] |= ndi.binary_dilation(dl, iterations=cfg['gap_px'])
                full = np.zeros((H, W), bool); full[y0:y0 + h, x0:x0 + w] = mk; masks.append(full)
                units.append(dict(y0=y0, x0=x0, h=h, w=w, strength=st, tmed=u['tmed'], width=u['width'], src=u['name'], seg=u['seg'], dose=dose,
                                  shell_version=SHELL_VERSION, qmaps_md5=qmaps['md5'], **geo))
                break
    # phase 2: the target context. B (hence F~) is estimated WITHOUT the planted footprints (12-px dilations), exactly as Q was fitted
    # (ink px never enter their own background estimate); h / air side from the target itself.
    fp = np.zeros((H, W), bool)
    for wvw, y0, x0, st, dose, dl in todo: fp[y0:y0 + dl.shape[0], x0:x0 + dl.shape[1]] |= dl
    ctx = prepare(bg, allow, s0, cfg['air'], cfg['h_contrast'], okB=allow & ~fp)
    out = ctx['svf'].copy()
    for (wvw, y0, x0, st, dose, dl), u_ in zip(todo, units):
        apply_unit(out, ctx, wvw, y0, x0, st, dose, qmaps, cfg['h_shift'])
        u_['air_sgn'] = ctx['sgn']; u_['h_med'] = float(np.median(ctx['h'][y0:y0 + dl.shape[0], x0:x0 + dl.shape[1]][dl]))
    o = quantise(out, bg, rng, cfg['rounding'])
    for u_ in units: u_['h_valid_frac'] = ctx['h_valid']
    if zero_dose: assert np.array_equal(o, bg), 'zero-dose control must return the background unchanged'
    return o, truth, units, masks
def quantise(out, bg, rng, rounding='stochastic'):
    ch = out != bg
    if rounding == 'stochastic': q = np.floor(out[ch] + rng.random(int(ch.sum()), dtype=np.float32))
    else: q = np.rint(out[ch])
    o = bg.copy(); o[ch] = np.clip(q, 0, 255).astype(np.uint8); return o
