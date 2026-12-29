"""the painter lab generator (arm D / D2): synthetic ink planted on REAL papyrus. Papyrus is never synthesised: only an ink residual is added.
Config in -> unlimited labelled samples out. Same config + seed + inputs -> byte-identical output. Every output carries GEN_VERSION + config md5.
Inputs: the the painter lab component bank (code/cbank.py over READERWORK8's D1 TRAIN windows: whole ink components, other ink removed, tapered 12-px halo,
        residual estimator identical to D1) and READERWORK8's D1_SIGNATURE.json (centre-line depth profile mean + PCA per strength).
Modes (cfg['mode']):
  'bank': the real residual as is (closest to 1:1, but carries the SOURCE papyrus' fine texture inside the 12-px halo: background-estimate error).
  'proj': the real residual projected, per pixel, onto the measured depth basis of its strength (D1 centre-line mean profile + the first
          proj_k - 1 PCA components; orthonormalised), coefficient maps smoothed (Gaussian proj_sigma px). Keeps the real stroke's 2-D shape,
          gaps, thinning and amplitude field and the measured depth signature; rejects source texture with no ink-like depth structure.
  'shift': NO added residual: the real target papyrus is displaced along depth, SV'(l, x) = SV(l - dz(x), x), dz = shift_d[strength] x the
          real component's teacher field (soft, smoothed shift_sigma px) [READERWORK8 D1 v2: strong ink ~ a sub-layer surface shift]; 'blob' shape = control.
  cfg 'compose' (optional, default 'add'): 'replace' = inside the tapered halo the TARGET texture is replaced by the target's own low-pass
          background (normalised convolution, replace_sigma px) + the source residual (r2diag: additive residual loses argus3's cue).
  'mean': the D1 D-mean residual [strength][width][d][layer] painted on the component's own shape (no per-stroke variability).
Geometry: small rotation (Gaussian rot_deg_sd), optional rot90 / flip (off in v00), letter_scale (both axes), x_scale (the target's column
  pitch: 0211 renders have ~0.90 vox per column px, so a stroke is stretched by 1 / pitch), all in ONE affine warp per layer (bilinear; masks nearest).
Depth: target layer j takes source layer j + (surf_src - surf_dst) - depth_shift (linear interpolation; 0 outside). Public SV surface = 13.5,
  0211 render surface = 11 (SPIRAL sp_prep: 23 slices, pitch 1 vox, same layer order as argus3 reads forward).
Amplitude: residual x (target papyrus spread / source window papyrus spread) if amp_match == 'spread' (spread = p99 - p1 of papyrus px over
  public layers 6..21 or their target equivalents), x exp(N(0, amp_jitter_sd)). Zero-amplitude control (D5): zero_amp=True applies every
  operation (sampling, warp, placement, truth, masks) with amplitude 0, so the output volume equals the background byte for byte.
Quantisation: float32 sum, then seeded stochastic rounding to uint8 on touched voxels only (cfg rounding; 'rint' optional); clipped voxels logged.
Truth: the source TEACHER field on the warped component's 12-px dilation (other ink removed), so scorer units / medians are recomputed on
  planted ink exactly as on real ink; masks = the exact planted ink (t >= 128 component) per planted component, in the target frame.
v04 (OPTIONAL keys; absent = v03 / 88ade937 behaviour byte for byte; old file kept as code/gen_88ade937.py):
  noise_match 'psd': the warped (depth-mapped) source residual is split per layer into low = G_nm_sigma (default 2 px) and high = rest; the high
          part is filtered in the Fourier domain (zero-padded 16 px) by H(f) = sqrt(P_t(f) / (a^2 P_s(f))), clipped to [nm_clip] (default
          [.25, 4]); a = the applied amplitude. P = the blank-papyrus high-pass noise power spectrum (nps(): obs.py v4 hp_nps definition, layer -
          G_2 layer on 64 x 64 tiles x a G_1-softened r = 22 disk, |FFT|^2 / sum(win^2), mean over layers), as a 32-bin radial profile (1/64 c/px
          bins, log-interpolated; f < 3/128 held at the 3rd bin). P_s = the SOURCE window's profile from cfg['nps_table'] (code/nps_table.py,
          public layers 6..21, tiles fully inside the window's teacher-blank papyrus); P_t = the TARGET's profile, measured at plant() start on
          bg (before any planting, so outside every planted halo), layers mapped onto source 6..21 (as spread()), tiles fully inside allow.
          Label-free on 0211 crops (allow = the crop). < 4 tiles -> no filter for that call (units[i]['nm'] = None).
  nm_warp_mtf (bool, optional): H(f) additionally divided by the mean amplitude response of the bilinear warp (offset ~ U(0,1) per axis:
          sqrt(m(fx) m(fy)), m(f) = 1 - (1 - cos 2 pi f) / 3; clip applied after): the warp is a low-pass that P_s (measured on unwarped scans) misses.
  [gen_v04dev] interp 'linear' (default) | 'cubic' | 'lanczos': kernel of the residual warp (masks stay nearest); nm_warp_mtf then uses that
          kernel's mean power response (numeric, cubic a = -.75, Lanczos-4 normalised), and is skipped when the warp is an integer translation
          (rot 0, no rot90 / flip, scale 1). amp_match 'none' = a 1 (existing behaviour of the code: any value but 'spread').
  [gen_v04dev] amp_scale_by {faint: g, mid: g, strong: g}: a multiplied by g of the planted strength (absent = 1).
  [gen_v05dev] size_weights (path to SIZE_W.json, code/size_w.py; + size_weights_md5): bank draw within the strength bin with p ~ weight of the
          item's expected planted-unit size bin (real TRAIN P5-unit share / bank share); items absent from the table or in an empty bin get 0;
          all-zero -> uniform. Draw = rng.choice (one draw, as the uniform rng.integers).
  [gen_v05dev] tail_map (path to TAIL_MAP.json, code/tail_table.py; + tail_map_md5): per planted stroke, after its composite, on the planted ink
          mask x layers mapped onto public 6..21: values above the stroke's own q99 are stretched v -> q99 + (v - q99) k_hi and below q01
          v -> q01 - (q01 - v) k_lo, k = (real bin-median tail ratio) / (this stroke's ratio), ratio r_hi = (max - q99) / (q99 - q50),
          r_lo = (q01 - min) / (q50 - q01), k clipped to [tail_k_clip] (default [.5, 4]). Before the dither; deterministic (no rng).
  [gen_v06dev] replace_weight 'single' (compose 'replace'): out = blk + wv (B_t - blk) + a Rw with wv = the bank's FLOAT weight warped with the
          residual (clipped [0, 1], on dl); the residual already carries the taper, so it is not weighted twice. Intended with a bank whose R is cut
          against the planting low-pass (c3all). Absent = v05dev.
  [gen_v07dev] ratio_bs (path to BS_LEVEL.json, code/bs_table.py; + ratio_bs_md5; ratio_clip default [.5, 2]): the pasted residual is scaled per
          voxel by B_t / B_s (target low-pass / the source component's background level in that layer): ink as a relative (multiplicative)
          change of the local background, so a stroke from a brighter source cannot drive a darker target below 0 (replace + single only).
  [gen_v07dev] tail_floor 'low' | 'both': after a unit's composite, on its halo voxels in the layers mapped onto 6..21: values below the target's own
          q1 (bg box = halo bbox + 12 px, allow px, those layers) are compressed smoothly, v -> f - k (1 - exp(-(f - v) / k)), f = q1, k = q1 - q0.1
          ('both': the same above q99 with k = q99.9 - q99). Label-free (target papyrus only).
  [gen_v07dev] lowband_match (LOWBAND.json, code/v07_tables.py; + md5; lowband_clip [.5, 2]): the low part (G_nm_sigma) of the warped residual is
          scaled per target layer by sigma_t / (a sigma_s), sigma = std of G_2 - G_12 over blank papyrus (target: bg on allow at plant start).
  [gen_v07dev] bs_guard (dir with BS/<component>.npz, code/v07_tables.py; bs_guard_clip [.5, 1]): residual scaled per voxel by B_t / B_s (source
          background, warped with the residual), clipped to [.5, 1]: only darkens strokes from a brighter source onto a darker target.
  [gen_v07dev] level_match {table: LEVEL.json (code/level_table.py), md5, tol: 10, widen: [20, 40]}: before each draw, the target level at a
          probe spot (first allow px centre of a nominal 96-px box from the same position generator; level = mean over the layers mapped onto
          6..21 of the sigma-12 normalised convolution of bg over allow) selects the bin's components whose source halo level is within tol,
          widened in steps (units: lm_stage 0 / 1 / 2, 99 = none qualified -> whole bin, -1 = no probe spot).
  [gen_v07dev] bg_match {manifest: BS_MANIFEST.json, md5, k_comp: 8, k_pos: 8, pick: 'rms' | 'random'}: joint draw of component and position: k_comp
          distinct components of the bin x up to k_pos admissible positions each (same position generator and rng), the pair with the least
          rms(B_s - B_t) over the halo (W > .05) and the target layers mapped onto src_layers is planted ('random' = control: any admissible
          pair). B_s = 4x table (depth-mapped / scaled as R); B_t = halo-excluded sigma-12 low-pass on a 4-px grid. R is not changed. Label-free.
          'passes' (default 1): passes of the 30-try 'scatter' position generator per component until k_pos admissible spots are found.
          k_comp 1 = position-only matching (component drawn uniformly).
          Optional k: {strength: [k_comp, k_pos] | null} instead of k_comp / k_pos (null = the normal draw for that bin; all three bins required).
          Layout 'lines': the candidates are the next k_pos admissible spots of the text line; the line resumes after the chosen one.
          B_t for the choice is taken on bg (not on earlier plants), so the zero-amplitude arm picks the same pairs. No rotation / flip. Units: bm_rms, bm_n (admissible pairs), bm_rms_med (median over the pairs).
  [gen_v07dev] amp_floor_by {strength: f}: a = max(a, f) after spread / gain (diagnostic arm).
  snap 'target_bins': quantisation onto the grey values OCCUPIED in the target's same layer (histogram of bg[l] over the whole bg block):
          a touched voxel with float value v takes lo = largest occupied <= v or hi = smallest occupied > v, hi iff dither u < (v - lo) / (hi - lo)
          (the same seeded dither draw as 'stochastic'; unbiased; == stochastic rounding in distribution when every bin is occupied).
  feather_px (float, optional): Gaussian smoothing (sigma px) of the replace halo weight wv (kept inside dl): a wider, softer seam. Not in v04_rep_nm.
Licence: inputs CC BY-NC 4.0 (VC open data); outputs released CC-BY-NC."""
import os, json, hashlib, zlib
import numpy as np, cv2
from scipy import ndimage as ndi
GEN_VERSION = 'v07dev'
SI = {'faint': 0, 'mid': 1, 'strong': 2}; WB = [0, 12, 20, 28, 40, 1e9]
DEFAULT = dict(mode='proj', seed=0, strength_mix={'faint': .45, 'mid': .35, 'strong': .20}, units_per_window=8, proj_k=2, proj_sigma=1.0,
               amp_match='spread', amp_jitter_sd=0.0, rot_deg_sd=4.0, rot90=False, flip=False, letter_scale=1.0, x_scale=1.0,
               min_allow=0.98, gap_px=8, depth_shift=0.0, surf_src=13.5, surf_dst=13.5, layout='scatter', row_period=[430, 530], col_gap=[6, 40],
               src_layers=[6, 22], rounding='stochastic')
def cfg_full(cfg): return dict(DEFAULT, **cfg)
PUBLIC_OVERRIDES = dict(surf_dst=13.5, layout='scatter', x_scale=1.0)
def public_variant(cfg):
    """The SAME ink config planted on public TRAIN SV (R1 / R2 QC): only the target geometry changes (public surface 13.5, scattered units,
    1 px = 1 vox columns). The QC record is keyed by the md5 of the 0211 shipping config (cfg_md5(cfg)), not of this variant."""
    return dict(cfg_full(cfg), **PUBLIC_OVERRIDES)
def cfg_md5(cfg): return hashlib.md5(json.dumps(cfg_full(cfg), sort_keys=True).encode()).hexdigest()
def file_md5(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def manifest(cfg, sig_path, bank_dir, extra=None):
    return dict(gen_version=GEN_VERSION, gen_md5=file_md5(os.path.abspath(__file__)), config=cfg_full(cfg), config_md5=cfg_md5(cfg),
                d1_signature_md5=file_md5(sig_path) if sig_path and os.path.exists(sig_path) else None,
                bank_index_md5=file_md5(f'{bank_dir}/INDEX.json'), **(extra or {}))
class Bank:
    """the painter lab component bank, filtered by segment (splits) and strength. Items never come from an excluded segment or window."""
    def __init__(self, bank_dir, segments=None, exclude=(), exclude_wins=()):
        J = json.load(open(f'{bank_dir}/INDEX.json')); I = J['items']; self.dir = J.get('npz_dir', bank_dir)
        self.index_md5 = file_md5(f'{bank_dir}/INDEX.json')
        self.items = [it for it in I if (segments is None or it['seg'] in segments) and it['seg'] not in exclude and it['win'] not in exclude_wins]
        self.by = {s: [i for i, it in enumerate(self.items) if it['strength'] == s] for s in SI}
    def load(self, i):
        z = np.load(f"{self.dir}/{self.items[i]['name']}.npz")
        return dict(R=z['R'].astype(np.float32), mask=z['mask'], tv=z['tv'], other=z['other'], dil=z['dil'], weight=z['weight'].astype(np.float32),
                    **self.items[i])
def basis(sig, st, k):
    c = sig['centerline'][st]; v = [np.array(c['mean'], np.float64)] + [np.array(p, np.float64) for p in sig['pca'][st]['components'][:k - 1]]
    q, _ = np.linalg.qr(np.stack(v, 1)); return q.T.astype(np.float32)          # (k, L) orthonormal rows
def project(u, sig, k, s):
    P = basis(sig, u['strength'], k); R = u['R']; L, h, w = R.shape
    a = (P @ R.reshape(L, -1)).reshape(len(P), h, w)
    if s > 0: a = np.stack([cv2.GaussianBlur(x, (0, 0), s) for x in a])
    return np.einsum('kl,khw->lhw', P, a * (u['weight'] > 0)[None]).astype(np.float32)
def mean_paint(u, sig):
    Dm = np.nan_to_num(np.array(sig['D_mean'], np.float32)); si = SI[u['strength']]; wi = int(np.searchsorted(WB, u['width'], side='right') - 1)
    m = u['mask']; edt = ndi.distance_transform_edt(m); rid = m & (edt >= ndi.maximum_filter(edt, 3)) & (edt >= 1)
    inside = np.minimum(ndi.distance_transform_edt(~rid), 15).astype(int); outside = -np.minimum(np.ceil(ndi.distance_transform_edt(~m)), 12).astype(int)
    d = np.where(m, inside, outside) + 12; prof = Dm[si, wi]
    return (prof[d].transpose(2, 0, 1) * u['weight'][None]).astype(np.float32)
def residual(u, cfg, sig):
    if cfg['mode'] == 'bank': return u['R'] * (u['weight'] > 0)[None]
    if cfg['mode'] == 'proj': return project(u, sig, cfg['proj_k'], cfg['proj_sigma'])
    if cfg['mode'] == 'mean': return mean_paint(u, sig)
    if cfg['mode'] == 'shift':                                         # displacement field shape: the real teacher field (soft), smoothed
        f = cv2.GaussianBlur(u['tv'].astype(np.float32) / 255.0, (0, 0), cfg.get('shift_sigma', 2.0)) * (u['weight'] > 0)
        if cfg.get('shift_shape', 'stroke') == 'blob':                 # control: same area / energy, no stroke shape (Gaussian blob)
            h, w = f.shape; yy, xx = np.mgrid[0:h, 0:w]; r = np.sqrt(max(u['mask'].sum(), 1) / np.pi)
            g = np.exp(-((yy - h / 2) ** 2 + (xx - w / 2) ** 2) / (2 * r ** 2)).astype(np.float32); f = g * (f.sum() / max(g.sum(), 1e-6))
        return f[None]
    raise ValueError(cfg['mode'])
def warp(R, maps, cfg, rng):
    """One affine (rotation + scale + optional rot90 / flip) applied to the residual (bilinear) and to masks (nearest). Returns warped arrays."""
    h, w = maps['mask'].shape; ang = float(rng.normal(0, cfg['rot_deg_sd'])) if cfg['rot_deg_sd'] > 0 else 0.0
    k90 = int(rng.integers(4)) if cfg['rot90'] else 0; fl = bool(rng.integers(2)) if cfg['flip'] else False
    sx, sy = cfg['letter_scale'] * cfg['x_scale'], cfg['letter_scale']
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang + 90 * k90, 1.0); S = np.diag([sx, sy]); A = S @ M[:, :2]
    if fl: A = np.diag([-1.0, 1.0]) @ A
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) - [w / 2, h / 2]; c2 = corners @ A.T
    W2, H2 = int(np.ceil(np.ptp(c2[:, 0]))) + 2, int(np.ceil(np.ptp(c2[:, 1]))) + 2
    T = np.hstack([A, (np.array([W2 / 2, H2 / 2]) - A @ np.array([w / 2, h / 2]))[:, None]])
    fl_ = {'linear': cv2.INTER_LINEAR, 'cubic': cv2.INTER_CUBIC, 'lanczos': cv2.INTER_LANCZOS4}[cfg.get('interp', 'linear')]
    Rw = np.stack([cv2.warpAffine(x, T, (W2, H2), flags=fl_, borderValue=0) for x in R])
    out = {k: cv2.warpAffine(v.astype(np.uint8), T, (W2, H2), flags=cv2.INTER_NEAREST, borderValue=0) for k, v in maps.items()}
    return Rw, out, dict(rot_deg=ang, rot90=k90, flip=fl, sx=sx, sy=sy)
def depth_map(R, L_dst, cfg):
    off = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; L = R.shape[0]; z = np.arange(L_dst) + off
    z0 = np.floor(z).astype(int); f = (z - z0).astype(np.float32)[:, None, None]; ok = (z >= 0) & (z <= L - 1)
    a = R[np.clip(z0, 0, L - 1)]; b = R[np.clip(z0 + 1, 0, L - 1)]; out = a * (1 - f) + b * f; out[~ok] = 0; return out
def spread(bg, allow, cfg):
    off = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; l0, l1 = cfg['src_layers']
    j = [x for x in range(bg.shape[0]) if l0 <= x + off < l1]
    if not allow.any() or not j: return None
    v = bg[j][:, allow]; return float(np.percentile(v, 99) - np.percentile(v, 1))
def lowpass_t(vol, dl, y0, x0, sig):
    """Per-layer normalised-convolution background of the TARGET over the block (px outside the halo dl; 3-sigma context pad)."""
    L, H, W = vol.shape; h, w = dl.shape; pd = int(3 * sig); ya, xa = max(0, y0 - pd), max(0, x0 - pd); yb, xb = min(H, y0 + h + pd), min(W, x0 + w + pd)
    m = np.ones((yb - ya, xb - xa), np.float32); m[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w][dl] = 0
    den = ndi.gaussian_filter(m, sig, mode='nearest'); out = np.empty((L, h, w), np.float32)
    for l in range(L):
        num = ndi.gaussian_filter(vol[l, ya:yb, xa:xb] * m, sig, mode='nearest'); out[l] = (num / np.maximum(den, 1e-6))[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w]
    return out
# ---- v04 noise matching (optional) ----
_FR64 = np.hypot(np.fft.fftfreq(64)[:, None], np.fft.fftfreq(64)[None]); NPS_BIN = np.where(_FR64 < .5, np.floor(_FR64 * 64), -1).astype(int)
_yy, _xx = np.mgrid[0:64, 0:64] - 31.5; NPS_WIN = ndi.gaussian_filter(((_yy ** 2 + _xx ** 2) <= 22 ** 2).astype(np.float32), 1); del _yy, _xx
OBS_RB = np.array([1 / 16, 1 / 8, 1 / 4, 3 / 8, .5 + 1e-9])
def nps_tiles(allow, max_tiles=64, stride=32):
    """Top-left corners of 64 x 64 tiles fully inside allow (stride 32), evenly subsampled (deterministic) to <= max_tiles."""
    H, W = allow.shape
    if H < 64 or W < 64: return []
    ii = np.pad((~allow).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys, xs = np.arange(0, H - 63, stride), np.arange(0, W - 63, stride)
    c = [(int(y), int(x)) for y in ys for x in xs if ii[y + 64, x + 64] - ii[y, x + 64] - ii[y + 64, x] + ii[y, x] == 0]
    if len(c) > max_tiles: c = [c[i] for i in np.linspace(0, len(c) - 1, max_tiles).round().astype(int)]
    return c
def nps(vol, layers, allow, max_tiles=64):
    """Blank-papyrus high-pass noise power spectrum (obs.py v4 hp_nps: (x - G_(0,2,2) x) x window, |FFT2|^2 mean over layers / sum(win^2)),
    averaged over tiles. Returns dict(P32 radial 1/64-c/px bins (32), P4 obs bins (4), n tiles) or None (< 4 tiles)."""
    tl = nps_tiles(allow, max_tiles)
    if len(tl) < 4 or not len(layers): return None
    acc = np.zeros((64, 64)); ww = float((NPS_WIN ** 2).sum())
    for y, x in tl:
        xl = vol[layers, y:y + 64, x:x + 64].astype(np.float32); hp = (xl - ndi.gaussian_filter(xl, (0, 2, 2))) * NPS_WIN[None]
        acc += (np.abs(np.fft.fft2(hp)) ** 2).mean(0) / ww
    P = acc / len(tl); FR = _FR64
    P32 = np.array([P[NPS_BIN == k].mean() for k in range(32)]); P4 = np.array([P[(FR >= OBS_RB[k]) & (FR < OBS_RB[k + 1])].mean() for k in range(4)])
    return dict(P32=P32.tolist(), P4=P4.tolist(), n=len(tl))
_NPS_CACHE = {}; _BG_CACHE = {}
def bg_cached(kind, fn, bg, allow, *extra):
    """Memo (<= 4 entries) of a pure function of the TARGET block (P_t, snap tables): key = exact content checksum of bg / allow + args."""
    key = (kind, bg.shape, zlib.crc32(np.ascontiguousarray(bg).data), None if allow is None else zlib.crc32(np.packbits(allow).data), extra)
    if key not in _BG_CACHE:
        if len(_BG_CACHE) >= 4: _BG_CACHE.pop(next(iter(_BG_CACHE)))
        _BG_CACHE[key] = fn()
    return _BG_CACHE[key]
def nps_table(path):
    if path not in _NPS_CACHE: _NPS_CACHE[path] = json.load(open(path))
    return _NPS_CACHE[path]
def interp_pow(f, interp):
    """Mean power response E_d |sum_k w_k(d) exp(-2 pi i f k)|^2 of a 1-D interpolation kernel over sub-px offsets d ~ U(0, 1) (64-pt grid)."""
    if interp == 'linear': return 1 - (1 - np.cos(2 * np.pi * f)) / 3
    d = (np.arange(64) + .5) / 64; ks = np.arange(-1, 3) if interp == 'cubic' else np.arange(-3, 5); x = np.abs(d[:, None] - ks[None])
    if interp == 'cubic':
        A_ = -.75; w = np.where(x <= 1, (A_ + 2) * x ** 3 - (A_ + 3) * x ** 2 + 1, np.where(x < 2, A_ * x ** 3 - 5 * A_ * x ** 2 + 8 * A_ * x - 4 * A_, 0))
    else: w = np.where(x < 4, np.sinc(x) * np.sinc(x / 4), 0)
    w = w / w.sum(1, keepdims=True); f = np.asarray(f, float)
    Hc = np.exp(-2j * np.pi * f.reshape(-1, 1) * ks[None]) @ w.T            # (nf, nd)
    return (np.abs(Hc) ** 2).mean(1).reshape(f.shape)
def nm_filter(Rw, Ps, Pt, a, sig_nm, clip, mtf=False):
    """Low (G_sig_nm) + high part filtered by H(f) = sqrt(Pt / (a^2 Ps)) (radial, log-interpolated, clipped)."""
    L, h, w = Rw.shape; ctr = (np.arange(32) + .5) / 64; k0 = 2
    lr = np.log(np.maximum(np.asarray(Pt, float), 1e-12)) - np.log(np.maximum(np.asarray(Ps, float), 1e-12)) - 2 * np.log(max(a, 1e-6))
    Hh, Hw = h + 32, w + 32; fr = np.hypot(np.fft.fftfreq(Hh)[:, None], np.fft.rfftfreq(Hw)[None])
    Hf = np.exp(.5 * np.interp(fr, ctr[k0:], lr[k0:]))
    if mtf:   # undo the mean power loss of the bilinear warp (sub-px offset d ~ U(0, 1) per axis: E|H|^2 = 1 - (1 - cos 2 pi f) / 3)
        m = lambda f: interp_pow(f, mtf if isinstance(mtf, str) else 'linear'); Hf = Hf / np.sqrt(m(np.fft.fftfreq(Hh))[:, None] * m(np.fft.rfftfreq(Hw))[None])
    Hf = np.clip(Hf, clip[0], clip[1]).astype(np.float32)
    out = Rw.copy()
    for l in range(L):
        if not Rw[l].any(): continue
        lo = ndi.gaussian_filter(Rw[l], sig_nm, mode='constant'); hi = np.pad(Rw[l] - lo, 16)
        out[l] = lo + np.fft.irfft2(np.fft.rfft2(hi) * Hf, s=(Hh, Hw))[16:16 + h, 16:16 + w].astype(np.float32)
    return out, float(Hf[(fr >= 1 / 8) & (fr < .5)].mean())
def snap_tables(bg):
    """Per layer: LO[l, v] = largest occupied grey <= v (-1 none), HI[l, v] = smallest occupied grey > v (256 none), v = 0..255."""
    L = bg.shape[0]; LO = np.empty((L, 256), np.int32); HI = np.empty((L, 256), np.int32); g = np.arange(256)
    for l in range(L):
        occ = np.bincount(bg[l].ravel(), minlength=256) > 0
        LO[l] = np.maximum.accumulate(np.where(occ, g, -1))
        nxt = np.minimum.accumulate(np.where(occ, g, 256)[::-1])[::-1]; HI[l] = np.append(nxt[1:], 256)
    return LO, HI
def positions(H, W, h, w, cfg, rng, state):
    """Candidate top-left corners: random ('scatter') or text lines ('lines': rows every row_period px, left-to-right with col_gap)."""
    if cfg['layout'] == 'scatter':
        for _ in range(30): yield int(rng.integers(H - h)), int(rng.integers(W - w))
        return
    while True:
        if state.get('y') is None:
            state['y'] = int(rng.integers(0, max(1, int(cfg['row_period'][0] / 2)))); state['x'] = int(rng.integers(0, 60))
        y, x = state['y'], state['x']
        if x + w >= W: state['y'] = y + int(rng.integers(cfg['row_period'][0], cfg['row_period'][1] + 1)); state['x'] = int(rng.integers(0, 60)); continue
        if y + h >= H: return
        state['x'] = x + w + int(rng.integers(cfg['col_gap'][0], cfg['col_gap'][1] + 1)) - 2 * 12   # halos (12 px) may overlap the gap
        yield y + int(rng.integers(-8, 9)) if y >= 8 else y, x
_BM_CACHE = {}
def bm_comp(bank, i, cfg, man, L, jl):
    """bg_match source side: (full-res warped halo dl, 4-px-grid halo cells, B_s on the grid at target layers jl); box = warp()'s output box."""
    nm = bank.items[i]['name']; sx, sy = cfg['letter_scale'] * cfg['x_scale'], cfg['letter_scale']; key = (nm, sx, sy, L, tuple(jl), cfg['surf_dst'], cfg['depth_shift'])
    if key in _BM_CACHE: return _BM_CACHE[key]
    fp = f"{man['dir']}/{nm}.npz"; assert file_md5(fp) == man['md5'][nm], f'B_s table md5 {nm}'
    with np.load(fp) as z: bs = z['bs'].astype(np.float32)
    with np.load(f'{bank.dir}/{nm}.npz') as z: W = z['weight'].astype(np.float32); dil = z['dil'] & (W > 0)
    h, w = W.shape; W2, H2 = int(np.ceil(w * sx)) + 2, int(np.ceil(h * sy)) + 2; T = np.array([[sx, 0, W2 / 2 - sx * w / 2], [0, sy, H2 / 2 - sy * h / 2]])
    dl = cv2.warpAffine(dil.astype(np.uint8), T, (W2, H2), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    gy, gx = np.arange(-(-H2 // 4)) * 4 + 1.5, np.arange(-(-W2 // 4)) * 4 + 1.5; py, px = (gy - T[1, 2]) / sy, (gx - T[0, 2]) / sx
    my, mx = np.meshgrid(py, px, indexing='ij'); hc = cv2.remap(W, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=0) > .05
    by, bx = (my + .5) * bs.shape[1] / h - .5, (mx + .5) * bs.shape[2] / w - .5
    g = np.stack([cv2.remap(x, bx.astype(np.float32), by.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for x in bs])
    if len(_BM_CACHE) > 6000: _BM_CACHE.clear()
    _BM_CACHE[key] = (dl, hc, depth_map(g, L, cfg)[jl]); return _BM_CACHE[key]
def bm_rms(vol, jl, y0, x0, dl, hc, bs, sig):
    """rms(B_s - B_t) over halo cells; B_t = normalised convolution (sigma sig) of vol[jl] without the halo, on 4-px cells."""
    L, H, W = vol.shape; n = int(np.ceil(3 * sig / 4)); gh, gw = hc.shape; ya, xa = y0 - 4 * n, x0 - 4 * n; sh, sw = 4 * (gh + 2 * n), 4 * (gw + 2 * n)
    b, m = np.zeros((len(jl), sh, sw), np.float32), np.zeros((sh, sw), np.float32); y1, x1, y2, x2 = max(0, ya), max(0, xa), min(H, ya + sh), min(W, xa + sw)
    m[y1 - ya:y2 - ya, x1 - xa:x2 - xa] = 1; m[4 * n:4 * n + dl.shape[0], 4 * n:4 * n + dl.shape[1]][dl] = 0
    b[:, y1 - ya:y2 - ya, x1 - xa:x2 - xa] = vol[jl[0]:jl[-1] + 1, y1:y2, x1:x2]; b *= m
    ds = lambda a: a.reshape(a.shape[:-2] + (gh + 2 * n, 4, gw + 2 * n, 4)).mean((-3, -1)); sg = sig / 4; den = cv2.GaussianBlur(ds(m), (0, 0), sg)[n:n + gh, n:n + gw]
    bt = np.stack([cv2.GaussianBlur(x, (0, 0), sg)[n:n + gh, n:n + gw] for x in ds(b)]) / np.maximum(den, 1e-6)
    return float(np.sqrt(np.mean((bs[:, hc] - bt[:, hc]) ** 2)))
def bm_draw(out, allow, used, bank, ix, cfg, rng, state, BM, man):
    """bg_match joint draw -> (bank index, y0, x0, info) or None."""
    assert cfg['rot_deg_sd'] == 0 and not cfg['rot90'] and not cfg['flip'], 'bg_match: no rotation / flip'
    L, H, W = out.shape; off = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; jl = [x for x in range(L) if cfg['src_layers'][0] <= x + off < cfg['src_layers'][1]]
    P = []; s0 = dict(state); sig = float(cfg.get('replace_sigma', 12.0))
    for i in rng.choice(ix, min(int(BM.get('k_comp', 8)), len(ix)), replace=False):
        dl, hc, bs = bm_comp(bank, int(i), cfg, man, L, jl); h, w = dl.shape
        if h >= H or w >= W or not hc.any(): continue
        state.clear(); state.update(s0); k = 0
        ps = positions(H, W, h, w, cfg, rng, state) if cfg['layout'] != 'scatter' else (q for _ in range(int(BM.get('passes', 1))) for q in positions(H, W, h, w, cfg, rng, state))
        for y0, x0 in ps:
            if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W: continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() < cfg['min_allow'] or used[y0:y0 + h, x0:x0 + w][dl].any(): continue
            P.append((bm_rms(out, jl, y0, x0, dl, hc, bs, sig), int(i), y0, x0, dict(state))); k += 1
            if k >= int(BM.get('k_pos', 8)): break
    if not P: state.clear(); state.update(s0); return None
    r = np.array([q[0] for q in P]); c = P[int(rng.integers(len(P)))] if BM.get('pick', 'rms') == 'random' else P[int(r.argmin())]
    state.clear(); state.update(c[4]); return c[1], c[2], c[3], dict(bm_rms=round(c[0], 2), bm_n=len(P), bm_rms_med=round(float(np.median(r)), 2))
def plant(bg, allow, bank, cfg, rng, sig=None, zero_amp=False, n=None):
    """bg (L, H, W) uint8 real papyrus; allow (H, W) bool where planted halos may land. Returns out uint8, truth uint8 (teacher field of planted
    ink, 0 elsewhere), units [dict], masks [(H, W) bool exact planted ink per component]."""
    cfg = cfg_full(cfg); assert cfg.get('bank_index_md5') in (None, bank.index_md5), 'bank does not match the config (bank_index_md5)'
    L, H, W = bg.shape; out = bg.astype(np.float32); truth = np.zeros((H, W), np.uint8); used = np.zeros((H, W), bool)
    units, masks = [], []; sp_dst = spread(bg, allow, cfg) if cfg['amp_match'] == 'spread' else None
    strengths = list(cfg['strength_mix']); p = np.array([cfg['strength_mix'][s] for s in strengths], float); p /= p.sum(); state = {}
    SW = TM = None
    if cfg.get('size_weights'):
        SW = nps_table(cfg['size_weights'])
        if cfg.get('size_weights_md5'): assert file_md5(cfg['size_weights']) == cfg['size_weights_md5'], 'size_weights md5'
    if cfg.get('tail_map'):
        TM = nps_table(cfg['tail_map'])['table']
        if cfg.get('tail_map_md5'): assert file_md5(cfg['tail_map']) == cfg['tail_map_md5'], 'tail_map md5'
        offt = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; jlt = [x for x in range(L) if cfg['src_layers'][0] <= x + offt < cfg['src_layers'][1]]
    BS = None
    if cfg.get('ratio_bs'):
        BS = nps_table(cfg['ratio_bs'])['bs']
        if cfg.get('ratio_bs_md5'): assert file_md5(cfg['ratio_bs']) == cfg['ratio_bs_md5'], 'ratio_bs md5'
    if cfg.get('tail_floor'):
        offf = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; jtf = [x for x in range(L) if cfg['src_layers'][0] <= x + offf < cfg['src_layers'][1]]
    LBM = None
    if cfg.get('lowband_match'):   # v07dev: low-band (G_2 - G_12) texture std per layer, target (bg, allow) vs source window table
        LBM = nps_table(cfg['lowband_match'])['lowband']
        if cfg.get('lowband_match_md5'): assert file_md5(cfg['lowband_match']) == cfg['lowband_match_md5'], 'lowband md5'
        def _lbt():
            o_ = []
            for x_ in bg.astype(np.float32):
                d_ = (cv2.GaussianBlur(x_, (0, 0), 2) - cv2.GaussianBlur(x_, (0, 0), 12))[allow]; o_.append(float(d_.std()) if d_.size > 1000 else 0.0)
            return np.array(o_, np.float32)
        LBt = bg_cached('lowband', _lbt, bg, allow)
    BM = cfg.get('bg_match')
    if BM:
        assert not cfg.get('level_match') and not cfg.get('size_weights'), 'bg_match replaces the component draw'; BMm = nps_table(BM['manifest'])
        if BM.get('md5'): assert file_md5(BM['manifest']) == BM['md5'], 'bg_match manifest md5'
        assert BMm['bank_index_md5'] == bank.index_md5, 'bg_match manifest: other bank'
    LMc = cfg.get('level_match')
    if LMc:   # v07dev: source-level / target-level matched component draw (label-free target side: low-pass level of allow px)
        LVt = nps_table(LMc['table'])['level']
        if LMc.get('md5'): assert file_md5(LMc['table']) == LMc['md5'], 'level table md5'
        offl = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; jll = [x for x in range(L) if cfg['src_layers'][0] <= x + offl < cfg['src_layers'][1]]
        def _lmap():
            al = allow.astype(np.float32); den = np.maximum(cv2.GaussianBlur(al, (0, 0), 12), 1e-3)
            return np.mean([cv2.GaussianBlur(bg[l].astype(np.float32) * al, (0, 0), 12) / den for l in jll], 0).astype(np.float32)
        Lmap = bg_cached('levelmap', _lmap, bg, allow, tuple(jll))
    NM = cfg.get('noise_match') == 'psd'
    if NM:
        off = (cfg['surf_src'] - cfg['surf_dst']) - cfg['depth_shift']; l0, l1 = cfg['src_layers']
        jl = [x for x in range(L) if l0 <= x + off < l1]; Pt = bg_cached('nps', lambda: nps(bg, jl, allow), bg, allow, tuple(jl)); NT = nps_table(cfg['nps_table'])
        if cfg.get('nps_table_md5'): assert file_md5(cfg['nps_table']) == cfg['nps_table_md5'], 'nps_table md5'
    for _ in range(cfg['units_per_window'] if n is None else n):
        st = strengths[rng.choice(len(strengths), p=p)]
        if not bank.by[st]: continue
        lmi = {}; bmp = None
        BMs = BM if BM and 'k' not in BM else (dict(BM, k_comp=BM['k'][st][0], k_pos=BM['k'][st][1]) if BM and BM['k'][st] else None)   # per-bin k; null = normal draw
        if BMs:
            dr_ = bm_draw(bg, allow, used, bank, bank.by[st], cfg, rng, state, BMs, BMm)
            if dr_ is None: continue
            bmp = (dr_[1], dr_[2]); lmi = dr_[3]; u = bank.load(dr_[0])
        elif LMc:   # probe the spot level with a nominal 96-px box from the same position generator, then draw among level-matched components
            lev = None
            for yy, xx in positions(H, W, 96, 96, cfg, rng, state):
                cy_, cx_ = yy + 48, xx + 48
                if 0 <= cy_ < H and 0 <= cx_ < W and allow[cy_, cx_]: lev = float(Lmap[cy_, cx_]); break
            ix = bank.by[st]; cand = ix; stage = -1
            if lev is not None:
                for stage, tol in enumerate([LMc.get('tol', 10)] + list(LMc.get('widen', [20, 40]))):
                    cand = [i for i in ix if abs(LVt.get(bank.items[i]['name'], 1e9) - lev) <= tol]
                    if cand: break
                else: cand = ix; stage = 99
            lmi = dict(lm_level_t=None if lev is None else round(lev, 1), lm_stage=stage)
            u = bank.load(cand[int(rng.integers(len(cand)))]); lmi['lm_level_s'] = round(LVt.get(u['name'], float('nan')), 1)
        elif SW is not None:
            ix = bank.by[st]; tb = SW['table'][st]; ed = tb['log_edges']; wt = np.array(tb['weight'], float)
            pw = np.array([wt[int(np.searchsorted(ed, np.log(SW['bank_unit_px'][bank.items[i]['name']]), 'right'))] if bank.items[i]['name'] in SW['bank_unit_px'] else 0.0
                           for i in ix])
            u = bank.load(ix[int(rng.choice(len(ix), p=pw / pw.sum()))] if pw.sum() > 0 else ix[int(rng.integers(len(ix)))])
        else: u = bank.load(bank.by[st][int(rng.integers(len(bank.by[st])))])
        R = residual(u, cfg, sig); other3 = ndi.binary_dilation(u['other'], iterations=3)
        tv = np.where(other3, 0, u['tv']).astype(np.uint8)
        wt8 = np.clip(np.round(u['weight'] * 255), 0, 255).astype(np.uint8)
        RW1 = cfg.get('replace_weight') == 'single'
        GB = cfg.get('bs_guard'); nR = R.shape[0]
        if GB:   # v07dev: per-voxel source background B_s (4x-downsampled table, upsampled to the component box), warped with the residual
            with np.load(f"{GB}/BS/{u['name']}.npz") as zb: bsd = zb['bs'].astype(np.float32)
            hh, ww = u['weight'].shape; bsf = np.stack([cv2.resize(b, (ww, hh), interpolation=cv2.INTER_LINEAR) for b in bsd])
        ext = [R] + ([u['weight'][None]] if RW1 else []) + ([bsf] if GB else [])
        Rw, mw, geo = warp(np.concatenate(ext) if len(ext) > 1 else R, dict(mask=u['mask'], dil=u['dil'] & (u['weight'] > 0), tv=tv, wt=wt8), cfg, rng)
        if GB: BSw = Rw[nR + int(RW1):]; Rw = Rw[:nR + int(RW1)]
        if RW1: Wf = np.clip(Rw[-1], 0, 1); Rw = Rw[:-1]   # the FLOAT halo weight, warped with the residual's own kernel
        if cfg['mode'] != 'shift': Rw = depth_map(Rw, L, cfg)
        if GB: BSw = depth_map(BSw, L, cfg)
        if BS is not None: bsl = depth_map(np.array(BS[u['name']], np.float32)[:, None, None], L, cfg)   # source level per TARGET layer (0 outside)
        ident = geo['rot_deg'] == 0 and geo['rot90'] == 0 and not geo['flip'] and geo['sx'] == 1 and geo['sy'] == 1   # integer translation: no resampling
        mk, dl, tvw = mw['mask'].astype(bool), mw['dil'].astype(bool), mw['tv']
        a = 1.0
        if sp_dst is not None: a *= sp_dst / max(u['spread'], 1e-3)
        if cfg['amp_jitter_sd'] > 0: a *= float(np.exp(rng.normal(0, cfg['amp_jitter_sd'])))
        a *= float(cfg.get('amp_scale', 1.0))   # diagnostics / calibration knob; not in DEFAULT so existing config md5s are unchanged
        if cfg.get('amp_scale_by'): a *= float(cfg['amp_scale_by'].get(st, 1.0))   # gen_v04dev: per-strength gain calibration (absent = 1)
        if cfg.get('amp_floor_by') and st in cfg['amp_floor_by']: a = max(a, float(cfg['amp_floor_by'][st]))   # gen_v07dev: a >= floor[strength]
        if zero_amp: a = 0.0
        nmi = {}
        if NM:
            Ps = NT['windows'].get(u['win'])
            if Pt is not None and Ps is not None and a > 0:
                Rw, hg = nm_filter(Rw, Ps['P32'], Pt['P32'], a, float(cfg.get('nm_sigma', 2.0)), cfg.get('nm_clip', [.25, 4.0]),
                                  (cfg.get('interp', 'linear') if cfg.get('interp') else True) if (cfg.get('nm_warp_mtf') and not ident) else False); nmi = dict(nm=round(hg, 4))
            else: nmi = dict(nm=None)
        if LBM is not None and a > 0 and LBM.get(u['win']) is not None:   # low part (G_nm_sigma) scaled by sigma_t / (a sigma_s) per target layer, clipped
            ss = depth_map(np.array([v_ if v_ else 0.0 for v_ in LBM[u['win']]], np.float32)[:, None, None], L, cfg)[:, 0, 0]
            fac = np.where(ss > 0, np.clip(LBt / np.maximum(a * ss, 1e-3), *cfg.get('lowband_clip', [.5, 2.0])), 1.0).astype(np.float32)
            sg_ = float(cfg.get('nm_sigma', 2.0)); lo_ = np.stack([ndi.gaussian_filter(x_, sg_, mode='constant') for x_ in Rw])
            Rw = (lo_ * fac[:, None, None] + (Rw - lo_)).astype(np.float32); nmi = dict(nmi, lb=round(float(np.median(fac[6:22] if L > 22 else fac)), 3))
        h, w = mk.shape
        if h >= H or w >= W: continue
        for y0, x0 in (positions(H, W, h, w, cfg, rng, state) if bmp is None else [bmp]):
            if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W: continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() >= cfg['min_allow'] and not used[y0:y0 + h, x0:x0 + w][dl].any():
                if cfg['mode'] == 'shift':                         # SV'(l, x) = SV(l - dz(x), x), linear in depth; dz = d[strength] * shape
                    dz = a * float(cfg['shift_d'][st]) * Rw[0]; blk = out[:, y0:y0 + h, x0:x0 + w]; Lb = blk.shape[0]
                    zz = np.arange(Lb, dtype=np.float32)[:, None, None] - dz[None]; zz = np.clip(zz, 0, Lb - 1); z0 = np.floor(zz).astype(np.int64)
                    z1 = np.minimum(z0 + 1, Lb - 1); fr = zz - z0
                    out[:, y0:y0 + h, x0:x0 + w] = np.take_along_axis(blk, z0, 0) * (1 - fr) + np.take_along_axis(blk, z1, 0) * fr
                elif cfg.get('compose', 'add') == 'replace':   # ink as a TRANSFORMATION: target texture under the halo is replaced by
                    if not zero_amp:                            # target low-pass B_t + source residual (r2diag Dr); amp 0 = texture-removed control
                        wv = (Wf * dl)[None].astype(np.float32) if RW1 else mw['wt'].astype(np.float32)[None] / 255.0 * dl[None]
                        if cfg.get('feather_px'): wv = (cv2.GaussianBlur(wv[0], (0, 0), float(cfg['feather_px'])) * dl)[None]
                        Bt = lowpass_t(out, dl, y0, x0, float(cfg.get('replace_sigma', 12.0)))
                        blk = out[:, y0:y0 + h, x0:x0 + w]
                        sc = np.clip(Bt / np.maximum(bsl, 1.0), *cfg.get('ratio_clip', [.5, 2.0])) if BS is not None else 1.0   # v07dev ratio_bs
                        if GB: sc = np.where(BSw > 1.0, np.clip(Bt / np.maximum(BSw, 1.0), *cfg.get('bs_guard_clip', [.5, 1.0])), 1.0)   # v07dev bs_guard
                        if RW1: out[:, y0:y0 + h, x0:x0 + w] = blk + wv * (Bt - blk) + a * Rw * sc   # v06dev single weighting (R already carries the taper)
                        else: out[:, y0:y0 + h, x0:x0 + w] = blk + wv * (Bt + a * Rw - blk)
                        if cfg.get('tail_floor'):   # v07dev: soft floor at the target's own q1 (bg box around the halo, layers mapped onto 6..21, allow px)
                            pd_ = 12; ya, yb, xa, xb = max(0, y0 - pd_), min(H, y0 + h + pd_), max(0, x0 - pd_), min(W, x0 + w + pd_)
                            tv_ = bg[jtf, ya:yb, xa:xb][:, allow[ya:yb, xa:xb]].astype(np.float32)
                            if tv_.size > 1000:
                                f_, g_ = np.percentile(tv_, [1, .1]); k_ = max(f_ - g_, 1.0); sub = out[jtf, y0:y0 + h, x0:x0 + w]
                                sub = np.where((sub < f_) & dl[None], f_ - k_ * (1 - np.exp(-(f_ - sub) / k_)), sub)
                                if cfg['tail_floor'] == 'both':
                                    c_, c2_ = np.percentile(tv_, [99, 99.9]); k2 = max(c2_ - c_, 1.0); sub = np.where((sub > c_) & dl[None], c_ + k2 * (1 - np.exp(-(sub - c_) / k2)), sub)
                                out[jtf, y0:y0 + h, x0:x0 + w] = sub
                        if TM is not None and mk.any() and jlt:
                            sub = out[jlt, y0:y0 + h, x0:x0 + w]; v = sub[:, mk].astype(np.float64); q01, q50, q99 = np.percentile(v, [1, 50, 99]); kc = cfg.get('tail_k_clip', [.5, 4.0])
                            khi = np.clip(TM[st]['r_hi'] / max((v.max() - q99) / max(q99 - q50, 1e-3), 1e-3), *kc); klo = np.clip(TM[st]['r_lo'] / max((q01 - v.min()) / max(q50 - q01, 1e-3), 1e-3), *kc)
                            v = np.where(v > q99, q99 + (v - q99) * khi, np.where(v < q01, q01 - (q01 - v) * klo, v)); sub[:, mk] = v.astype(np.float32)
                            out[jlt, y0:y0 + h, x0:x0 + w] = sub; nmi = dict(nmi, tail_k=[round(float(khi), 3), round(float(klo), 3)])
                else:
                    out[:, y0:y0 + h, x0:x0 + w] += a * Rw
                tr = truth[y0:y0 + h, x0:x0 + w]; np.maximum(tr, np.where(dl, tvw, 0).astype(np.uint8), out=tr)
                used[y0:y0 + h, x0:x0 + w] |= ndi.binary_dilation(dl, iterations=cfg['gap_px'])
                full = np.zeros((H, W), bool); full[y0:y0 + h, x0:x0 + w] = mk; masks.append(full)
                units.append(dict(y0=y0, x0=x0, h=h, w=w, strength=st, tmed=u['tmed'], width=u['width'], src=u['name'], seg=u['seg'], amp=a, **geo, **nmi, **lmi)); break
    ch = out != bg                                                     # only touched voxels are re-quantised
    if cfg.get('snap') == 'target_bins':                               # v04: stochastic rounding onto the target layer's OCCUPIED grey values
        assert cfg['rounding'] == 'stochastic'; LO, HI = bg_cached('snap', lambda: snap_tables(bg), bg, None); v = out[ch]; u_ = rng.random(int(ch.sum()), dtype=np.float32)
        li = np.repeat(np.arange(L), ch.reshape(L, -1).sum(1)); vc = np.clip(v, 0, 255); fl = np.floor(vc).astype(np.int64)
        lo = LO[li, fl]; hi = HI[li, fl]; lo2 = np.where(lo < 0, hi, lo); hi2 = np.where(hi > 255, lo2, hi)
        pr = np.where(hi2 > lo2, (vc - lo2) / np.maximum(hi2 - lo2, 1), 0); q = np.where(u_ < pr, hi2, lo2).astype(np.float32)
        nclip = int(((v < 0) | (v > 255)).sum())                        # out-of-range floats: snapped from the clipped value, counted as clipped
    elif cfg['rounding'] == 'stochastic':                                # seeded dither: E[out] = float sum, no banding of faint residuals
        q = np.floor(out[ch] + rng.random(int(ch.sum()), dtype=np.float32)); 
    else: q = np.rint(out[ch])
    clip = nclip if cfg.get('snap') == 'target_bins' else int(((q < 0) | (q > 255)).sum()); o = bg.copy(); o[ch] = np.clip(q, 0, 255).astype(np.uint8)
    for u_ in units: u_['clipped_vox_window'] = clip
    if zero_amp: assert np.array_equal(o, bg), 'zero-amplitude control must return the background unchanged'
    return o, truth, units, masks
