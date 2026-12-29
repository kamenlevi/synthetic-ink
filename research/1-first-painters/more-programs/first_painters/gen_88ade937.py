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
Licence: inputs CC BY-NC 4.0 (VC open data); outputs released CC-BY-NC."""
import os, json, hashlib
import numpy as np, cv2
from scipy import ndimage as ndi
GEN_VERSION = 'v02'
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
    Rw = np.stack([cv2.warpAffine(x, T, (W2, H2), flags=cv2.INTER_LINEAR, borderValue=0) for x in R])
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
def plant(bg, allow, bank, cfg, rng, sig=None, zero_amp=False, n=None):
    """bg (L, H, W) uint8 real papyrus; allow (H, W) bool where planted halos may land. Returns out uint8, truth uint8 (teacher field of planted
    ink, 0 elsewhere), units [dict], masks [(H, W) bool exact planted ink per component]."""
    cfg = cfg_full(cfg); assert cfg.get('bank_index_md5') in (None, bank.index_md5), 'bank does not match the config (bank_index_md5)'
    L, H, W = bg.shape; out = bg.astype(np.float32); truth = np.zeros((H, W), np.uint8); used = np.zeros((H, W), bool)
    units, masks = [], []; sp_dst = spread(bg, allow, cfg) if cfg['amp_match'] == 'spread' else None
    strengths = list(cfg['strength_mix']); p = np.array([cfg['strength_mix'][s] for s in strengths], float); p /= p.sum(); state = {}
    for _ in range(cfg['units_per_window'] if n is None else n):
        st = strengths[rng.choice(len(strengths), p=p)]
        if not bank.by[st]: continue
        u = bank.load(bank.by[st][int(rng.integers(len(bank.by[st])))])
        R = residual(u, cfg, sig); other3 = ndi.binary_dilation(u['other'], iterations=3)
        tv = np.where(other3, 0, u['tv']).astype(np.uint8)
        wt8 = np.clip(np.round(u['weight'] * 255), 0, 255).astype(np.uint8)
        Rw, mw, geo = warp(R, dict(mask=u['mask'], dil=u['dil'] & (u['weight'] > 0), tv=tv, wt=wt8), cfg, rng)
        if cfg['mode'] != 'shift': Rw = depth_map(Rw, L, cfg)
        mk, dl, tvw = mw['mask'].astype(bool), mw['dil'].astype(bool), mw['tv']
        a = 1.0
        if sp_dst is not None: a *= sp_dst / max(u['spread'], 1e-3)
        if cfg['amp_jitter_sd'] > 0: a *= float(np.exp(rng.normal(0, cfg['amp_jitter_sd'])))
        a *= float(cfg.get('amp_scale', 1.0))   # diagnostics / calibration knob; not in DEFAULT so existing config md5s are unchanged
        if zero_amp: a = 0.0
        h, w = mk.shape
        if h >= H or w >= W: continue
        for y0, x0 in positions(H, W, h, w, cfg, rng, state):
            if y0 < 0 or x0 < 0 or y0 + h > H or x0 + w > W: continue
            if allow[y0:y0 + h, x0:x0 + w][dl].mean() >= cfg['min_allow'] and not used[y0:y0 + h, x0:x0 + w][dl].any():
                if cfg['mode'] == 'shift':                         # SV'(l, x) = SV(l - dz(x), x), linear in depth; dz = d[strength] * shape
                    dz = a * float(cfg['shift_d'][st]) * Rw[0]; blk = out[:, y0:y0 + h, x0:x0 + w]; Lb = blk.shape[0]
                    zz = np.arange(Lb, dtype=np.float32)[:, None, None] - dz[None]; zz = np.clip(zz, 0, Lb - 1); z0 = np.floor(zz).astype(np.int64)
                    z1 = np.minimum(z0 + 1, Lb - 1); fr = zz - z0
                    out[:, y0:y0 + h, x0:x0 + w] = np.take_along_axis(blk, z0, 0) * (1 - fr) + np.take_along_axis(blk, z1, 0) * fr
                elif cfg.get('compose', 'add') == 'replace':   # ink as a TRANSFORMATION: target texture under the halo is replaced by
                    if not zero_amp:                            # target low-pass B_t + source residual (r2diag Dr); amp 0 = texture-removed control
                        wv = mw['wt'].astype(np.float32)[None] / 255.0 * dl[None]
                        Bt = lowpass_t(out, dl, y0, x0, float(cfg.get('replace_sigma', 12.0)))
                        blk = out[:, y0:y0 + h, x0:x0 + w]; out[:, y0:y0 + h, x0:x0 + w] = blk + wv * (Bt + a * Rw - blk)
                else:
                    out[:, y0:y0 + h, x0:x0 + w] += a * Rw
                tr = truth[y0:y0 + h, x0:x0 + w]; np.maximum(tr, np.where(dl, tvw, 0).astype(np.uint8), out=tr)
                used[y0:y0 + h, x0:x0 + w] |= ndi.binary_dilation(dl, iterations=cfg['gap_px'])
                full = np.zeros((H, W), bool); full[y0:y0 + h, x0:x0 + w] = mk; masks.append(full)
                units.append(dict(y0=y0, x0=x0, h=h, w=w, strength=st, tmed=u['tmed'], width=u['width'], src=u['name'], seg=u['seg'], amp=a, **geo)); break
    ch = out != bg                                                     # only touched voxels are re-quantised
    if cfg['rounding'] == 'stochastic':                                # seeded dither: E[out] = float sum, no banding of faint residuals
        q = np.floor(out[ch] + rng.random(int(ch.sum()), dtype=np.float32)); 
    else: q = np.rint(out[ch])
    clip = int(((q < 0) | (q > 255)).sum()); o = bg.copy(); o[ch] = np.clip(q, 0, 255).astype(np.uint8)
    for u_ in units: u_['clipped_vox_window'] = clip
    if zero_amp: assert np.array_equal(o, bg), 'zero-amplitude control must return the background unchanged'
    return o, truth, units, masks
