"""the painter lab QC gate R3 (PF0LITE_D D3, FROZEN text): "argus3's response to synthetic STRONG ink planted on 0211 papyrus vs real 0211 text at
T16_b1h0. Response amplitude, stroke width and depth of maximum: KS p > .05 each." Known places are a CHECK ONLY (never training, never a
background). Every definition below is fixed BEFORE r3.py first sees generator output (md5 filed with the checker first). Eye-free: numbers only.

DATA. 0211 renders DISK/prizes_renders/SPIRAL/ink/in_ef/render/T<n>.zarr array '0' (23, H, W) uint8 (SPIRAL sp_prep: vc_render_tifxyz
  --num-slices 23 --voxel-size 9.362 --flip-normals; layer pitch 1 vox, layer 11 = surface). Never in_ef/in/*.zarr. Rows = z (1 vox / px),
  columns ~0.90 vox / px (per-crop pitch from SPIRAL px X/Y/Z, as factory.Sampler).
RUNNER (one runner for both sides). argus3 (argus-v3.pth md5 c327c263) built with villa's make_model (src copy, read-only), CPU, torch threads
  
  center_crop_layer_indices(23 -> 17), exactly what SPIRAL's 0211 maps used: surface 11 at model index 8); per-patch robust_mad normalisation
  (clip to the patch's 1 / 99 percentiles, (x - median) / (1.4826 MAD); READERWORK8 p1_geom.norm, == villa normalize_image(robust_mad), asserted by
  'selftest'); sigmoid; bilinear resize to the patch if the model output is smaller. Patch = SPIRAL's 0211 patch size 384. Why a crop of S = 384
  = ONE patch: fold-X (FOLDX.npz d11c31f5) admits no fully-inside crop larger than 384 at turns near T16 (T13 / T18: none >= 384; T20-T22: 384
  only), and a background crop may not include non-fold-X / excluded px. So every map pixel on BOTH sides is one 384 x 384 single-patch
  inference of a 384 x 384 render crop that is fully valid (render mask true everywhere in the crop), and only crop INTERIOR px (>= MG = 48 px
  from the crop border) are ever measured.
REAL SIDE (no generator involved). Area A = SPIRAL sp_score.area_masks(in_ef, 'T16', zblocks [5120, 6829, 8538, 10247, 11780])['b1h0']
  (turn 16, z in [6829, 8538), half-turn h0 of SPIRAL's theta with sense -1); its box is asserted = rows 1710..3419, cols 2353..4088.
  Crops: candidate top-lefts on a 16-px lattice anchored at (1710 - MG, 2353 - MG), scanned row-major; a candidate is used iff the T16
  render mask is true on ALL of the crop (same validity as a fold-X crop) and its interior adds >= 25 % of an interior's area of A px not yet
  covered (greedy cover). Mosaic: each px takes the map value of the first used crop whose interior contains it.
  Real measurement domain D_real = A & mosaic-covered. (The mosaic map is saved as R3_REAL_map.npy, float16, + origin json.)
SYNTHETIC SIDE. Backgrounds: fold-X crops (S = 384) drawn as factory.Sampler does (whole crop inside FOLDX[T], no T<n>_x px, uniform over valid
  top-left positions, turns weighted by their number of valid positions), restricted to turns T20, T21, T22 (the turns nearest T16 in radius with
  any 384 fold-X crop); a draw overlapping an earlier crop is redrawn. Seed = crc32('R3|<cfg seed>|<cfg md5>'); planting rng = seed + 1.
  Planting: gen.plant(bg, allow, Bank(--bank, reserve segments excluded), cfg, rng, sig) with cfg = the given shipping config with
  strength_mix {'strong': 1.0} and x_scale = 1 / crop pitch, allow = all-True crop (exactly as factory.main); surf_src 13.5 / surf_dst 11
  asserted. Footprint F = px within 16 px (EDT) of any exact planted ink mask. Synthetic measurement domain D_syn = F & crop interior
  (a unit partly in the 48-px border is measured on its interior part only, as real components are cut by the edge of D_real).
STROKES (identical rule on both sides). B = GaussianBlur(map, sigma 1.5) (unitscore's blur); components = 8-connected components of
  (B > TAU) & D with TAU = 0.5 (argus3's decision point; fixed, absolute, the same number on both sides). On 0211, argus3's above-TAU regions
  are wide merged blobs (EDT up to ~45 px), so, as the scorer's units (unitscore), a component is cut by a 192-px grid (real: anchored at the T16
  canvas origin; synthetic: at the crop origin) into STROKE UNITS = component & grid cell. Geometry is computed on the WHOLE component (no
  artificial cut edge): EDT = distance_transform_edt(component); skeleton = Zhang-Suen thinning (8-neighbour, numpy, deterministic) of the
  component. A unit is kept iff >= 150 px and >= 20 skeleton px in its cell.
MEASURES per stroke unit (map px frame; no shift applied, same on both sides):
  amplitude = median of the RAW (unblurred) argus3 map over the unit's skeleton px;
  width = 2 x median component EDT over the unit's skeleton px, in VOXELS: EDT with sampling (1, pitch) (rows 1 vox / px; columns = the
     side's column pitch: real = median over T16_b1h0 of the 3-D step between horizontally adjacent px (~0.76), synthetic = the crop's
     pitch as factory.Sampler (T20-T22: ~1.1-1.3)), because px widths are not comparable across turns;
  depth of maximum = argmax over layers l = 0..22 of the CT residual depth profile
     R(l) = mean_{unit px} CT_l - mean_{ring px} CT_l, ring = px at EDT distance 8..32 from the whole component, within 32 px of the unit's
     cell, inside the covered map (mosaic / crop interior), render-valid, and B <= TAU_LO = 0.3 (no ink-like response); unit dropped
     (counted) if its ring has < 200 px; sub-layer by a 3-point parabola at the argmax (if 0 < l < 22), reported as l* - 11 (layers
     relative to the surface; < 0 = into the papyrus, > 0 = toward the inner gap).
TEST. scipy.stats.ks_2samp(real, synthetic) (two-sided, method 'auto') per measure. R3 PASS iff p > .05 for all three (the frozen rule, unchanged).
  Because KS passes easily at small n, the verdict carries a flag UNDERPOWERED when either side has < 30 stroke units (the frozen rule is not
  
  measure: D_crit (alpha .05) and
  the minimum location shift (in units of the real SD and native units) that KS detects with 80 % power at the achieved n (bootstrap from the
  real values, 400 sims per shift, seed 1214).
DRY (--dry): <= 2 synthetic crops, output R3_DRY.json, every number labelled DRY / not a result, NO KS / power / verdict computed.
MECHANICS (DRY, not a result): 'r3.py mechanics ... --amp-mult 5 [--n-crops 8]' plants with amp_jitter_sd 0 and every bank residual x amp-mult
  (linear in R for 'bank' / 'proj' modes) on <= 10 crops, only to prove the synthetic measurement path yields stroke units end to end.
  Prints only 'n strokes found > 0: yes/no' + timings; no real side is read, no distribution is reported. --amp-mult is REFUSED in 'run'.

       [--device cpu] [--dry] [--out DIR]       (outputs to DISK/prizes_renders/the painter lab/r3/ by default)
Licence of inputs: CC BY-NC 4.0 (VC open data)."""
import sys, os, json, time, types, zlib, hashlib, argparse, importlib.util
import numpy as np, cv2, zarr
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); SELF_MD5 = hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest()
REND = 'DISK/prizes_renders/SPIRAL/ink/in_ef/render'; PX = 'DISK/prizes_renders/SPIRAL/ink/in_ef/px'; IN_EF = 'DISK/prizes_renders/SPIRAL/ink/in_ef'
FOLDX = 'DISK/prizes_renders/the painter lab/geom/FOLDX.npz'; FOLDX_MD5 = 'd11c31f54b46c7b2abdcc6797d7db2ef'; OUTD = 'DISK/prizes_renders/the painter lab/r3'
SPIRAL_CODE = 'LABS/OTHERWORK/code'; ZB = [5120, 6829, 8538, 10247, 11780]; BOX = (1710, 3419, 2353, 4088)
VSRC = os.environ.get('VSRC', 'TMP')
CK = 'DATA/research/gp_pilot/regrow/DESIGN_1128/AHX/ideas_1203/O69/cloud_ink/ds_base/argus-v3.pth'; CK_MD5 = 'c327c263f9c35c075ea6997996087809'
RESF = 'LABS/READERWORK/ds/LIST_b0c.json'
_rb = open(RESF, 'rb').read(); assert hashlib.md5(_rb).hexdigest() == '1da6cdbcf57055debbbb2dcf4c488542', 'LIST_b0c md5'
RES = {s for v in json.loads(_rb)['reserved'].values() for s in v}
S = 384; MG = 48; LAYERS = slice(3, 20); SURF = 11; TAU = 0.5; TAU_LO = 0.3; MIN_PX = 150; MIN_RIDGE = 20; RING = (8, 32); MIN_RING = 200; FOOT = 16
LAT = 16; NEW_SHARE = 0.25; GRID = 192
BANK_DEFAULT = 'DISK/prizes_renders/the painter lab/cbank/c1'; SIG_DEFAULT = 'DISK/prizes_renders/READERWORK8/d1out/D1_SIGNATURE.json'
SYN_TURNS = ('T20', 'T21', 'T22'); BAD_TURNS = {'T12', 'T14', 'T15', 'T16', 'T17', 'T19', 'T23'}; MIN_N = 30
def file_md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    return h.hexdigest()
# ---------------- runner ----------------
net = dev = torch = F = None
def load_net(device='cpu', threads=6):
    global net, dev, torch, F
    os.environ.setdefault('OMP_NUM_THREADS', str(threads)); import torch as _t, torch.nn.functional as _F; torch, F = _t, _F
    torch.set_num_threads(int(threads)); dev = torch.device(device)
    _p = types.ModuleType('vesuvius'); _p.__path__ = [os.path.join(VSRC, 'vesuvius')]; sys.modules['vesuvius'] = _p
    from vesuvius.ink_detection.models.checkpoint import load_checkpoint, config_from_checkpoint
    from vesuvius.ink_detection.models.model import make_model
    assert file_md5(CK) == CK_MD5, 'argus3 weights md5'
    PL = load_checkpoint(CK); net = make_model(config_from_checkpoint(PL)); net.load_state_dict(PL['model'], strict=True); net = net.float().to(dev).eval()
def norm(x):   # READERWORK8 p1_geom.norm (== villa robust_mad, see selftest)
    lo, hi = np.percentile(x, [1, 99]); c = np.clip(x, lo, hi); med = np.median(c); mad = np.median(np.abs(c - med)) * 1.4826
    return ((c - med) / max(mad, 1e-6)).astype(np.float32)
def predict(vol):
    """vol (23, S, S) uint8 render crop -> (S, S) float32 argus3 probability (one patch, layers 3..19 forward)."""
    assert vol.shape == (23, S, S), vol.shape
    x = torch.from_numpy(norm(vol[LAYERS].astype(np.float32)))[None, None].to(dev)
    with torch.no_grad():
        o = net(x); o = o['ink'] if isinstance(o, dict) else o
        if o.dim() == 5: o = o[:, :, 0] if o.shape[2] == 1 else o.mean(2)
        p = torch.sigmoid(o.float())
        if p.shape[-2:] != x.shape[-2:]: p = F.interpolate(p, size=x.shape[-2:], mode='bilinear', align_corners=False)
    return p[0, 0].cpu().numpy().astype(np.float32)
# ---------------- strokes + measures (identical on both sides) ----------------
def thin(img):
    """Zhang-Suen thinning (bool (h, w) -> bool skeleton)."""
    I = np.pad(img.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            P = np.pad(I, 1)
            p2, p3, p4, p5 = P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:]; p6, p7, p8, p9 = P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]
            sq = [p2, p3, p4, p5, p6, p7, p8, p9, p2]; Bn = sum(x.astype(np.int16) for x in sq[:8]); An = sum(((sq[k] == 0) & (sq[k + 1] == 1)).astype(np.int16) for k in range(8))
            c = ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0) if step == 0 else ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            m = (I == 1) & (Bn >= 2) & (Bn <= 6) & (An == 1) & c
            if m.any(): I[m] = 0; changed = True
        if not changed: return I[1:-1, 1:-1].astype(bool)
def strokes(p, cov, ct, valid, D, gy=0, gx=0, pitch=1.0):
    """p map (H, W) float32 (nan where not covered), cov covered bool, ct (23, H, W) uint8, valid render-valid bool, D measurement domain bool,
    (gy, gx) = canvas coordinates of map px (0, 0) (grid anchor), pitch = vox per column px (rows: 1 vox / px). Returns (rows, counts)."""
    B = cv2.GaussianBlur(np.nan_to_num(p, nan=0.0).astype(np.float32), (0, 0), 1.5); lab, n = ndi.label((B > TAU) & D, structure=np.ones((3, 3), bool))
    rows = []; cnt = dict(components=int(n), cells=0, small=0, few_ridge=0, no_ring=0)
    ringok = cov & valid & (B <= TAU_LO); H, W = p.shape
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None: continue
        y0, y1 = max(sl[0].start - RING[1] - 1, 0), min(sl[0].stop + RING[1] + 1, H); x0, x1 = max(sl[1].start - RING[1] - 1, 0), min(sl[1].stop + RING[1] + 1, W)
        c = lab[y0:y1, x0:x1] == i + 1
        edt = ndi.distance_transform_edt(np.pad(c, 1), sampling=(1.0, pitch))[1:-1, 1:-1]; sk = thin(c)
        dout = ndi.distance_transform_edt(~c); ring = (dout >= RING[0]) & (dout <= RING[1]) & ringok[y0:y1, x0:x1]
        yy = (np.arange(y0, y1) + gy) // GRID; xx = (np.arange(x0, x1) + gx) // GRID; cell = yy[:, None] * 100000 + xx[None, :]
        cc = ct[:, y0:y1, x0:x1]; pp = p[y0:y1, x0:x1]
        for cid in np.unique(cell[c]):
            cnt['cells'] += 1; u = c & (cell == cid); npx = int(u.sum())
            if npx < MIN_PX: cnt['small'] += 1; continue
            r = u & sk
            if r.sum() < MIN_RIDGE: cnt['few_ridge'] += 1; continue
            cy, cx = int(cid // 100000), int(cid % 100000); ly0, ly1 = cy * GRID - gy - y0 - RING[1], (cy + 1) * GRID - gy - y0 + RING[1]
            lx0, lx1 = cx * GRID - gx - x0 - RING[1], (cx + 1) * GRID - gx - x0 + RING[1]; win = np.zeros_like(c); win[max(ly0, 0):max(ly1, 0), max(lx0, 0):max(lx1, 0)] = True
            rg = ring & win
            if rg.sum() < MIN_RING: cnt['no_ring'] += 1; continue
            prof = cc[:, u].astype(np.float64).mean(1) - cc[:, rg].astype(np.float64).mean(1); l = int(np.argmax(prof)); ls = float(l)
            if 0 < l < len(prof) - 1:
                den = prof[l - 1] - 2 * prof[l] + prof[l + 1]
                if den < 0: ls = l + 0.5 * (prof[l - 1] - prof[l + 1]) / den
            rows.append(dict(amp=float(np.median(pp[r])), width=float(2 * np.median(edt[r])), depth=ls - SURF, npx=npx, n_ridge=int(r.sum()), comp=i + 1,
                             comp_px=int(c.sum()), y=int(y0 + gy + np.nonzero(u)[0].mean()), x=int(x0 + gx + np.nonzero(u)[1].mean()), prof=[round(float(v), 3) for v in prof]))
    return rows, cnt
# ---------------- real side ----------------
def real_side(device, threads, outd):
    sys.dont_write_bytecode = True; sys.path.insert(0, SPIRAL_CODE); import sp_score as SP
    masks, M, _, _, _ = SP.area_masks(IN_EF, 'T16', ZB); A = masks['b1h0']; ii, jj = np.nonzero(A)
    assert (ii.min(), ii.max() + 1, jj.min(), jj.max() + 1) == BOX, 'T16_b1h0 box'
    R = zarr.open_group(f'{REND}/T16.zarr', mode='r')['0']; Hc, Wc = R.shape[1:]
    oy, ox = max(BOX[0] - S, 0), max(BOX[2] - S, 0); H, W = min(BOX[1] + S, Hc) - oy, min(BOX[3] + S, Wc) - ox
    ct = np.asarray(R[:, oy:oy + H, ox:ox + W]); valid = M[oy:oy + H, ox:ox + W]; Aw = A[oy:oy + H, ox:ox + W]
    ib = np.pad((~valid).astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0))); I = S - 2 * MG
    full = (ib[S:, S:] - ib[:-S, S:] - ib[S:, :-S] + ib[:-S, :-S]) == 0          # crop with top-left (y, x) (window frame) fully valid
    p = np.full((H, W), np.nan, np.float32); cov = np.zeros((H, W), bool); crops = []; t_inf = []
    load_net(device, threads)
    for sy in range(BOX[0] - MG - oy - I, BOX[1] - MG - oy + 1, LAT):
        for sx in range(BOX[2] - MG - ox - I, BOX[3] - MG - ox + 1, LAT):
            if sy < 0 or sx < 0 or sy + S > H or sx + S > W or not full[sy, sx]: continue
            if (Aw[sy + MG:sy + S - MG, sx + MG:sx + S - MG] & ~cov[sy + MG:sy + S - MG, sx + MG:sx + S - MG]).sum() < NEW_SHARE * I * I: continue
            t0 = time.process_time(); w0 = time.time(); q = predict(ct[:, sy:sy + S, sx:sx + S]); t_inf.append((time.process_time() - t0, time.time() - w0))
            new = np.zeros((H, W), bool); new[sy + MG:sy + S - MG, sx + MG:sx + S - MG] = True; new &= ~cov
            p[new] = q[new[sy:sy + S, sx:sx + S]]; cov |= new; crops.append([int(sy + oy), int(sx + ox)])
    np.save(f'{outd}/R3_REAL_map.npy', p.astype(np.float16)); json.dump(dict(origin=[oy, ox], r3_md5=SELF_MD5), open(f'{outd}/R3_REAL_map.json', 'w'))
    Xp = np.load(f'{PX}/T16_X.npy', mmap_mode='r'); Yp = np.load(f'{PX}/T16_Y.npy', mmap_mode='r'); Zp = np.load(f'{PX}/T16_Z.npy', mmap_mode='r')
    P = np.stack([np.asarray(a[BOX[0]:BOX[1], BOX[2]:BOX[3]], np.float64) for a in (Xp, Yp, Zp)]); stp = np.linalg.norm(np.diff(P, axis=2), axis=0)
    okp = np.isfinite(stp) & A[BOX[0]:BOX[1], BOX[2] + 1:BOX[3]] & A[BOX[0]:BOX[1], BOX[2]:BOX[3] - 1]
    pitch = float(np.median(stp[okp])); D = Aw & cov; rows, cnt = strokes(p, cov, ct, valid, D, oy, ox, pitch)
    out = dict(side='REAL', r3_md5=SELF_MD5, area='T16_b1h0', box=BOX, crops=crops, n_crops=len(crops), area_px=int(A.sum()), measured_px=int(D.sum()),
               measured_share=float(D.sum() / A.sum()), map_q=[float(v) for v in np.nanpercentile(p[D], [50, 80, 90, 95, 99])],
               col_pitch_median=pitch, counts=cnt, n=len(rows), strokes=rows,
               cpu_s_per_crop=float(np.mean([a for a, _ in t_inf])), wall_s_per_crop=float(np.mean([b for _, b in t_inf])), device=device, threads=threads)
    return out
# ---------------- synthetic side ----------------
class FoldXSampler:
    """factory.Sampler's rule restricted to SYN_TURNS; draws overlapping an earlier crop of the same turn are redrawn."""
    def __init__(self, seed):
        assert file_md5(FOLDX) == FOLDX_MD5, 'FOLDX md5'; Fz = np.load(FOLDX); self.rng = np.random.default_rng(seed); self.turns = []; self.taken = []
        for k in SYN_TURNS:
            assert k not in BAD_TURNS and k in Fz.files, k
            bad = ~Fz[k].astype(bool) | Fz[k + '_x'].astype(bool); ii = np.pad(bad.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            ys, xs = np.nonzero((ii[S:, S:] - ii[:-S, S:] - ii[S:, :-S] + ii[:-S, :-S]) == 0)
            if len(ys): self.turns.append((k, ys.astype(np.int32), xs.astype(np.int32)))
        w = np.array([len(t[1]) for t in self.turns], float); self.p = w / w.sum(); self.info = {t[0]: int(len(t[1])) for t in self.turns}
    def draw(self):
        for _ in range(1000):
            k, ys, xs = self.turns[self.rng.choice(len(self.turns), p=self.p)]; i = int(self.rng.integers(len(ys))); y0, x0 = int(ys[i]), int(xs[i])
            if not any(t == k and abs(y0 - a) < S and abs(x0 - b) < S for t, a, b in self.taken): break
        self.taken.append((k, y0, x0))
        bg = np.asarray(zarr.open_group(f'{REND}/{k}.zarr', mode='r')['0'][:, y0:y0 + S, x0:x0 + S])
        P = np.stack([np.load(f'{PX}/{k}_{c}.npy', mmap_mode='r')[y0:y0 + S, x0:x0 + S] for c in 'XYZ']).astype(np.float64)
        stp = np.linalg.norm(np.diff(P, axis=2), axis=0); pitch = float(np.median(stp[np.isfinite(stp)]))
        return k, y0, x0, bg, pitch, float(np.median(P[2]))
def load_gen(path):
    spec = importlib.util.spec_from_file_location('gen', path); g = importlib.util.module_from_spec(spec); sys.modules['gen'] = g; spec.loader.exec_module(g); return g
def synth_side(a, amp_mult=None, mix=None):
    gen = load_gen(a.gen); cfg = gen.cfg_full(json.load(open(a.config))); cmd5 = gen.cfg_md5(cfg)   # QC keyed by the SHIPPING config md5
    MIX = dict(mix) if mix is not None else {'strong': 1.0}   # v2: 'shipping' side plants the config's own strength_mix
    c3 = dict(cfg, strength_mix=MIX)
    if amp_mult is not None: assert a.mode == 'mechanics' and cfg['mode'] in ('bank', 'proj'); c3['amp_jitter_sd'] = 0.0
    assert c3['surf_src'] == 13.5 and 9.5 <= c3['surf_dst'] <= 11.5, '0211 depth mapping 13.5 -> surf_dst (v2: label-free measured value, 9.5..11.5)'
    a.bank = a.bank or cfg.get('bank') or BANK_DEFAULT; a.sig = a.sig or cfg.get('sig') or SIG_DEFAULT   # config's own bank / sig first
    if cfg.get('bank_index_md5') and a.bank == cfg.get('bank'): assert file_md5(f'{a.bank}/INDEX.json') == cfg['bank_index_md5'], 'bank INDEX md5'
    if cfg.get('sig_md5') and a.sig == cfg.get('sig'): assert file_md5(a.sig) == cfg['sig_md5'], 'sig md5'
    sig = json.load(open(a.sig)) if os.path.exists(a.sig) else None; bank = gen.Bank(a.bank, exclude=RES)
    if amp_mult is not None:   # MECHANICS ONLY: scale every loaded residual
        _ld = bank.load; bank.load = lambda i: (lambda u: dict(u, R=u['R'] * float(amp_mult)))(_ld(i))
    assert all(bank.by[k] for k in MIX), 'bank lacks a planted strength'
    seed = zlib.crc32(f"R3{'MECH' if amp_mult is not None else ''}{'MIX' if mix is not None else ''}|{cfg['seed']}|{cmd5}".encode()); smp = FoldXSampler(seed); rng = np.random.default_rng(seed + 1)
    allow = np.ones((S, S), bool)
    inner = np.zeros((S, S), bool); inner[MG:S - MG, MG:S - MG] = True
    load_net(a.device, a.threads); rows, crops, t_inf, cnt = [], [], [], {}
    ncr = min(a.n_crops, 10) if amp_mult is not None else (min(a.n_crops, 2) if a.dry else a.n_crops)
    for ci in range(ncr):
        T, y0, x0, bg, pitch, zmed = smp.draw(); c = dict(c3, x_scale=1.0 / pitch)
        o, truth, units, masks = gen.plant(bg, allow, bank, c, rng, sig)
        assert all(u['seg'] not in RES for u in units), 'reserved segment planted'
        rec = dict(turn=T, y0=y0, x0=x0, pitch=pitch, z_median=zmed, n_units=len(units), units=units)
        if not units: crops.append(rec); continue
        t0 = time.process_time(); w0 = time.time(); q = predict(o); t_inf.append((time.process_time() - t0, time.time() - w0))
        Fp = ndi.distance_transform_edt(~np.any(masks, 0)) <= FOOT
        r, k = strokes(q, inner, o, o.max(0) > 0, Fp & inner, 0, 0, pitch)
        for x in r: x.update(turn=T, crop=ci)
        rows += r; crops.append(dict(rec, n_strokes=len(r))); cnt = {kk: cnt.get(kk, 0) + v for kk, v in k.items()}
    man = gen.manifest(cfg, a.sig, a.bank, dict(step='R3', r3_cfg=dict(strength_mix=MIX, x_scale='1/pitch per crop', allow='all-True')))
    return dict(side='SYNTH', gen_path=os.path.abspath(a.gen), bank=a.bank, sig=a.sig, gen_manifest=man, config_md5_shipping=cmd5, seed=seed, sampler_turns=smp.info, crops=crops,
                n_crops=len(crops), n_units=int(sum(x['n_units'] for x in crops)), counts=cnt, n=len(rows), strokes=rows,
                cpu_s_per_crop=float(np.mean([x for x, _ in t_inf])) if t_inf else None, wall_s_per_crop=float(np.mean([y for _, y in t_inf])) if t_inf else None)
# ---------------- test ----------------
def power(real, n_s, seed=1214, sims=400):
    from scipy import stats
    real = np.asarray(real, float); n_r = len(real); sd = float(np.std(real, ddof=1)); rng = np.random.default_rng(seed)
    dcrit = 1.358 * np.sqrt((n_r + n_s) / (n_r * n_s))
    for d in np.arange(0.0, 3.01, 0.05):
        rej = 0
        for _ in range(sims):
            a = rng.choice(real, n_r); b = rng.choice(real, n_s) + d * sd; rej += stats.ks_2samp(a, b).pvalue < .05
        if rej / sims >= .8: return dict(D_crit=float(dcrit), min_shift_sd_80pct=round(float(d), 2), min_shift_native=float(d * sd), real_sd=sd)
    return dict(D_crit=float(dcrit), min_shift_sd_80pct='>3', real_sd=sd)
def ks(real, syn):
    from scipy import stats
    out = {}; ok = True
    for m in ('amp', 'width', 'depth'):
        a = np.array([r[m] for r in real['strokes']]); b = np.array([r[m] for r in syn['strokes']])
        t = stats.ks_2samp(a, b); q = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])]
        out[m] = dict(n_real=len(a), n_syn=len(b), real_q25_50_75=q(a), syn_q25_50_75=q(b), D=float(t.statistic), p=float(t.pvalue), pass_=bool(t.pvalue > .05),
                      power=power(a, len(b)))
        ok &= t.pvalue > .05
    flag = '' if (real['n'] >= MIN_N and syn['n'] >= MIN_N) else f' (UNDERPOWERED: n_real {real["n"]}, n_syn {syn["n"]}, < {MIN_N})'
    return out, ('PASS' if ok else 'FAIL') + flag
def match_amp(real_strokes, syn_strokes, kmax=5):
    """v2 FROZEN matching rule (the checker 00:02 merged rule (ii); test-time selection only): k = min(kmax, n_syn // n_real); real strokes in ascending
    amplitude order (ties: original index); each takes its k nearest-amplitude UNUSED synthetic strokes (|amp diff|, ties: lower synthetic index).
    Real amplitudes are used for this matching only."""
    ra = np.array([r['amp'] for r in real_strokes], float); sa = np.array([r['amp'] for r in syn_strokes], float)
    k = int(min(kmax, len(sa) // max(len(ra), 1))); used = np.zeros(len(sa), bool); pick = []
    for i in np.lexsort((np.arange(len(ra)), ra)):
        d = np.abs(sa - ra[i]); d[used] = np.inf
        for j in np.lexsort((np.arange(len(sa)), d))[:k]:
            if np.isfinite(d[j]): used[j] = True; pick.append(int(j))
    return sorted(pick), k
def merged(real, mix_side):
    """v2 verdict (the checker 00:02): amplitude KS on the shipping-mix strokes as planted; width and depth KS on the amplitude-matched subsample;
    PASS iff all 3 p > .05; UNDERPOWERED flag as v1."""
    from scipy import stats
    pick, k = match_amp(real['strokes'], mix_side['strokes']); sub = [mix_side['strokes'][j] for j in pick]
    q = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])]; out = {}; ok = True
    for m, side in (('amp', mix_side['strokes']), ('width', sub), ('depth', sub)):
        a = np.array([r[m] for r in real['strokes']]); b = np.array([r[m] for r in side]); t = stats.ks_2samp(a, b)
        out[m] = dict(on='shipping mix, all strokes' if m == 'amp' else f'amplitude-matched subsample (k={k})', n_real=len(a), n_syn=len(b),
                      real_q25_50_75=q(a), syn_q25_50_75=q(b), D=float(t.statistic), p=float(t.pvalue), pass_=bool(t.pvalue > .05), power=power(a, len(b)))
        ok &= t.pvalue > .05
    amp_check = stats.ks_2samp([r['amp'] for r in real['strokes']], [r['amp'] for r in sub])
    flag = '' if (real['n'] >= MIN_N and len(sub) >= MIN_N) else f' (UNDERPOWERED: n_real {real["n"]}, n_syn_matched {len(sub)}, < {MIN_N})'
    return out, ('PASS' if ok else 'FAIL') + flag, dict(k=k, n_matched=len(sub), matched_idx=pick, matched_amp_ks_p=float(amp_check.pvalue))
def terciles_report(real, mix_side):
    """B (REPORT-ONLY): width / depth KS within real-amplitude terciles."""
    from scipy import stats
    ra = np.array([r['amp'] for r in real['strokes']]); cuts = np.percentile(ra, [100 / 3, 200 / 3]); out = {}
    for t, (lo, hi) in enumerate(((-np.inf, cuts[0]), (cuts[0], cuts[1]), (cuts[1], np.inf))):
        R = [r for r in real['strokes'] if lo <= r['amp'] < hi]; Sy = [r for r in mix_side['strokes'] if lo <= r['amp'] < hi]
        out[f't{t}'] = {m: (dict(n_real=len(R), n_syn=len(Sy), p=float(stats.ks_2samp([r[m] for r in R], [r[m] for r in Sy]).pvalue)) if len(R) > 1 and len(Sy) > 1 else None) for m in ('width', 'depth')}
    return out
def selftest():
    sys.path.insert(0, VSRC); _p = types.ModuleType('vesuvius'); _p.__path__ = [os.path.join(VSRC, 'vesuvius')]; sys.modules['vesuvius'] = _p
    from vesuvius.ink_detection.data.normalization import normalize_image
    from vesuvius.ink_detection.config import NormalizationConfig
    rng = np.random.default_rng(0); x = rng.integers(0, 256, (17, 64, 64)).astype(np.float32)
    d = float(np.abs(norm(x) - normalize_image(x, NormalizationConfig(mode='robust_mad'))).max()); print('norm vs villa robust_mad max |diff|', d); assert d < 1e-3
    from vesuvius.ink_detection.inference.infer import center_crop_layer_indices
    ci = list(center_crop_layer_indices(np.arange(23), output_depth=17)); assert ci == list(range(3, 20)), ci; print('layers 3..19 OK')
    p = np.zeros((S, S), np.float32); p[100:140, 60:330] = 0.9; ct = np.full((23, S, S), 100, np.uint8); ct[8, 100:140, 60:330] = 130
    rows, cnt = strokes(p, np.ones((S, S), bool), ct, np.ones((S, S), bool), np.ones((S, S), bool), 0, 0, 0.8)
    print('fabricated bar 40 rows x 270 cols:', cnt, [(round(r['amp'], 2), round(r['width'], 1), round(r['depth'], 2)) for r in rows])
    assert len(rows) == 2 and all(abs(r['amp'] - .9) < 1e-3 and 36 <= r['width'] <= 42 and abs(r['depth'] + 3) < .01 for r in rows)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['selftest', 'real', 'run', 'mechanics']); ap.add_argument('--gen'); ap.add_argument('--config')
    ap.add_argument('--bank'); ap.add_argument('--sig')
    ap.add_argument('--n-crops', type=int, default=200); ap.add_argument('--device', default='cpu'); ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--dry', action='store_true'); ap.add_argument('--amp-mult', type=float); ap.add_argument('--out', default=OUTD); a = ap.parse_args()
    assert a.threads <= 6
    if a.mode == 'selftest': selftest(); return
    if a.amp_mult is not None and a.mode != 'mechanics': sys.exit('REFUSED: --amp-mult is allowed only in the mechanics DRY mode')
    if a.mode == 'mechanics':
        assert a.amp_mult is not None, '--amp-mult required'; os.makedirs(f'{a.out}/mech', exist_ok=True); t0 = time.time()
        syn = synth_side(a, a.amp_mult); ok = syn['n'] > 0 and all(np.isfinite([r[m] for r in syn['strokes'] for m in ('amp', 'width', 'depth')]))
        json.dump(dict(DRY='MECHANICS DRY: amplitude x%g; NOT a result; never compared with real' % a.amp_mult, r3_md5=SELF_MD5, synth=syn),
                  open(f'{a.out}/mech/R3_MECH_DRY.json', 'w'), indent=0, default=float)
        print('MECHANICS DRY (not a result): crops', syn['n_crops'], 'units planted', syn['n_units'], '| n strokes found > 0 (with finite amp/width/depth):',
              'yes' if ok else 'no', '| cpu s / crop', syn['cpu_s_per_crop'], 'wall s / crop', syn['wall_s_per_crop'], '| total wall s %.0f' % (time.time() - t0)); return
    os.makedirs(a.out, exist_ok=True); rp = f'{a.out}/R3_REAL.json'
    real = json.load(open(rp)) if os.path.exists(rp) else None
    if real is None or real['r3_md5'] != SELF_MD5 or real['device'] != a.device:
        real = real_side(a.device, a.threads, a.out); json.dump(real, open(rp, 'w'), indent=0)
    print('REAL n', real['n'], 'crops', real['n_crops'], 'cpu s / crop %.2f' % real['cpu_s_per_crop'], 'wall s / crop %.2f' % real['wall_s_per_crop'], flush=True)
    if a.mode == 'real': return
    syn = synth_side(a)
    if a.dry:
        o = dict(DRY='DRY RUN: smoke test of the machinery only; NOT a result; no synthetic-vs-real statistic is computed.', r3_md5=SELF_MD5,
                 real_n=real['n'], synth=syn)
        json.dump(o, open(f'{a.out}/R3_DRY.json', 'w'), indent=0, default=float); print('DRY synth crops', syn['n_crops'], 'units', syn['n_units'], 'strokes', syn['n'], '(DRY, not a result)'); return
    res, verdict = ks(real, syn)
    o = dict(gate='R3', verdict=verdict, r3_md5=SELF_MD5, frozen_text="argus3's response to synthetic STRONG ink planted on 0211 papyrus vs real 0211 text at T16_b1h0. Response amplitude, stroke width and depth of maximum: KS p > .05 each.",
             tests=res, real={k: v for k, v in real.items() if k != 'strokes'}, synth={k: v for k, v in syn.items() if k != 'strokes'},
             real_strokes=real['strokes'], synth_strokes=syn['strokes'])
    cfg_ship = json.load(open(a.config)); mixd = cfg_ship.get('strength_mix') or load_gen(a.gen).DEFAULT['strength_mix']
    mix = mix_side = synth_side(a, None, mixd); res2, verdict2, minfo = merged(real, mix_side)
    o = dict(gate='R3 v2 (the checker 00:02 merged rule, binding from round 3)', verdict=verdict2, r3_md5=SELF_MD5, shipping_strength_mix=mixd,
             merged_tests=res2, matching=minfo, B_terciles_REPORT_ONLY=terciles_report(real, mix_side),
             original_strong_only=dict(verdict=verdict, tests=res, synth={k: v for k, v in syn.items() if k != 'strokes'}, synth_strokes=syn['strokes']),
             real={k: v for k, v in real.items() if k != 'strokes'}, mix_synth={k: v for k, v in mix_side.items() if k != 'strokes'},
             real_strokes=real['strokes'], mix_strokes=mix_side['strokes'])
    p = f"{a.out}/R3v2_RESULT_{syn['gen_manifest']['gen_version']}_{syn['config_md5_shipping']}.json"; json.dump(o, open(p, 'w'), indent=0, default=float)
    print('R3v2', verdict2, {m: (round(v['p'], 4), v['n_real'], v['n_syn']) for m, v in res2.items()}, '| original strong-only', verdict, {m: round(v['p'], 4) for m, v in res.items()}, p)
if __name__ == '__main__': main()
