"""the painter lab R2 DIAGNOSTICS (REPORT-ONLY; never a verdict, never a gate input). Why does argus3 barely respond to planted ink?
Reuses code/r2.py (imported, unchanged: windows / segment asserts, truth checks, build, maps, p5like, p6like = READERWORK8 p6_decoy unchanged).
Windows: every 2nd D1 TRAIN window (31; T9 floor), same list for every diagnostic. Bank: the painter lab cbank/PLACE_Gll (all components, npz in c1).
Outputs: DISK/prizes_renders/the painter lab/r2diag/<diag>/<view>/<win>_S/{sv.npy | -> , truth.npy, pap.npy ->, win.json, p1_k+0.npy (-> )}.
  view X       = the manipulated window, truth = the manipulated / relocated ink only (other real ink NEUTRAL 100: never ink, never blank).
  view ref     = the SAME map, truth = the source components IN PLACE only (relocated copies and other ink NEUTRAL)   [D-a, D-e].
  view ref_real= the untouched REAL map (the painter lab/real_d1_maps), the same in-place truth.
Diagnostics:
  Da  TRANSPLANT-OWN: each real component's OWN residual (cbank R, bank mode: R x (weight > 0), no rotation / warp, amp 1) re-planted in its OWN
      window at a background-matched teacher-blank spot (|b_spot - b_src| <= 2, b = mean SV layers 6-21 over the footprint's non-ink px),
      truth carried along (tv, other ink removed as gen). Stochastic rounding of touched voxels (seeded).
  Da0 the same placements and truth with amplitude 0 (sv == the real window; map = the real map): zero control.
  De  WHOLE-PATCH TRANSPLANT: raw SV of the component's 12-px dilation + 4-px rim (EDT <= 16) copied to a background-matched blank spot,
      4-px linear feather (alpha 1 at d <= 12 -> 0 at d = 16), rint. Truth carried (own px real t; other ink in the patch NEUTRAL).
  Dd  CONTEXT ABLATION: component IN PLACE; inside a 256 x 256 box around it every voxel farther than k = max(12, width) px from its mask is
      replaced by raw SV of a background-matched teacher-blank region of the same window (offset search, |b| <= 2, >= 98 % blank),
      feathered over 4 px at the keep seam and at the box edge; only target papyrus px are replaced. Boxes do not overlap. vs ref_real.
  Db_x2 / Db_x4 DOSE: r2.build (unchanged) with configs/v01_bank.json + amp_scale 2 / 4, --n-per-window 16, on the same 31 windows;
      paired per scorer unit with the R2 bank run (03ca5de4_n16, same seed -> same placements; truth md5 checked).
  Dr  REPLACE: out = SV_t + w ((B_t + R_s) - SV_t), w = cbank weight (soft footprint), B_t = cbank estimator on the target window with all planted
      footprints excluded, R_s = SV - B_s (unweighted) at the source; Da_al / Dr_al: R_s shifted in depth by delta in [-3, 3] (step .25) maximising
      corr(mean B_s depth profile shifted, mean B_t profile) over the footprint. Same spots / truth as Da (paired). Stochastic rounding.
  Dr0 / Drb NULLS (same spots / truth): replace with R = 0 (target low-pass only) / with a residual of the same shape + weight cut from teacher-blank
      papyrus (t < 64, >= 24 px from t > 64, >= 98 % of the footprint) of the same window, never the target spot.
  DrRF (the checker): Dr with the source residual, weight and truth rotated 90 / 180 / 270 deg and / or flipped (seeded per component, layer axis
      untouched), centred on the Da spot (first of the 7 ops that fits allow / gap). Memorised-patch response should drop; generic texture should not.
  OOS mode: env R2DIAG_WINLIST (READERWORK8 OOS_WINDOWS.json), R2DIAG_BANK (data/oosbank), R2DIAG_OUT (the painter lab/r2diag_oos); boot reports per tier.
Eval per diag / view: r2.p5like (per-bin missed / near-complete, per-unit r at 5 % FPR, frame (-8, -8)), r2.p6like (path AUC d1 / d2 + PC),
  per-COMPONENT paired r (scorer ridge px of the component mask, the view's own tau) and mean map response on those ridge px.

Dshift_<tag> (the lead 23:0x): gen mode 'shift' (no residual; papyrus displaced in depth by d x the smoothed teacher field), configs/v01_mean.json
  + mode shift, shift_d = d for every strength, shift_sigma 2, shape stroke (blob = control); same seed / placements as R2 mean (paired)."""
import sys, os, glob, json, zlib, shutil, time
sys.dont_write_bytecode = True
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r2
U = r2.U; NEUTRAL = r2.NEUTRAL; MARGIN = r2.MARGIN; MAP = r2.MAP
# OOS run (the lead 23:3x): R2DIAG_OUT / R2DIAG_BANK / R2DIAG_WINLIST (READERWORK8 data_oos/OOS_WINDOWS.json rows) select another window set + bank + output.
OUTB = os.environ.get('R2DIAG_OUT', f'{r2.BASE}/r2diag'); REAL = os.environ.get('R2DIAG_REAL', f'{r2.BASE}/real_d1_maps'); REALSUF = os.environ.get('R2DIAG_REALSUF', '')
WINROOT = os.environ.get('R2DIAG_WINROOT', r2.D1ROOT)   # OOS: a symlink root without '0211' in its path (p6_decoy / check_seg refuse it)
def realmap(wn): return f'{REAL}/{wn}{REALSUF}/{MAP}'
BANK = os.environ.get('R2DIAG_BANK', f'{r2.BASE}/cbank/PLACE_Gll')
WINLIST = os.environ.get('R2DIAG_WINLIST'); LOGF = f'{r2.LOGD}/r2diag{"_oos" if WINLIST else ""}.log'
R2BANK = f'{r2.BASE}/v00/r2/03ca5de4812c3d3bb90ba2c22b08bc13_n16'; CFG_BANK = 'LABS/first_painters/configs/v01_bank.json'
BTOL, MINALLOW, TRIES = 2.0, 0.98, 800; DD_BLANK = 0.95   # Dd source: >= 95 % teacher-blank (any ink copied in is NEUTRAL)
def log(m): r2.log(m, LOGF)
def windows():
    if not WINLIST: return r2.d1_windows()[::2]
    rows = json.load(open(WINLIST))['rows']; W = sorted(f"{WINROOT}/{os.path.basename(r['path'])}" for r in rows)
    for r in rows:
        assert r['seg'] not in r2.RES and r['seg'] not in r2.DEVSEGS, f"REFUSED OOS segment {r['seg']} (reserve / DEV)"
        wp = f"{WINROOT}/{os.path.basename(r['path'])}"; assert os.path.realpath(wp) == os.path.realpath(r['path']), wp
        r2.check_seg(r['seg'], wp); assert json.load(open(f"{wp}/win.json"))['seg'] == r['seg']
    return W
def tiers():
    if not WINLIST: return {'D1sub31': {os.path.basename(w) for w in windows()}}
    rows = json.load(open(WINLIST))['rows']; T = {}
    for r in rows: T.setdefault(f"tier{r['tier']}", set()).add(os.path.basename(r['path']))
    return T
IDX = json.load(open(f'{BANK}/INDEX.json')); NPZ = IDX.get('npz_dir', BANK)
for it in IDX['items']: assert it['seg'] not in r2.FORBID, it

class Win:
    def __init__(self, wd):
        self.wd = wd; self.wn = os.path.basename(wd); self.j = json.load(open(f'{wd}/win.json')); r2.check_seg(self.j['seg'], wd)
        self.sv = np.load(f'{wd}/sv.npy'); self.t = np.load(f'{wd}/truth.npy'); self.pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = self.t.shape
        self.S = self.sv[6:22].astype(np.float32).mean(0)
        ink = self.t >= 128; self.lab, _ = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
        _, (iy, ix) = ndi.distance_transform_edt(self.lab == 0, return_indices=True); self.nearest = self.lab[iy, ix]
        self.near = ndi.distance_transform_edt(~(self.t >= 64)) < 8
        inner = np.zeros((H, W), bool); inner[MARGIN:H - MARGIN, MARGIN:W - MARGIN] = True; self.inner = inner
        self.allow = (self.t <= 64) & ~self.near & self.pap & inner
        self.comps = []
        for it in IDX['items']:
            if it['win'] != self.wn: continue
            ci = int(it['name'].rsplit('_c', 1)[1]); z = np.load(f"{NPZ}/{it['name']}.npz"); y0, x0 = int(z['y0']), int(z['x0']); m = z['mask']
            mf = self.lab == ci; assert np.array_equal(mf[y0:y0 + m.shape[0], x0:x0 + m.shape[1]], m) and mf.sum() == m.sum(), it['name']
            self.comps.append(dict(it, ci=ci, y0=y0, x0=x0, z=z))
    def own(self, ci, mf=None):
        mf = self.lab == ci if mf is None else mf
        return (self.nearest == ci) & (ndi.distance_transform_edt(~mf) <= 12)

def place(w, F, ys, xs, rs, used, bsrc):
    """F (h, w) footprint; returns (Y, X) top-left of a blank, background-matched spot or None."""
    h, wd_ = F.shape; H, W = w.t.shape
    if h >= H - 2 * MARGIN or wd_ >= W - 2 * MARGIN: return None
    for _ in range(TRIES):
        Y = int(rs.integers(MARGIN, H - MARGIN - h)); X = int(rs.integers(MARGIN, W - MARGIN - wd_))
        if abs(Y - ys) < 2 and abs(X - xs) < 2: continue
        if w.allow[Y:Y + h, X:X + wd_][F].mean() < MINALLOW or used[Y:Y + h, X:X + wd_][F].any(): continue
        if abs(float(w.S[Y:Y + h, X:X + wd_][F].mean()) - bsrc) <= BTOL: return Y, X
    return None

def write_view(vroot, wn, j, truth, diag, sv=None, sv_link=None, map_link=None, extra=None):
    od = f'{vroot}/{wn}_S'; tmp = od + '.tmp'; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    if sv is not None: np.save(f'{tmp}/sv.npy', sv)
    else: os.symlink(sv_link, f'{tmp}/sv.npy')
    np.save(f'{tmp}/truth.npy', truth.astype(np.uint8)); os.symlink(f'{WINROOT}/{wn}/pap.npy', f'{tmp}/pap.npy')
    if map_link: os.symlink(map_link, f'{tmp}/{MAP}')
    json.dump(dict(j, role='SYNTH_R2', DIAG=diag, DIAGNOSTIC_NOT_A_VERDICT=True, config_md5='r2diag', DRY=False, src_win=wn, units=[], **(extra or {})),
              open(f'{tmp}/win.json', 'w'), indent=1, default=float)
    shutil.rmtree(od, ignore_errors=True); os.replace(tmp, od)

def neutral_except(t, keep):   # real t on keep px; every other t >= 64 px -> NEUTRAL
    out = t.copy(); out[(t >= 64) & ~keep] = NEUTRAL; return out

def build_Da(W):
    for wd in W:
        w = Win(wd); H, Wd = w.t.shape; rs = np.random.default_rng(zlib.crc32(f'Da|{w.wn}'.encode())); used = np.zeros((H, Wd), bool)
        out = w.sv.astype(np.float32); tcopy = np.zeros((H, Wd), np.uint8); fpall = np.zeros((H, Wd), bool); keep = np.zeros((H, Wd), bool); recs = []
        order = rs.permutation(len(w.comps))
        for k in order:
            c = w.comps[k]; z = c['z']; dl = z['dil'] & (z['weight'] > 0); h, ww = dl.shape; y0, x0 = c['y0'], c['x0']
            bsrc = float(w.S[y0:y0 + h, x0:x0 + ww][dl & (w.t[y0:y0 + h, x0:x0 + ww] < 64)].mean())
            p = place(w, dl, y0, x0, rs, used, bsrc)
            if p is None: recs.append(dict(name=c['name'], ci=c['ci'], placed=False)); continue
            Y, X = p; R = z['R'].astype(np.float32) * (z['weight'] > 0)[None]
            out[:, Y:Y + h, X:X + ww] += R
            tv = np.where(ndi.binary_dilation(z['other'], iterations=3), 0, z['tv']).astype(np.uint8)
            tr = tcopy[Y:Y + h, X:X + ww]; np.maximum(tr, np.where(dl, tv, 0).astype(np.uint8), out=tr)
            fpall[Y:Y + h, X:X + ww] |= dl; used[Y:Y + h, X:X + ww] |= ndi.binary_dilation(dl, iterations=8); keep |= w.own(c['ci'])
            recs.append(dict(name=c['name'], ci=c['ci'], placed=True, dy=Y - y0, dx=X - x0, strength=c['strength'], tmed=c['tmed'], width=c['width'],
                             b_src=bsrc, b_dst=float(w.S[Y:Y + h, X:X + ww][dl].mean())))
        ch = out != w.sv; rr = np.random.default_rng(zlib.crc32(f'Da-round|{w.wn}'.encode()))
        o = w.sv.copy(); o[ch] = np.clip(np.floor(out[ch] + rr.random(int(ch.sum()), dtype=np.float32)), 0, 255).astype(np.uint8)
        tX = np.where(w.t >= 64, NEUTRAL, 0).astype(np.uint8); P = (tcopy > 0) & (w.t < 64); tX[P] = tcopy[P]
        fps = [fpall]; r2.check_truth(w.t, tX, w.pap, fps, [True])
        tref = neutral_except(w.t, keep); tref[fpall & (tcopy >= 64)] = NEUTRAL
        ex = dict(components=recs)
        write_view(f'{OUTB}/Da/X', w.wn, w.j, tX, 'Da', sv=o, extra=ex)
        write_view(f'{OUTB}/Da/ref', w.wn, w.j, tref, 'Da', sv_link=f'{OUTB}/Da/X/{w.wn}_S/sv.npy', map_link=f'{OUTB}/Da/X/{w.wn}_S/{MAP}', extra=ex)
        write_view(f'{OUTB}/Da/ref_real', w.wn, w.j, tref, 'Da', sv_link=f'{wd}/sv.npy', map_link=realmap(w.wn), extra=ex)
        write_view(f'{OUTB}/Da0/X', w.wn, w.j, tX, 'Da0', sv_link=f'{wd}/sv.npy', map_link=realmap(w.wn), extra=ex)
        log(f'Da {w.wn} comps {len(w.comps)} placed {sum(r["placed"] for r in recs)}')

def build_De(W):
    for wd in W:
        w = Win(wd); H, Wd = w.t.shape; rs = np.random.default_rng(zlib.crc32(f'De|{w.wn}'.encode())); used = np.zeros((H, Wd), bool)
        out = w.sv.astype(np.float32); tX = np.where(w.t >= 64, NEUTRAL, 0).astype(np.uint8); fpall = np.zeros((H, Wd), bool); keep = np.zeros((H, Wd), bool)
        recs = []; order = rs.permutation(len(w.comps))
        for k in order:
            c = w.comps[k]; mf = w.lab == c['ci']; d = ndi.distance_transform_edt(~mf); Ff = d <= 16
            yy, xx = np.nonzero(Ff); y0, y1, x0, x1 = yy.min(), yy.max() + 1, xx.min(), xx.max() + 1
            F = Ff[y0:y1, x0:x1]; dd = d[y0:y1, x0:x1]; h, ww = F.shape
            bsrc = float(w.S[y0:y1, x0:x1][F & (w.t[y0:y1, x0:x1] < 64)].mean())
            p = place(w, F, y0, x0, rs, used, bsrc)
            if p is None: recs.append(dict(name=c['name'], ci=c['ci'], placed=False)); continue
            Y, X = p; al = (np.clip((16 - dd) / 4, 0, 1) * F).astype(np.float32)
            src = w.sv[:, y0:y1, x0:x1].astype(np.float32); dst = out[:, Y:Y + h, X:X + ww]
            out[:, Y:Y + h, X:X + ww] = al[None] * src + (1 - al[None]) * dst
            own = w.own(c['ci'], mf)[y0:y1, x0:x1]; ts = w.t[y0:y1, x0:x1]; tc = np.where((ts >= 64) & ~own, NEUTRAL, ts)
            tgt = tX[Y:Y + h, X:X + ww]; sel = (al >= .5) & (w.t[Y:Y + h, X:X + ww] < 64); tgt[sel] = tc[sel]   # target real ink stays NEUTRAL
            fpall[Y:Y + h, X:X + ww] |= F; used[Y:Y + h, X:X + ww] |= ndi.binary_dilation(F, iterations=8); keep |= w.own(c['ci'], mf)
            recs.append(dict(name=c['name'], ci=c['ci'], placed=True, dy=int(Y - y0), dx=int(X - x0), strength=c['strength'], tmed=c['tmed'],
                             width=c['width'], b_src=bsrc, b_dst=float(w.S[Y:Y + h, X:X + ww][F].mean())))
        o = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        assert (tX[w.t >= 64] == NEUTRAL).all() and not ((tX >= 128) & ~fpall).any()
        tref = neutral_except(w.t, keep); tref[fpall & (tX >= 64)] = NEUTRAL
        ex = dict(components=recs)
        write_view(f'{OUTB}/De/X', w.wn, w.j, tX, 'De', sv=o, extra=ex)
        write_view(f'{OUTB}/De/ref', w.wn, w.j, tref, 'De', sv_link=f'{OUTB}/De/X/{w.wn}_S/sv.npy', map_link=f'{OUTB}/De/X/{w.wn}_S/{MAP}', extra=ex)
        write_view(f'{OUTB}/De/ref_real', w.wn, w.j, tref, 'De', sv_link=f'{wd}/sv.npy', map_link=realmap(w.wn), extra=ex)
        log(f'De {w.wn} comps {len(w.comps)} placed {sum(r["placed"] for r in recs)}')

def build_Dd(W):
    for wd in W:
        w = Win(wd); H, Wd = w.t.shape; rs = np.random.default_rng(zlib.crc32(f'Dd|{w.wn}'.encode())); boxes = np.zeros((H, Wd), bool)
        out = w.sv.astype(np.float32); tX = neutral_except(w.t, np.zeros((H, Wd), bool)); keep = np.zeros((H, Wd), bool); recs = []
        blank = (w.t <= 64) & ~w.near
        for k in rs.permutation(len(w.comps)):
            c = w.comps[k]; mf = w.lab == c['ci']; yy, xx = np.nonzero(mf); cy, cx = int(yy.mean()), int(xx.mean())
            by0, bx0 = max(0, cy - 128), max(0, cx - 128); by1, bx1 = min(H, by0 + 256), min(Wd, bx0 + 256); by0, bx0 = max(0, by1 - 256), max(0, bx1 - 256)
            kw = max(12.0, float(c['width'])); d = ndi.distance_transform_edt(~mf[by0:by1, bx0:bx1])
            if mf.sum() != mf[by0:by1, bx0:bx1].sum() or (d[[0, -1], :] <= kw + 4).any() or (d[:, [0, -1]] <= kw + 4).any():
                recs.append(dict(name=c['name'], ci=c['ci'], placed=False, why='component + keep zone not inside the 256 box')); continue
            if boxes[max(0, by0 - 8):by1 + 8, max(0, bx0 - 8):bx1 + 8].any():
                recs.append(dict(name=c['name'], ci=c['ci'], placed=False, why='box overlap')); continue
            hb, wb = by1 - by0, bx1 - bx0; ak = np.clip((kw + 4 - d) / 4, 0, 1)
            e = np.minimum.outer(np.minimum(np.arange(hb), np.arange(hb)[::-1]), np.minimum(np.arange(wb), np.arange(wb)[::-1])); beta = np.clip(e / 4, 0, 1)
            wsrc = ((1 - ak) * beta * w.pap[by0:by1, bx0:bx1]).astype(np.float32); rep = wsrc > 0
            tb = w.t[by0:by1, bx0:bx1]; btgt = float(w.S[by0:by1, bx0:bx1][rep & (tb < 64)].mean()); got = None
            for _ in range(TRIES):
                sy, sx = int(rs.integers(0, H - hb + 1)), int(rs.integers(0, Wd - wb + 1))
                if abs(sy - by0) < 32 and abs(sx - bx0) < 32: continue
                bs = blank[sy:sy + hb, sx:sx + wb][rep]; ps = w.pap[sy:sy + hb, sx:sx + wb][rep]
                if bs.mean() < DD_BLANK or ps.mean() < .98: continue
                if abs(float(w.S[sy:sy + hb, sx:sx + wb][rep].mean()) - btgt) <= BTOL: got = (sy, sx); break
            if got is None: recs.append(dict(name=c['name'], ci=c['ci'], placed=False, why='no background-matched blank source')); continue
            sy, sx = got; src = w.sv[:, sy:sy + hb, sx:sx + wb].astype(np.float32)
            out[:, by0:by1, bx0:bx1] = (1 - wsrc[None]) * out[:, by0:by1, bx0:bx1] + wsrc[None] * src
            own = w.own(c['ci'], mf); ts = np.where(wsrc > .5, w.t[sy:sy + hb, sx:sx + wb], tb)
            ts = np.where((ts >= 64) & ~own[by0:by1, bx0:bx1], NEUTRAL, ts); tX[by0:by1, bx0:bx1] = ts
            boxes[by0:by1, bx0:bx1] = True; keep |= own
            recs.append(dict(name=c['name'], ci=c['ci'], placed=True, dy=0, dx=0, strength=c['strength'], tmed=c['tmed'], width=c['width'], keep_px=kw,
                             box=[by0, bx0, by1, bx1], src=[sy, sx], b_tgt=btgt, b_src=float(w.S[sy:sy + hb, sx:sx + wb][rep].mean())))
        o = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        assert not ((tX >= 128) & ~keep).any()
        ex = dict(components=recs)
        write_view(f'{OUTB}/Dd/X', w.wn, w.j, tX, 'Dd', sv=o, extra=ex)
        write_view(f'{OUTB}/Dd/ref_real', w.wn, w.j, neutral_except(w.t, keep), 'Dd', sv_link=f'{wd}/sv.npy', map_link=realmap(w.wn), extra=ex)
        log(f'Dd {w.wn} comps {len(w.comps)} ablated {sum(r["placed"] for r in recs)}')

R2MEAN = f'{r2.BASE}/v00/r2/d103767c71f1de34497bb92a8fba7244_n16'; CFG_MEAN = 'LABS/first_painters/configs/v01_mean.json'
def buildcfg(name, base_cfg, over):
    """r2.build (unchanged) on the 31-window subset, n16, config = base_cfg + over; output OUTB/<name>/v00/r2/<md5>_n16."""
    cfg = dict(json.load(open(base_cfg)), **over); d = f'{OUTB}/{name}'; os.makedirs(d, exist_ok=True)
    cf = f'{d}/config.json'; json.dump(cfg, open(cf, 'w'), indent=1, sort_keys=True)
    W = windows(); r2.d1_windows = lambda: W   # same 31 windows; r2.build unchanged otherwise
    import argparse; a = argparse.Namespace(gen=f'{HERE}/gen.py', config=cf, sig=cfg['sig'], bank=BANK, base=d, dry=False, limit=0, n_per_window=16)
    r2.build(a)
def buildb(scale): buildcfg(f'Db_x{scale:g}', CFG_BANK, dict(amp_scale=float(scale)))
SHIFT = {'p025': .25, 'p05': .5, 'p10': 1.0, 'p15': 1.5, 'm05': -.5, 'm10': -1.0, 'null0': 0.0, 'blob10': 1.0}
def buildshift(tag):
    d = SHIFT[tag]; buildcfg(f'Dshift_{tag}', CFG_MEAN, dict(mode='shift', shift_d={'faint': d, 'mid': d, 'strong': d}, shift_sigma=2.0,
                                                          shift_shape='blob' if tag.startswith('blob') else 'stroke'))

# ---------------------------------------------------------------- eval
def comp_r(vd, masks):
    w = U.Win(vd); p = np.load(f'{vd}/{MAP}').astype(np.float32); A = U.shift(cv2.GaussianBlur(p, (0, 0), 1.5), -8, -8); M = w.M0 & np.isfinite(A)
    ink, lab, ridge, unit, ids, nink = w.units(M); blank = (w.t <= 64) & ~w.near & M
    tau = float(np.nanpercentile(A[blank], 95)); detd = ndi.maximum_filter(np.nan_to_num(A, nan=-1) > tau, 5); out = []
    for m in masks:
        rr = ridge & m; n = int(rr.sum())
        mi = m & M; ni = int(mi.sum())   # ink-level (all placed components; the ridge >= 20 rule keeps few whole components)
        out.append(dict(n_ridge=n, r=float(detd[rr].mean()) if n >= 20 else None, resp=float(np.nanmean(A[rr])) if n else None, tau=tau,
                        n_ink=ni, r_ink=float(detd[mi].mean()) if ni else None, resp_ink=float(np.nanmean(A[mi])) if ni else None))
    return out
def unit_rows(root):
    rows = []
    for wd in r2.wins(root):
        if not os.path.exists(f'{wd}/{MAP}'): continue
        o = U.score(U.Win(wd), np.load(f'{wd}/{MAP}').astype(np.float32), -8, -8)
        if o is None: continue
        o = o[0.05]; rows += [dict(win=os.path.basename(wd), uid=int(u), tmed=float(tm), st=r2.strat(float(tm)), r=float(r)) for u, tm, r in zip(o['uid'], o['tmed'], o['r'])]
    return rows
def view_eval(root, tag):
    p5, rows = r2.p5like(root); p6 = r2.p6like(root, f'{root}/P6_{tag}.json')
    return dict(n_windows=sum(os.path.exists(f'{w}/{MAP}') for w in r2.wins(root)), p5=p5, p6=p6.get('path_auc'), p6_pc=p6.get('positive_control_ok'),
                p6_n_paths=p6.get('n_paths'), mean_r={st: (float(np.mean([x['r'] for x in rows if x['st'] == st])) if any(x['st'] == st for x in rows) else None) for st in r2.BINS})
def summ_pairs(P, a, b):
    out = {}
    for st in r2.BINS:
        q = [x for x in P if x['strength'] == st and x[a]['r'] is not None and x[b]['r'] is not None]
        if not q: out[st] = dict(n=0); continue
        ra = np.array([x[a]['r'] for x in q]); rb = np.array([x[b]['r'] for x in q])
        sa = np.array([x[a]['resp'] for x in q]); sb = np.array([x[b]['resp'] for x in q])
        out[st] = dict(n=len(q), **{f'{a}_mean_r': float(ra.mean()), f'{b}_mean_r': float(rb.mean()), f'{a}_missed': float((ra < .1).mean()), f'{b}_missed': float((rb < .1).mean()),
                                    f'{a}_nc': float((ra >= .8).mean()), f'{b}_nc': float((rb >= .8).mean()), 'mean_diff_r': float((ra - rb).mean()),
                                    f'{a}_resp': float(sa.mean()), f'{b}_resp': float(sb.mean())})
    return out
def evaluate(diag):
    D = f'{OUTB}/{diag}'; R = dict(diag=diag, DIAGNOSTIC_NOT_A_VERDICT=True, r2diag_md5=r2.md5f(os.path.abspath(__file__)), views={}, pairs=None)
    if diag.startswith('Db') or diag.startswith('Dshift'):
        refrun, rname = (R2BANK, 'R2bank_x1') if diag.startswith('Db') else (R2MEAN, 'R2mean')
        X = glob.glob(f'{D}/v00/r2/*_n16')[0]; R['views']['X'] = view_eval(X, 'X'); R['config'] = json.load(open(f'{D}/config.json'))
        same = all(r2.md5f(f'{wd}/truth.npy') == r2.md5f(f'{refrun}/{os.path.basename(wd)}/truth.npy') for wd in r2.wins(X))
        R['same_placements_as'] = rname if same else None
        if same:
            rx = {(r['win'], r['uid']): r for r in unit_rows(X)}; sub = os.path.dirname(X) + '/_ref_view'
            ref = {}
            for wd in r2.wins(X):
                o = U.score(U.Win(f'{refrun}/{os.path.basename(wd)}'), np.load(f'{refrun}/{os.path.basename(wd)}/{MAP}').astype(np.float32), -8, -8)
                if o is None: continue
                o = o[0.05]
                for u, tm, r in zip(o['uid'], o['tmed'], o['r']): ref[(os.path.basename(wd), int(u))] = dict(r=float(r))
            P = [dict(strength=rx[k]['st'], X=dict(r=rx[k]['r'], resp=np.nan), ref=dict(r=ref[k]['r'], resp=np.nan)) for k in rx if k in ref]   # resp n/a at unit level
            R[f'pairs_unit_level_vs_{rname}'] = summ_pairs(P, 'X', 'ref')
        json.dump(R, open(f'{D}/DIAG_EVAL.json', 'w'), indent=1, default=float); log(f'eval {diag} done'); return R
    views = [v for v in ('X', 'ref', 'ref_real') if os.path.isdir(f'{D}/{v}')]
    for v in views: R['views'][v] = view_eval(f'{D}/{v}', v)
    R.update(comp_pairs(D, diag, views)); json.dump(R, open(f'{D}/DIAG_EVAL.json', 'w'), indent=1, default=float); log(f'eval {diag} done'); return R
def summ_pairs_ink(P, a, b, nmin=50):
    out = {}
    for st in r2.BINS:
        q = [x for x in P if x['strength'] == st and a in x and b in x and x[a]['n_ink'] >= nmin and x[b]['n_ink'] >= nmin]
        if not q: out[st] = dict(n=0); continue
        ra = np.array([x[a]['r_ink'] for x in q]); rb = np.array([x[b]['r_ink'] for x in q]); sa = np.array([x[a]['resp_ink'] for x in q]); sb = np.array([x[b]['resp_ink'] for x in q])
        out[st] = dict(n=len(q), **{f'{a}_r_ink': float(ra.mean()), f'{b}_r_ink': float(rb.mean()), f'{a}_missed_ink': float((ra < .1).mean()), f'{b}_missed_ink': float((rb < .1).mean()),
                                    f'{a}_resp_ink': float(sa.mean()), f'{b}_resp_ink': float(sb.mean()), 'mean_diff_r_ink': float((ra - rb).mean()),
                                    'frac_X_ge_ref': float((ra >= rb).mean())})
    return out
def comp_pairs(D, diag, views):
    P = []
    for wd in r2.wins(f'{D}/X'):
        wn = os.path.basename(wd); j = json.load(open(f'{wd}/win.json')); comps = [c for c in j['components'] if c['placed']]
        if not comps: continue
        t = np.load(f'{WINROOT}/{wn[:-2]}/truth.npy'); ink = t >= 128; L, _ = ndi.label(ndi.binary_closing(ink, iterations=3) & ink)
        def sh(m, dy, dx): return np.roll(np.roll(m, dy, 0), dx, 1)
        def xmask(c):
            if 'rf' not in c: return sh(L == c['ci'], c['dy'], c['dx'])
            mk = rf_apply(np.load(f"{NPZ}/{c['name']}.npz")['mask'], *c['rf']); m = np.zeros_like(L, bool); m[c['Y']:c['Y'] + mk.shape[0], c['X']:c['X'] + mk.shape[1]] = mk; return m
        mx = [xmask(c) for c in comps]; mi = [L == c['ci'] for c in comps]
        res = {'X': comp_r(wd, mx)}
        for v in views[1:]: res[v] = comp_r(f'{D}/{v}/{wn}', mi)
        if diag == 'Da0': res['ref_real'] = comp_r(f'{OUTB}/Da/ref_real/{wn}', mi) if os.path.isdir(f'{OUTB}/Da/ref_real/{wn}') else None
        for i, c in enumerate(comps):
            P.append(dict(win=wn, name=c['name'], strength=c['strength'], tmed=c['tmed'], **{v: res[v][i] for v in res if res[v] is not None}))
    vs = views[1:] + (['ref_real'] if diag == 'Da0' else [])
    return dict(components=P, pairs={f'X_vs_{v}': summ_pairs(P, 'X', v) for v in vs}, pairs_ink={f'X_vs_{v}': summ_pairs_ink(P, 'X', v) for v in vs})
def evalpairs(diag):   # recompute the component pairs only (maps + truth; works after sv.npy deletion)
    D = f'{OUTB}/{diag}'; R = json.load(open(f'{D}/DIAG_EVAL.json')); views = [v for v in ('X', 'ref', 'ref_real') if os.path.isdir(f'{D}/{v}')]
    R.update(comp_pairs(D, diag, views)); json.dump(R, open(f'{D}/DIAG_EVAL.json', 'w'), indent=1, default=float); log(f'evalpairs {diag} done')
def real():
    p5, rows = r2.p5like(REAL); p6 = r2.p6like(REAL, f'{OUTB}/P6_real_train.json')
    sub = [os.path.basename(w) for w in windows()]
    R = dict(note='REAL D1 TRAIN windows, argus3 in-sample (report-only)', all62=dict(p5=p5, p6=p6.get('path_auc'), pc=p6.get('positive_control_ok')),
             subset31_p5={st: dict(n=len(q), missed=float(np.mean([x['r'] < .1 for x in q])), near_complete=float(np.mean([x['r'] >= .8 for x in q])))
                          for st in r2.BINS for q in [[x for x in rows if x['st'] == st and x['win'] in sub]] if q},
             frozen_dev_ref=dict(p5=r2.REF5, p6=r2.REF6))
    json.dump(R, open(f'{OUTB}/REAL_TRAIN.json', 'w'), indent=1, default=float); print(json.dumps(R, indent=1, default=float))

# ---------------------------------------------------------------- Dr / Da_al / Dr_al (the lead 23:2x): same matched spots as Da (read from Da/X win.json)
def bg_cbank(svf, ok):   # = cbank.py estimator: sigma-12 normalised convolution of ok px, blended into sigma-36 where the sigma-12 support < .05
    okf = ok.astype(np.float32); out = []
    for sig in (12.0, 36.0):
        wt = cv2.GaussianBlur(okf, (0, 0), sig); B = np.empty(svf.shape, np.float32)
        for l in range(svf.shape[0]): B[l] = cv2.GaussianBlur(svf[l] * okf, (0, 0), sig) / np.maximum(wt, 1e-3)
        out.append((B, wt))
    (B12, w12), (B36, _) = out; al = np.clip(w12 / .05, 0, 1)[None]; return al * B12 + (1 - al) * B36
def zshift(X, d, clamp=False):   # X'(l) = X(l - d), linear in l; 0 outside (clamp: edge values)
    L = X.shape[0]; z = np.arange(L) - d; z0 = np.floor(z).astype(int); f = (z - z0).astype(np.float32).reshape((L,) + (1,) * (X.ndim - 1))
    a = X[np.clip(z0, 0, L - 1)]; b = X[np.clip(z0 + 1, 0, L - 1)]; o = a * (1 - f) + b * f
    if not clamp: o[(z < 0) | (z > L - 1)] = 0
    return o
def align_delta(ps, pt):
    best = (-2.0, 0.0)
    for d in np.arange(-3, 3.001, .25):
        c = np.corrcoef(zshift(ps, d, clamp=True), pt)[0, 1]
        if np.isfinite(c) and c > best[0]: best = (float(c), float(d))
    return best[1], best[0]
def build_R(W, kinds):
    for wd in W:
        w = Win(wd); wn = w.wn; da = f'{OUTB}/Da'; J = json.load(open(f'{da}/X/{wn}_S/win.json')); recs = [c for c in J['components'] if c['placed']]
        cm = {c['name']: c for c in w.comps}; svf = w.sv.astype(np.float32); blank = (w.t <= 64) & ~w.near & w.pap
        Bs = bg_cbank(svf, blank); Rs = svf - Bs; H, Wd = w.t.shape; Fall = np.zeros((H, Wd), bool); geo = []
        for r in recs:
            c = cm[r['name']]; z = c['z']; wg = z['weight'].astype(np.float32); h, ww = wg.shape; Y, X = c['y0'] + r['dy'], c['x0'] + r['dx']
            Fall[Y:Y + h, X:X + ww] |= wg > 0; geo.append((c, z, wg, h, ww, Y, X))
        if geo:   # estimator check vs the bank's stored residual (float16)
            c, z, wg, h, ww, Y, X = geo[0]; err = float(np.abs(Rs[:, c['y0']:c['y0'] + h, c['x0']:c['x0'] + ww] * wg - z['R'].astype(np.float32)).max())
        else: err = None
        Bt = bg_cbank(svf, blank & ~Fall)   # target background with every planted footprint excluded
        blank24 = (w.t < 64) & (ndi.distance_transform_edt(~(w.t > 64)) >= 24) & w.pap
        for kind in kinds:
            out = svf.copy(); ex = []; drb_fail = set()
            for (c, z, wg, h, ww, Y, X) in geo:
                ys, xs = slice(c['y0'], c['y0'] + h), slice(c['x0'], c['x0'] + ww); yt, xt = slice(Y, Y + h), slice(X, X + ww); m = wg > 0
                d, cc = (0.0, None)
                if kind.endswith('_al'): d, cc = align_delta(Bs[:, ys, xs][:, m].mean(1), Bt[:, yt, xt][:, m].mean(1))
                donor = None
                if kind.startswith('Da'):
                    R = z['R'].astype(np.float32) * m[None]; out[:, yt, xt] += zshift(R, d) if d else R
                else:
                    if kind == 'Dr0': R = 0.0   # null: target texture swapped for the target low-pass only
                    elif kind == 'Drb':         # null: a residual cut (same shape / weight) from teacher-blank papyrus of the same window
                        rb = np.random.default_rng(zlib.crc32(f'Drb|{wn}|{c["name"]}'.encode()))
                        for _ in range(TRIES):
                            oy, ox = int(rb.integers(0, H - h + 1)), int(rb.integers(0, Wd - ww + 1))
                            if not (oy + h <= Y or Y + h <= oy or ox + ww <= X or X + ww <= ox): continue   # never the target spot itself
                            if blank24[oy:oy + h, ox:ox + ww][m].mean() >= .98 and w.pap[oy:oy + h, ox:ox + ww][m].mean() >= .98: donor = (oy, ox); break
                        if donor is None: drb_fail.add(c['name']); continue
                        R = Rs[:, donor[0]:donor[0] + h, donor[1]:donor[1] + ww]
                    else: R = Rs[:, ys, xs]; R = zshift(R, d) if d else R
                    out[:, yt, xt] = svf[:, yt, xt] + wg[None] * ((Bt[:, yt, xt] + R) - svf[:, yt, xt])
                ex.append(dict(name=c['name'], delta=d, corr=cc, donor=donor))
            ch = out != svf; rr = np.random.default_rng(zlib.crc32(f'{kind}-round|{wn}'.encode()))
            o = w.sv.copy(); o[ch] = np.clip(np.floor(out[ch] + rr.random(int(ch.sum()), dtype=np.float32)), 0, 255).astype(np.uint8)
            comps_k = [dict(c_, placed=False, why='Drb: no blank donor') if c_.get('name') in drb_fail else c_ for c_ in J['components']]
            e = dict(components=comps_k, align=ex, bank_R_check_maxabs=err)
            tX = np.load(f'{da}/X/{wn}_S/truth.npy'); tref = np.load(f'{da}/ref/{wn}_S/truth.npy')
            write_view(f'{OUTB}/{kind}/X', wn, w.j, tX, kind, sv=o, extra=e)
            write_view(f'{OUTB}/{kind}/ref', wn, w.j, tref, kind, sv_link=f'{OUTB}/{kind}/X/{wn}_S/sv.npy', map_link=f'{OUTB}/{kind}/X/{wn}_S/{MAP}', extra=e)
            write_view(f'{OUTB}/{kind}/ref_real', wn, w.j, tref, kind, sv_link=f'{wd}/sv.npy', map_link=realmap(wn), extra=e)
        log(f'{"+".join(kinds)} {wn} comps {len(geo)} bankR_check {err}')

# ---------------------------------------------------------------- DrRF (the checker 23:4x): Dr with the source residual AND its truth rotated 90 deg and / or flipped
RF_OPS = [(1, False), (2, False), (3, False), (0, True), (1, True), (2, True), (3, True)]   # rot90 k, then fliplr; identity excluded
def rf_apply(a, k, fl):   # (h, w) or (L, h, w); the layer axis is untouched
    ax = (0, 1) if a.ndim == 2 else (1, 2); a = np.rot90(a, k, axes=ax); return np.ascontiguousarray(a[..., ::-1] if fl else a)
def build_DrRF(W):
    for wd in W:
        w = Win(wd); wn = w.wn; J = json.load(open(f'{OUTB}/Da/X/{wn}_S/win.json')); cm = {c['name']: c for c in w.comps}
        svf = w.sv.astype(np.float32); blank = (w.t <= 64) & ~w.near & w.pap; Bs = bg_cbank(svf, blank); Rs = svf - Bs; H, Wd = w.t.shape
        used = np.zeros((H, Wd), bool); Fall = np.zeros((H, Wd), bool); tcopy = np.zeros((H, Wd), np.uint8); keep = np.zeros((H, Wd), bool); geo = []; comps = []
        for r in J['components']:
            if not r['placed']: comps.append(r); continue
            c = cm[r['name']]; z = c['z']; wg = z['weight'].astype(np.float32); h, ww = wg.shape; cy, cx = c['y0'] + r['dy'] + h / 2, c['x0'] + r['dx'] + ww / 2
            tv = np.where(ndi.binary_dilation(z['other'], iterations=3), 0, z['tv']).astype(np.uint8)
            rs = np.random.default_rng(zlib.crc32(f'DrRF|{wn}|{c["name"]}'.encode())); got = None
            for oi in rs.permutation(len(RF_OPS)):
                k, fl = RF_OPS[oi]; wr = rf_apply(wg, k, fl); h2, w2 = wr.shape; Y, X = int(round(cy - h2 / 2)), int(round(cx - w2 / 2)); m = wr > 0
                if Y < MARGIN or X < MARGIN or Y + h2 > H - MARGIN or X + w2 > Wd - MARGIN: continue
                if w.allow[Y:Y + h2, X:X + w2][m].mean() >= MINALLOW and not used[Y:Y + h2, X:X + w2][m].any(): got = (k, fl, Y, X, wr); break
            if got is None: comps.append(dict(r, placed=False, why='DrRF: no rotated / flipped fit at the Da spot')); continue
            k, fl, Y, X, wr = got; h2, w2 = wr.shape; m = wr > 0
            used[Y:Y + h2, X:X + w2] |= ndi.binary_dilation(m, iterations=8); Fall[Y:Y + h2, X:X + w2] |= m
            tr = tcopy[Y:Y + h2, X:X + w2]; np.maximum(tr, np.where(m, rf_apply(tv, k, fl), 0).astype(np.uint8), out=tr); keep |= w.own(c['ci'])
            geo.append((c, wr, k, fl, Y, X)); comps.append(dict(r, rf=[int(k), bool(fl)], Y=Y, X=X))
        Bt = bg_cbank(svf, blank & ~Fall); out = svf.copy()
        for (c, wr, k, fl, Y, X) in geo:
            h, ww = c['z']['weight'].shape; R = rf_apply(Rs[:, c['y0']:c['y0'] + h, c['x0']:c['x0'] + ww], k, fl); h2, w2 = wr.shape; yt, xt = slice(Y, Y + h2), slice(X, X + w2)
            out[:, yt, xt] = svf[:, yt, xt] + wr[None] * ((Bt[:, yt, xt] + R) - svf[:, yt, xt])
        ch = out != svf; rr = np.random.default_rng(zlib.crc32(f'DrRF-round|{wn}'.encode()))
        o = w.sv.copy(); o[ch] = np.clip(np.floor(out[ch] + rr.random(int(ch.sum()), dtype=np.float32)), 0, 255).astype(np.uint8)
        tX = np.where(w.t >= 64, NEUTRAL, 0).astype(np.uint8); P = (tcopy > 0) & (w.t < 64); tX[P] = tcopy[P]; r2.check_truth(w.t, tX, w.pap, [Fall], [True])
        tref = neutral_except(w.t, keep); tref[Fall & (tcopy >= 64)] = NEUTRAL; e = dict(components=comps)
        write_view(f'{OUTB}/DrRF/X', wn, w.j, tX, 'DrRF', sv=o, extra=e)
        write_view(f'{OUTB}/DrRF/ref', wn, w.j, tref, 'DrRF', sv_link=f'{OUTB}/DrRF/X/{wn}_S/sv.npy', map_link=f'{OUTB}/DrRF/X/{wn}_S/{MAP}', extra=e)
        write_view(f'{OUTB}/DrRF/ref_real', wn, w.j, tref, 'DrRF', sv_link=f'{wd}/sv.npy', map_link=realmap(wn), extra=e)
        log(f'DrRF {wn} placed {len(geo)} of {sum(r["placed"] for r in J["components"])}')

def boot(nb=2000):
    """Segment-block bootstrap (paired, per bin) of component-level r_ink (n_ink >= 50) differences, per window set / tier; plus per-arm levels."""
    def load(dg): return {c['name']: c for c in json.load(open(f'{OUTB}/{dg}/DIAG_EVAL.json'))['components']}
    C = {dg: load(dg) for dg in ('Dr', 'Dr0', 'Drb', 'Da', 'Da0', 'De', 'DrRF') if os.path.exists(f'{OUTB}/{dg}/DIAG_EVAL.json')}
    def ok(x, v): return v in x and x[v]['n_ink'] >= 50
    tests = [('in place - Da0', 'Da0', 'ref_real', 'Da0', 'X'), ('Dr - Dr0', 'Dr', 'X', 'Dr0', 'X'), ('Dr - Drb', 'Dr', 'X', 'Drb', 'X'), ('Dr - in place', 'Dr', 'X', 'Dr', 'ref_real'),
             ('DrRF - Dr', 'DrRF', 'X', 'Dr', 'X'), ('DrRF - in place', 'DrRF', 'X', 'DrRF', 'ref_real'),
             ('Dr0 - in place', 'Dr0', 'X', 'Dr0', 'ref_real'), ('Drb - in place', 'Drb', 'X', 'Drb', 'ref_real'),
             ('Da - in place', 'Da', 'X', 'Da', 'ref_real'), ('De - in place', 'De', 'X', 'De', 'ref_real')]
    levels = [('in place', 'Dr', 'ref_real'), ('Da0', 'Da0', 'X'), ('Da', 'Da', 'X'), ('De', 'De', 'X'), ('Dr', 'Dr', 'X'), ('Dr0', 'Dr0', 'X'), ('Drb', 'Drb', 'X'), ('DrRF', 'DrRF', 'X')]
    ALL = {}
    for tname, tw in tiers().items():
        out = dict(levels={}, tests={})
        for nm, a, v in levels:
            if a not in C: continue
            out['levels'][nm] = {st: (lambda q: dict(n=len(q), mean_r_ink=float(np.mean(q)) if q else None))([C[a][n][v]['r_ink'] for n in C[a] if n.rsplit('_c', 1)[0] in tw and C[a][n]['strength'] == st and ok(C[a][n], v)]) for st in r2.BINS}
        for nm, a, va, b, vb in tests:
            if a not in C or b not in C: continue
            out['tests'][nm] = {}
            for st in r2.BINS:
                q = [(n.split('_')[2], C[a][n][va]['r_ink'] - C[b][n][vb]['r_ink']) for n in C[a] if n.rsplit('_c', 1)[0] in tw and n in C[b] and C[a][n]['strength'] == st and ok(C[a][n], va) and ok(C[b][n], vb)]
                if not q: out['tests'][nm][st] = dict(n=0); continue
                segs = sorted({g for g, _ in q}); by = {g: [d for g_, d in q if g_ == g] for g in segs}; rs = np.random.default_rng(0)
                bs = [np.mean([d for g in rs.choice(segs, len(segs)) for d in by[g]]) for _ in range(nb)]
                out['tests'][nm][st] = dict(n=len(q), n_segs=len(segs), mean=float(np.mean([d for _, d in q])), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
        ALL[tname] = out
    if WINLIST: ALL['oos_list'] = dict(path=WINLIST, md5=r2.md5f(WINLIST))
    json.dump(ALL, open(f'{OUTB}/BOOT_PAIRED{"_OOS" if WINLIST else ""}.json', 'w'), indent=1); print(json.dumps(ALL, indent=1))

def summary():
    """ONE side-by-side table (report-only): per bin missed / near-complete (P5, 5 % FPR) and P6 path AUC d1 / d2, n units."""
    rows = []
    def f(x): return '  -  ' if x is None else f'{x:.2f}'
    def add(name, p5, p6, pc=None, note=''):
        p6 = p6 or {}; cells = []
        for st in r2.BINS:
            a = (p5 or {}).get(st) or {}; q = p6.get(st) or {}
            d1 = q.get('d1'); d2 = q.get('d2'); d1 = d1[0] if isinstance(d1, list) else d1; d2 = d2[0] if isinstance(d2, list) else d2
            cells.append(f"{a.get('n', a.get('n_units', '-')):>4} {f(a.get('missed'))} {f(a.get('near_complete'))} {f(d1)} {f(d2)}")
        rows.append(f'{name:<22}| ' + ' | '.join(cells) + f' | PC {pc} {note}')
    add('DEV frozen ref', r2.REF5, {st: {k: [v] for k, v in r2.REF6[st].items()} for st in r2.BINS}, True)
    if os.path.exists(f'{OUTB}/REAL_TRAIN.json'):
        RT = json.load(open(f'{OUTB}/REAL_TRAIN.json')); add('real TRAIN 62 (in-sample)', RT['all62']['p5'], RT['all62']['p6'], RT['all62']['pc'])
        add('real TRAIN 31 subset', RT['subset31_p5'], None, None, '(P5 only)')
    for nm, d in (('R1 bank (62w)', '03ca5de4812c3d3bb90ba2c22b08bc13_n16'), ('R1 proj (62w)', '520139fa155a9d9d770fcf2959ad6481_n16'), ('R1 mean (62w)', 'd103767c71f1de34497bb92a8fba7244_n16')):
        fp = f'{r2.BASE}/v00/r2/{d}/R2_RESULT.json'
        if os.path.exists(fp): R = json.load(open(fp)); add(nm, R['synth']['p5'], R['synth']['p6'], R['synth'].get('p6_positive_control_ok'))
    order = ['Da', 'Da0', 'De', 'Dd', 'Dr', 'Dr0', 'Drb', 'DrRF', 'Da_al', 'Dr_al', 'Db_x2', 'Db_x4'] + [f'Dshift_{t}' for t in SHIFT]
    for dg in order:
        fp = f'{OUTB}/{dg}/DIAG_EVAL.json'
        if not os.path.exists(fp): rows.append(f'{dg:<22}| (not evaluated)'); continue
        R = json.load(open(fp))
        for v, V in R['views'].items():
            if V: add(f'{dg} {v}' if v != 'X' else dg, V['p5'], V['p6'], V['p6_pc'])
    hdr = f"{'':<22}| " + ' | '.join(f'{st:<6} n  miss  nc   d1   d2 ' for st in r2.BINS)
    txt = '\n'.join([hdr] + rows); open(f'{OUTB}/SUMMARY_TABLE.txt', 'w').write(txt + '\n'); print(txt)
    pr = {}
    for dg in order:
        fp = f'{OUTB}/{dg}/DIAG_EVAL.json'
        if not os.path.exists(fp): continue
        R = json.load(open(fp)); pr[dg] = dict(pairs=R.get('pairs'), pairs_ink=R.get('pairs_ink')) if R.get('pairs') else R.get('pairs_unit_level_vs_R2bank_x1') or R.get('pairs_unit_level_vs_R2mean')
    json.dump(pr, open(f'{OUTB}/SUMMARY_PAIRS.json', 'w'), indent=1, default=float)

if __name__ == '__main__':
    cmd = sys.argv[1]; os.makedirs(OUTB, exist_ok=True)
    if cmd == 'build':
        W = windows(); need = len(W) * 0.032; fg = r2.free_gb(r2.BASE); assert fg - need >= 100, f'T9 floor: {fg:.0f} GB free'
        t0 = time.time()
        if sys.argv[2] in ('Da', 'De', 'Dd', 'DrRF'): {'Da': build_Da, 'De': build_De, 'Dd': build_Dd, 'DrRF': build_DrRF}[sys.argv[2]](W)
        else: build_R(W, sys.argv[2].split('+')); log(f'build {sys.argv[2]} {time.time() - t0:.0f}s')
    elif cmd == 'buildb': buildb(float(sys.argv[2]))
    elif cmd == 'buildshift': buildshift(sys.argv[2])
    elif cmd == 'eval': R = evaluate(sys.argv[2]); print(json.dumps({k: v for k, v in R.items() if k != 'components'}, indent=1, default=float))
    elif cmd == 'real': real()
    elif cmd == 'summary': summary()
    elif cmd == 'boot': boot()
    elif cmd == 'evalpairs': evalpairs(sys.argv[2])
