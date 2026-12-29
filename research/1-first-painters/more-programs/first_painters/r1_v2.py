"""the painter lab QC gate R1 v2 (PF0LITE_D D3 rule UNCHANGED; v2 = background-matched partners + --pc-only judge calibration). Eye-free.
Frozen R1 v1 (code/r1.py 191364e4) stays for the record. v2 changes ONLY how the negative partners are chosen (round 1 showed PC anti-learning:
blank crops drawn >= 24 px from text were ~4.6 SV units brighter than real-ink crops, as large as the faint-ink effect).
Rule (frozen, unchanged): small CNN, REAL inked crops (1) vs SYNTHETIC inked crops (0) at matched strength + matched background statistics;
  
  PC AUC >= .85 in a bin, else UNREADABLE); per bin R1 AUC <= .60 PASS, .60-.70 ITERATE, > .70 FAIL; R1 passes only if faint AND mid PASS.
Crops (as v1): 28 x 64 x 64 uint8 SV / 255, no per-crop normalisation; real units = READERWORK8 unitscore units (>= 150 ink px, >= 20 ridge px),
  bin = teacher median (P5 cuts 208 / 226); up to 3 crops per unit (rounded ridge centroid, then farthest-point ridge px >= 32 px apart);
  other ink (teacher >= 128 not of this unit, + all other planted ink) <= 5 % per crop; --real-index keeps a real unit only if its ridge
  centroid lies in a listed component's ink (same window).
BACKGROUND STATISTIC b (v2): b(crop) = mean SV intensity over public layers 6..21 (sv[6:22], the papyrus band used by the generator's spread)
  of the crop's NON-INK px: window teacher t < 64. For a synthetic crop: computed on the background volume BEFORE planting, over px with
  window t < 64 AND planted teacher < 64 (the planted unit's footprint is excluded exactly as a real unit's ink is).
MATCHING (v2), per real crop, SAME window:
  - blank partner: candidate centres with EDT to t > 64 >= 16 px, crop >= 90 % teacher-blank papyrus (t <= 64, >= 8 px from t >= 64, pap),
    no t >= 64 px in the crop's central 32 x 32, other-ink fraction within +-.05 of the real crop's; the candidate with minimal
    |b_blank - b_real| is taken, required <= 2.0; candidates within 32 px (both axes) of a taken blank are then removed (no near-duplicates).
  - synthetic partner (full mode): gen.plant() with gen.public_variant(shipping config) (strength_mix={bin: 1}, n set by R1) into the SAME
    window's teacher-blank papyrus, seeded rounds (<= SYN_ROUNDS); scorer units recomputed on the planted teacher field; crops by the same
    rule; a synthetic crop is kept only as the partner of an unmatched real crop of the same window and recomputed bin with
    |b_synth - b_real| <= 2.0 (minimal difference taken). Bank components: same fold's segments, never the target window.
  - a real crop without a blank partner (or, in full mode, without a synthetic partner) is DROPPED on all sides (counts reported).
  - reported per bin and side: n, mean b, max |b_partner - b_real|, plus the v1 audit stats.
--pc-only: real + blank crops only; the generator module is NEVER imported (asserted); outputs PC per bin with CI (judge calibration).

  rot90 / flip aug, per-bin class-balance weights, seed 0, CPU 6 threads, deterministic). Report-only: per-fold AUCs, segment-block bootstrap
  95 % CI (1000), max(AUC, 1 - AUC), --attrib factor attribution (never decides a verdict).
Safety: md5(LIST_b0c.json) asserted; no reserved / DEV segment in any window, bank or index item; windows role D1 / SPLIT TRAIN.
--dry: <= 4 windows, 2 epochs, output DRY / NOT A RESULT.

       [--real-index INDEX.json] [--dry] [--attrib]
Determinism: same inputs + tag = byte-identical OUT.json (timings go to OUT.timing.json)."""
import os, sys
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '6'
sys.dont_write_bytecode = True   # never write __pycache__ into READERWORK8's (read-only) folder
import argparse, ast, glob, hashlib, importlib.util, json, math, random, re, time, zlib
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
import torch

R1_VERSION = 'v2'
READERWORK_DS = 'LABS/READERWORK/ds'
LIST_f10 = '1da6cdbcf57055debbbb2dcf4c488542'
BINS = ('faint', 'mid', 'strong')
C = 32                                  # crop half-size -> 64 x 64
OTHER_MAX, BLANK_MIN, BLANK_EDT, CORE = .05, .90, 16, 16   # CORE: half-size of the ink-free central square (32 x 32)
B_LAYERS, B_TOL, OTHER_TOL, BLANK_SEP = (6, 22), 2.0, .05, 32
EPOCHS, DRY_EPOCHS, BATCH, LR, SEED, THREADS = 40, 2, 64, 1e-3, 0, 6
N_BOOT = 1000
PC_MIN, PASS_MAX, ITER_MAX = .85, .60, .70     # FROZEN (PF0LITE_D D3)
SYN_ROUNDS, SYN_NMAX = 12, 8                    # synthetic partner search: plant rounds per window, max units per plant call
KMAX, MIN_SEP = 3, 32                           # up to 3 crops per unit: ridge centroid, then farthest-point ridge px >= 32 px apart
T0 = time.time(); TIM = {}

def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def md5s(s): return hashlib.md5(s.encode()).hexdigest()
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def tick(k, t0): TIM[k] = TIM.get(k, 0.) + time.time() - t0

ap = argparse.ArgumentParser()
for a in ('--d1root', '--split-tag', '--out'): ap.add_argument(a, required=True)
for a in ('--bank', '--sig', '--config', '--gen', '--windows'): ap.add_argument(a)
ap.add_argument('--pc-only', action='store_true', help='real + blank only (judge calibration); the generator is never imported')
ap.add_argument('--dry', action='store_true')
ap.add_argument('--real-index', help='bank INDEX.json: keep a REAL unit only if its ridge centroid lies in the ink mask of a listed component of its window')
ap.add_argument('--attrib', action='store_true', help='REPORT-ONLY factor attribution of the R1 model (never decides a verdict)')
A = ap.parse_args()
FULL = not A.pc_only
if FULL: assert A.bank and A.sig and A.config and A.gen, 'full mode needs --bank --sig --config --gen'
else: assert not (A.gen or A.config or A.attrib), '--pc-only takes no --gen / --config / --attrib'
torch.set_num_threads(THREADS); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)

# ---------------- safety: reserve, DEV, split ----------------
# ---------------- safety: reserve, DEV, split ----------------
rb = open(f'{READERWORK_DS}/LIST_b0c.json', 'rb').read()
assert hashlib.md5(rb).hexdigest() == LIST_f10, 'LIST_b0c md5 mismatch'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; assert len(RES) == 15
_src = open(f'{READERWORK_DS}/d1_fetch.py').read(); _m = re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', _src, re.S)
DEVSEGS = set(ast.literal_eval(_m.group(1))); assert len(DEVSEGS) == 10, 'DEVSEGS parse'
SPL = {s['seg']: s['split'] for s in json.load(open(f'{READERWORK_DS}/SPLIT.json'))['segments']}
CUTS = json.load(open(f'{READERWORK_DS}/P5_RESULT.json'))['stratum_cuts_teacher']; assert list(CUTS) == [208.0, 226.0], CUTS
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
U = load_mod('r1_unitscore', f'{READERWORK_DS}/unitscore.py')
gen = load_mod('r1_gen', os.path.abspath(A.gen)) if FULL else None

# ---------------- windows ----------------
ALLW = {os.path.basename(d): d for d in sorted(glob.glob(f'{A.d1root}/a8_*')) if os.path.exists(f'{d}/win.json')}
if A.windows:
    names = [os.path.basename(l.strip().rstrip('/')) for l in open(A.windows) if l.strip() and not l.startswith('#')]
    assert names and len(set(names)) == len(names), 'window list empty / duplicated'
    for n in names: assert n in ALLW, f'window {n} not in d1root'
else:
    names = sorted(ALLW)
    if A.dry:   # 4 windows of 4 distinct segments (2 per fold)
        seen, pick = set(), []
        for n in names:
            sg = json.load(open(f'{ALLW[n]}/win.json'))['seg']
            if sg not in seen: seen.add(sg); pick.append(n)
        names = pick[::max(1, len(pick) // 4)][:4]
names = sorted(names)
if A.dry: assert len(names) <= 4, '--dry uses <= 4 windows'
WJ = {}
for n in names:
    wd = ALLW[n]; j = json.load(open(f'{wd}/win.json')); rp = os.path.realpath(wd)
    assert j['role'] == 'D1' and SPL.get(j['seg']) == 'TRAIN', f'not a D1 TRAIN window: {n}'
    assert j['seg'] not in RES, f'REFUSED: reserved segment {j["seg"]} ({n})'
    assert j['seg'] not in DEVSEGS, f'REFUSED: DEV segment {j["seg"]} ({n})'
    assert not any(x in rp for x in ('LIST_9f7', 'LIST_ec5', 'LIST_153', 'devdata')) and not any(x in n for x in ('0841', '0211', 'TEST')), rp
    WJ[n] = j
SEGS = sorted({j['seg'] for j in WJ.values()}); _s = list(SEGS); random.Random(f'READERWORK8-R1|{A.split_tag}').shuffle(_s)
FOLD = {s: i % 2 for i, s in enumerate(_s)}; WF = {n: FOLD[WJ[n]['seg']] for n in names}
assert len({FOLD[s] for s in SEGS}) == 2, 'need segments in both folds'

# ---------------- config / signature / bank (full mode only) ----------------
if FULL:
    SHIP = json.load(open(A.config))                       # the 0211 SHIPPING config (QC record key = gen.cfg_md5(SHIP))
    cfg = gen.public_variant(SHIP)                          # the same ink config on public TRAIN SV (only target geometry changes)
    sig = json.load(open(A.sig)); sig_real = all(k in sig for k in ('centerline', 'pca'))
    if cfg['mode'] in ('proj', 'mean') or not A.dry: assert sig_real, 'a real D1_SIGNATURE.json is required (a stub is allowed only for --dry with mode bank)'
    if cfg['mode'] == 'mean': assert 'D_mean' in sig
    BANK_INDEX = f'{A.bank}/INDEX.json'; BANK_INDEX_MD5 = md5f(BANK_INDEX); _BI = json.load(open(BANK_INDEX)); _I = _BI['items']; assert _I, 'empty bank'
    BANK_NPZ = _BI.get('npz_dir') or A.bank
    BANK_NAMES = sorted(it['name'] for it in _I); assert len(set(BANK_NAMES)) == len(BANK_NAMES)
    BWIN = {it['name']: it['win'] for it in _I}
    for it in _I:
        assert it['seg'] not in RES, f'REFUSED: reserved segment in the bank: {it["name"]}'
        assert it['seg'] not in DEVSEGS, f'REFUSED: DEV segment in the bank: {it["name"]}'
        assert it['name'].startswith(it['win'] + '_') and os.path.exists(f'{BANK_NPZ}/{it["name"]}.npz'), it['name']
    FSEGS = {f: {s for s in SEGS if FOLD[s] == f} for f in (0, 1)}
    BANKS, CACHE = {}, {}
    def wbank(f, n):
        """gen.Bank of fold f's segments, never window n (the planting target); loads cached (copies returned)."""
        if (f, n) in BANKS: return BANKS[(f, n)]
        bk = gen.Bank(A.bank, segments=FSEGS[f], exclude=RES, exclude_wins={n})
        for it in bk.items: assert it['seg'] in FSEGS[f] and it['seg'] not in RES and it['seg'] not in DEVSEGS and it['win'] != n, it
        base = bk.load
        def load(i, bk=bk, base=base):
            nm = bk.items[i]['name']
            if nm not in CACHE: CACHE[nm] = base(i)
            return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in CACHE[nm].items()}
        bk.load = load; BANKS[(f, n)] = bk; return bk
else:
    cfg, SHIP, sig, sig_real = None, None, None, None

# ---------------- optional REAL-unit filter (--real-index): real units only where a listed component's ink is ----------------
REALIDX = None
if A.real_index:
    _RX = json.load(open(A.real_index)); REALIDX_MD5 = md5f(A.real_index); RX_NPZ = _RX.get('npz_dir') or A.bank; assert RX_NPZ, '--real-index needs npz_dir (or --bank)'
    REALIDX = {}
    for it in _RX['items']:
        assert it['seg'] not in RES and it['seg'] not in DEVSEGS, f'REFUSED: reserved / DEV segment in --real-index: {it["name"]}'
        if it['win'] in WJ: REALIDX.setdefault(it['win'], []).append(it)
def near_mask(n, H, W):
    """Union of the ink masks of the --real-index components of window n, in the window frame."""
    m = np.zeros((H, W), bool)
    for it in REALIDX.get(n, []):
        with np.load(f'{RX_NPZ}/{it["name"]}.npz', allow_pickle=False) as z:
            mk = z['mask']; y0, x0 = int(z['y0']), int(z['x0']); assert str(z['win']) == n
        m[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]] |= mk[:H - y0, :W - x0]
    return m

# ---------------- crops ----------------
def integral(m): ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1)); ii[1:, 1:] = m.cumsum(0).cumsum(1); return ii
def boxmean(ii, cy, cx):   # mean over [cy-C, cy+C) x [cx-C, cx+C), vectorised
    return (ii[cy + C, cx + C] - ii[cy - C, cx + C] - ii[cy + C, cx - C] + ii[cy - C, cx - C]) / (4 * C * C)
def inb(cy, cx, H, W): return C <= cy <= H - C and C <= cx <= W - C
def sl(cy, cx): return (slice(cy - C, cy + C), slice(cx - C, cx + C))
def stats(c, own, other, papc, tmed):
    """c (28,64,64) uint8; own (64,64) bool or None."""
    if own is None: bg, oi = c.mean(), float('nan')
    else:
        dil = ndi.binary_dilation(own, iterations=12); bg = c[:, ~dil].mean() if (~dil).any() else float('nan'); oi = c[:, own].mean()
    return dict(int=float(c.mean()), bg_int=float(bg), own_int=float(oi), other=float(other), pap=float(papc), tmed=float(tmed))

def unit_table(t, pap):
    """Scorer units (READERWORK8 unitscore.Win.units, M = papyrus) of a teacher field t: compact label map + kept units (>= 150 ink px, >= 20 ridge px)
    with the ROUNDED RIDGE CENTROID and the teacher median. Used identically for real ink (window teacher) and planted ink (planted teacher)."""
    H, W = t.shape; w = U.Win.__new__(U.Win); w.t = t; w.M0 = pap
    ink, lab, ridge, unit, ids, nink = w.units(pap)
    lab2 = np.zeros((H, W), np.int32); _, inv = np.unique(unit[ink], return_inverse=True); lab2[ink] = inv + 1
    K = len(ids); nr = np.bincount(lab2[ridge], minlength=K + 1)[1:]
    ry, rx = np.nonzero(ridge); rl = lab2[ry, rx]
    sy = np.bincount(rl, weights=ry, minlength=K + 1)[1:]; sx = np.bincount(rl, weights=rx, minlength=K + 1)[1:]
    uv = lab2[ink]; tv = t[ink]; o = np.argsort(uv, kind='stable'); us, st = np.unique(uv[o], return_index=True)
    tm = np.zeros(K)
    if len(us): tm[us - 1] = [np.median(a) for a in np.split(tv[o], st[1:])]
    o2 = np.argsort(rl, kind='stable'); rls = rl[o2]; b0 = np.searchsorted(rls, np.arange(1, K + 2))
    units = [dict(k=k + 1, cy=int(round(sy[k] / nr[k])), cx=int(round(sx[k] / nr[k])), tmed=float(tm[k]),
                  ry=ry[o2][b0[k]:b0[k + 1]], rx=rx[o2][b0[k]:b0[k + 1]])
             for k in range(K) if ids[k] > 0 and nink[k] >= 150 and nr[k] >= 20]
    return lab2, units
def centres(u):
    """Up to KMAX crop centres: the rounded ridge centroid, then farthest-point-sampled ridge px, each >= MIN_SEP px from all chosen."""
    cs = [(u['cy'], u['cx'])]; ry, rx = u['ry'].astype(float), u['rx'].astype(float); d = np.hypot(ry - u['cy'], rx - u['cx'])
    while len(cs) < KMAX and len(d):
        i = int(np.argmax(d))
        if d[i] < MIN_SEP: break
        cs.append((int(u['ry'][i]), int(u['rx'][i]))); d = np.minimum(d, np.hypot(ry - ry[i], rx - rx[i]))
    return cs
def unit_crops(vol, lab2, u, ink_all, pap, H, W, rej):
    """The SAME rule for real and synthetic units: crops at centres(u), in bounds, OTHER ink (ink_all minus this unit) <= 5 % per crop."""
    out = []
    for ci, (cy, cx) in enumerate(centres(u)):
        if not inb(cy, cx, H, W): rej['border'] += 1; continue
        s = sl(cy, cx); own = lab2[s] == u['k']; other = (ink_all[s] & ~own).mean()
        if other > OTHER_MAX: rej['other'] += 1; continue
        c = vol[:, s[0], s[1]].copy(); out.append((ci, c, stats(c, own, other, pap[s].mean(), u['tmed'])))
    return out
def boxsum(ii, cy, cx, h):
    return ii[cy + h, cx + h] - ii[cy - h, cx + h] - ii[cy + h, cx - h] + ii[cy - h, cx - h]
def b_of(c, nonink):
    """Background statistic b: mean SV over layers 6..21 of the crop's non-ink px (nonink (64, 64) bool). NaN if none."""
    return float(c[B_LAYERS[0]:B_LAYERS[1]][:, nonink].mean()) if nonink.any() else float('nan')

class Prep:
    """Per-window structures, computed ONCE (EDTs, allow mask, units, b-integrals, blank candidates)."""
    def __init__(self, n, sv):
        t0 = time.time(); wd = ALLW[n]; self.n = n; self.seg = WJ[n]['seg']; self.fold = WF[n]
        t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = t.shape; assert pap.shape == (H, W)
        self.H, self.W, self.t, self.pap = H, W, t, pap
        near = ndi.distance_transform_edt(~(t >= 64)) < 8; self.ink128 = t >= 128; self.nonink = t < 64
        self.allow = (t <= 64) & ~near & pap      # teacher-blank papyrus (planting allow mask; blank-crop fraction)
        self.lab2, self.units = unit_table(t, pap); self.n_units_all = len(self.units)
        self.rx_counts = None
        if REALIDX is not None:   # keep a real unit only if its rounded ridge centroid lies in a listed component's ink (same window)
            nm = near_mask(n, H, W); keep = [u for u in self.units if nm[u['cy'], u['cx']]]
            self.rx_counts = {b: dict(before=int(sum(strat(u['tmed']) == b for u in self.units)), after=int(sum(strat(u['tmed']) == b for u in keep)),
                                      after_if_ridge_majority=int(sum(bool(strat(u['tmed']) == b and nm[u['ry'], u['rx']].mean() >= .5) for u in self.units)))
                              for b in BINS}
            self.units = keep
        # blank candidates with their b (integral images; computed once per window)
        m6 = sv[B_LAYERS[0]:B_LAYERS[1]].astype(np.float64).mean(0)
        iiS, iiN = integral(m6 * self.nonink), integral(self.nonink); ii_b, ii_o, ii_64 = integral(self.allow), integral(self.ink128), integral(t >= 64)
        far = ndi.distance_transform_edt(~(t > 64)) >= BLANK_EDT; far[:C] = far[H - C + 1:] = far[:, :C] = far[:, W - C + 1:] = False
        cy, cx = np.nonzero(far)
        ok = (boxmean(ii_b, cy, cx) >= BLANK_MIN) & (boxsum(ii_64, cy, cx, CORE) == 0) & (boxsum(iiN, cy, cx, C) > 0)
        cy, cx = cy[ok], cx[ok]
        self.bc = np.stack([cy, cx], 1); self.bb = boxsum(iiS, cy, cx, C) / boxsum(iiN, cy, cx, C); self.bo = boxmean(ii_o, cy, cx)
        self.bavail = np.ones(len(cy), bool)
        tick('prep', t0)
    def real_crops(self, sv):
        out, rej = [], dict(border=0, other=0, units_with_crops=0)
        for u in self.units:
            cr = unit_crops(sv, self.lab2, u, self.ink128, self.pap, self.H, self.W, rej); rej['units_with_crops'] += bool(cr)
            for ci, c, stt in cr:
                s = sl(*centres(u)[ci])
                out.append(dict(x=c, kind='real', st=strat(u['tmed']), seg=self.seg, win=self.n, fold=self.fold, uid=f"{self.n}|real|{u['k']}", ci=ci,
                                b=b_of(c, self.nonink[s]), **stt))
        return out
    def blank_partner(self, sv, r):
        """The available candidate with minimal |b - b_real| (<= B_TOL) and other-ink within +-OTHER_TOL; None if none."""
        if not np.isfinite(r['b']): return None
        db = np.abs(self.bb - r['b']); ok = self.bavail & (db <= B_TOL) & (np.abs(self.bo - r['other']) <= OTHER_TOL)
        if not ok.any(): return None
        i = int(np.flatnonzero(ok)[np.argmin(db[ok])]); cy, cx = (int(v) for v in self.bc[i])
        self.bavail &= ~((np.abs(self.bc[:, 0] - cy) < BLANK_SEP) & (np.abs(self.bc[:, 1] - cx) < BLANK_SEP))
        s = sl(cy, cx); c = sv[:, s[0], s[1]].copy()
        d = dict(x=c, kind='blank', st=r['st'], seg=self.seg, win=self.n, fold=self.fold, uid=f'{self.n}|blank|{cy}|{cx}', ci=0,
                 b=b_of(c, self.nonink[s]), **stats(c, None, self.ink128[s].mean(), self.pap[s].mean(), float(np.median(self.t[s]))))
        assert abs(d['b'] - float(self.bb[i])) < 1e-3 and abs(d['b'] - r['b']) <= B_TOL + 1e-6, (d['b'], self.bb[i], r['b'])
        return d
    def synth_partners(self, sv, reals):
        """Fill reals[i]['_syn'] (same window, same recomputed bin, |db| <= B_TOL) by seeded planting rounds; full mode only."""
        bk = wbank(self.fold, self.n)
        for rd in range(SYN_ROUNDS):
            for st0 in BINS:
                open_ = [r for r in reals if r['st'] == st0 and '_syn' not in r]
                if not open_ or not bk.by[st0]: continue
                q = min(SYN_NMAX, len({r['uid'] for r in open_}))
                t0 = time.time(); outv, truth, units, masks = gen.plant(sv, self.allow, bk, dict(cfg, strength_mix={st0: 1.0}), rng_for('synth', self.n, st0, rd), sig, n=int(q)); tick('plant', t0)
                assert len(units) == len(masks); HARV['calls'] += 1
                if not units: continue
                for u in units: assert BWIN[u['src']] != self.n and FOLD.get(u['seg']) == self.fold and u['seg'] not in RES and u['seg'] not in DEVSEGS, u
                mlab = np.zeros((self.H, self.W), np.int32)
                for i, m in enumerate(masks): mlab[m] = i + 1
                tp = truth.astype(np.float32); lab2, pu = unit_table(tp, self.pap); ink_p = tp >= 128; ink_all = self.ink128 | ink_p
                HARV['planted'] += len(units); HARV['units'] += len(pu)
                for v in pu:
                    st = strat(v['tmed']); HARV[f'unit_bin_{st}'] += 1
                    cand = [r for r in reals if r['st'] == st and '_syn' not in r]
                    if not cand: HARV['bin_not_needed'] += 1; continue
                    cr = unit_crops(outv, lab2, v, ink_all, self.pap, self.H, self.W, HARV)
                    cc = np.bincount(mlab[lab2 == v['k']], minlength=len(masks) + 1)[1:]; src = units[int(np.argmax(cc))] if cc.any() else None
                    for ci, c, stt in cr:
                        s = sl(*centres(v)[ci]); bpre = b_of(sv[:, s[0], s[1]], self.nonink[s] & (tp[s] < 64))
                        cand = [r for r in reals if r['st'] == st and '_syn' not in r and np.isfinite(bpre) and abs(r['b'] - bpre) <= B_TOL]
                        if not cand: HARV['crop_no_b_match'] += 1; continue
                        r = min(cand, key=lambda r: (abs(r['b'] - bpre), r['_i'])); HARV['crop_matched'] += 1
                        r['_syn'] = dict(x=c, kind='synth', st=st, seg=self.seg, win=self.n, fold=self.fold, uid=f"{self.n}|syn|{st0}|{rd}|{v['k']}", ci=ci,
                                         b=bpre, src=src['src'] if src else None, src_seg=src['seg'] if src else None, comp_strength=st0, **stt)

def rng_for(*parts): return np.random.default_rng([int(cfg.get('seed', 0)) & 0xffffffff, zlib.crc32('|'.join(map(str, (A.split_tag,) + parts)).encode())])

# ---------------- build the matched crop sets ----------------
data, REJ, PREP = [], {}, {}
DROPBIN = {st: dict(real_crops=0, dropped_no_blank=0, dropped_no_synth=0) for st in BINS}
HARV = {k: 0 for k in ('calls', 'planted', 'units', 'unit_bin_faint', 'unit_bin_mid', 'unit_bin_strong', 'bin_not_needed', 'border', 'other',
                       'crop_no_b_match', 'crop_matched')}
for n in names:
    t0 = time.time(); wd = ALLW[n]; sv = np.load(f'{wd}/sv.npy'); assert sv.ndim == 3 and sv.shape[0] == 28 and sv.dtype == np.uint8; tick('load', t0)
    P = Prep(n, sv); PREP[n] = P
    t0 = time.time(); reals = P.real_crops(sv); tick('real', t0)
    for i, r in enumerate(reals): r['_i'] = i
    t0 = time.time(); nb = 0
    for r in reals:
        bp = P.blank_partner(sv, r)
        if bp is not None: r['_blank'] = bp; nb += 1
    tick('blank', t0)
    reals_b = [r for r in reals if '_blank' in r]
    if FULL and reals_b:
        t0 = time.time(); P.synth_partners(sv, reals_b); tick('synth', t0)
    keep = [r for r in reals_b if (not FULL) or '_syn' in r]
    REJ[n] = dict(units=P.n_units_all, units_after_real_index=len(P.units), real_crops=len(reals), dropped_no_blank=len(reals) - len(reals_b),
                  dropped_no_synth=len(reals_b) - len(keep), kept=len(keep))
    for r in keep:
        pid = f"{r['uid']}|{r['ci']}"; r['pair'] = pid; r['_blank']['pair'] = pid; data += [r, r['_blank']]
        if FULL: r['_syn']['pair'] = pid; data.append(r['_syn'])
    for r in reals:
        DROPBIN[r['st']]['real_crops'] += 1; DROPBIN[r['st']]['dropped_no_blank'] += '_blank' not in r
        DROPBIN[r['st']]['dropped_no_synth'] += FULL and '_blank' in r and '_syn' not in r
    for r in reals: r.pop('_blank', None); r.pop('_syn', None)
    del sv
if FULL:
    CACHE.clear(); assert md5f(BANK_INDEX) == BANK_INDEX_MD5, 'bank INDEX changed during the run'
for d in data: d.pop('_i', None)

# ---------------- model ----------------
def net(cin=28):
    blk = lambda a, b: [torch.nn.Conv2d(a, b, 3, padding=1), torch.nn.BatchNorm2d(b), torch.nn.ReLU(), torch.nn.MaxPool2d(2)]
    return torch.nn.Sequential(*blk(cin, 32), *blk(32, 64), *blk(64, 128), torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(128, 1))
def weights(ds):   # class balance within each strength bin; bins keep their share; mean weight 1
    w = np.zeros(len(ds))
    for b in BINS:
        for y in (0, 1):
            ix = [i for i, d in enumerate(ds) if d['st'] == b and (d['kind'] == 'real') == y]; nb = sum(d['st'] == b for d in ds)
            if ix: w[ix] = nb / (2. * len(ix))
    return w / w.mean()
def fit_score(tr, te, steps, feat=None):
    """feat: None = the crop (uint8 / 255); else a function list-of-crops -> float32 (N, ch, 64, 64) (attribution only)."""
    t0 = time.time(); torch.manual_seed(SEED); g = np.random.default_rng(SEED)
    X = torch.from_numpy(np.stack([d['x'] for d in tr]) if feat is None else feat(tr)); sc = 255. if feat is None else 1.
    m = net(X.shape[1]); opt = torch.optim.Adam(m.parameters(), LR); Y = torch.tensor([float(d['kind'] == 'real') for d in tr])
    Wt = torch.from_numpy(weights(tr).astype(np.float32)); bs = min(BATCH, len(tr)); queue = np.zeros(0, np.int64)
    m.train()
    for _ in range(steps):
        if len(queue) < bs: queue = np.concatenate([queue, g.permutation(len(tr))])
        i, queue = torch.from_numpy(queue[:bs].copy()), queue[bs:]
        x = X[i].float() / sc; k = int(g.integers(4)); x = torch.rot90(x, k, (2, 3)); x = torch.flip(x, (3,)) if g.integers(2) else x
        l = torch.nn.functional.binary_cross_entropy_with_logits(m(x)[:, 0], Y[i], weight=Wt[i])
        opt.zero_grad(); l.backward(); opt.step()
    m.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(te), 256):
            xb = torch.from_numpy(np.stack([d['x'] for d in te[b:b + 256]]) if feat is None else feat(te[b:b + 256])).float() / sc
            out.append(m(xb)[:, 0].double().numpy())
    tick('train', t0); return np.concatenate(out) if out else np.zeros(0)
def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg): return None
    r = rankdata(np.concatenate([pos, neg])); return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

epochs = DRY_EPOCHS if A.dry else EPOCHS
SC = {'pc': [], 'r1': []}; FOLDINFO = {}
KEYS = (('pc', 'blank'), ('r1', 'synth')) if FULL else (('pc', 'blank'),)
for held in (0, 1):
    tr = [d for d in data if d['fold'] != held]; te = [d for d in data if d['fold'] == held]
    n_real_tr = sum(d['kind'] == 'real' for d in tr); steps = epochs * math.ceil(2 * n_real_tr / BATCH)
    FOLDINFO[held] = dict(steps=steps, n_real_train=n_real_tr, segments_held=sorted(s for s in SEGS if FOLD[s] == held))
    for key, neg in KEYS:   # PC first; same net / seed / steps
        trk = [d for d in tr if d['kind'] in ('real', neg)]; tek = [d for d in te if d['kind'] in ('real', neg)]
        if not trk or not tek or len({d['kind'] for d in trk}) < 2: continue
        s = fit_score(trk, tek, steps); SC[key] += [(d, float(v), held) for d, v in zip(tek, s)]

def bin_auc(key, st, rows):
    neg = 'blank' if key == 'pc' else 'synth'
    return auc([v for d, v, _ in rows if d['kind'] == 'real' and d['st'] == st], [v for d, v, _ in rows if d['kind'] == neg and d['st'] == st])
# ---------------- REPORT-ONLY attribution (--attrib): what does the R1 model key on? never used for a verdict ----------------
def f_depth(ds): return np.stack([d['x'].reshape(28, -1).mean(1) / 255. for d in ds]).astype(np.float64)
def f_hpe(ds): return np.stack([((d['x'] / 255. - ndi.gaussian_filter(d['x'] / 255., (0, 2, 2))) ** 2).reshape(28, -1).mean(1) for d in ds]).astype(np.float64)
def f_band(ds): return np.stack([(d['x'][10:18].astype(np.float32).mean(0) / 255.)[None] for d in ds]).astype(np.float32)
def f_low(ds): return np.stack([ndi.gaussian_filter(d['x'].astype(np.float32) / 255., (0, 3, 3)) for d in ds]).astype(np.float32)
def fit_lr(tr, te, feat, lam=1e-2, iters=50):
    """Weighted L2 logistic regression (Newton) on standardised summary vectors; same class-balance weights as the CNN."""
    t0 = time.time(); X, Xt = feat(tr), feat(te); mu, sd = X.mean(0), X.std(0) + 1e-9; X, Xt = (X - mu) / sd, (Xt - mu) / sd
    X = np.hstack([X, np.ones((len(X), 1))]); Xt = np.hstack([Xt, np.ones((len(Xt), 1))]); y = np.array([float(d['kind'] == 'real') for d in tr])
    w = weights(tr); b = np.zeros(X.shape[1]); reg = lam * np.eye(X.shape[1]); reg[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); gr = X.T @ (w * (p - y)) / len(y) + reg @ b; Hs = (X * (w * p * (1 - p))[:, None]).T @ X / len(y) + reg
        b -= np.linalg.solve(Hs + 1e-9 * np.eye(len(b)), gr)
    tick('attrib', t0); return Xt @ b
ATTRIB = None
if A.attrib:
    ATTRIB = dict(note='REPORT-ONLY diagnostics (read only after a round has been read; never decide a verdict). R1 real-vs-synth, held-out AUC per bin, '
                       'per single factor: depth_profile (28-vector crop mean per layer, logistic regression), hp_energy (28-vector mean (x - G_sigma2 x)^2 '
                       'per layer, logistic regression), surface_band_2d (mean of layers 10-17, same CNN 1-channel, same steps), lowpass_volume '
                       '(G_sigma3 per layer, same CNN, same steps).', factors={})
    FAC = (('depth_profile', 'lr', f_depth), ('hp_energy', 'lr', f_hpe), ('surface_band_2d', 'cnn', f_band), ('lowpass_volume', 'cnn', f_low))
    rows = {k: [] for k, _, _ in FAC}
    for held in (0, 1):
        tr = [d for d in data if d['fold'] != held and d['kind'] in ('real', 'synth')]; te = [d for d in data if d['fold'] == held and d['kind'] in ('real', 'synth')]
        if not tr or not te or len({d['kind'] for d in tr}) < 2: continue
        for k, how, fn in FAC:
            t0 = time.time(); s_ = fit_lr(tr, te, fn) if how == 'lr' else fit_score(tr, te, FOLDINFO[held]['steps'], feat=fn)
            rows[k] += [(d, float(v), held) for d, v in zip(te, s_)]
    for k, how, _ in FAC:
        ATTRIB['factors'][k] = {st: dict(auc=bin_auc('r1', st, rows[k]), auc_per_fold={h: bin_auc('r1', st, [r for r in rows[k] if r[2] == h]) for h in (0, 1)})
                                for st in BINS}
        ATTRIB['factors'][k]['model'] = how
bootrng = np.random.default_rng(zlib.crc32(f'READERWORK8-R1-boot|{A.split_tag}'.encode()))
BOOT_SEGS = sorted({d['seg'] for k in SC for d, _, _ in SC[k]}); boot_draws = [bootrng.integers(len(BOOT_SEGS), size=len(BOOT_SEGS)) for _ in range(N_BOOT)]
def boot_ci(key, st):
    rows = [(d, v, h) for d, v, h in SC[key] if d['st'] == st]; byseg = {}
    for r in rows: byseg.setdefault(r[0]['seg'], []).append(r)
    vals = []
    for dr in boot_draws:
        rr = [r for i in dr for r in byseg.get(BOOT_SEGS[i], [])]; a = bin_auc(key, st, rr)
        if a is not None: vals.append(a)
    return dict(lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)), n_valid=len(vals)) if vals else None
def side_stats(ds):
    if not ds: return dict(n=0)
    k = ('b', 'int', 'bg_int', 'own_int', 'other', 'pap', 'tmed')
    return dict(n=len(ds), n_crops=len(ds), n_units=len({d['uid'] for d in ds}), **{f'mean_{x}': float(np.nanmean([d[x] for d in ds])) if not all(np.isnan(d[x]) for d in ds) else None for x in k},
                n_segments=len({d['seg'] for d in ds}), n_windows=len({d['win'] for d in ds}),
                **({'n_unique_bank_units': len({d['src'] for d in ds})} if ds[0]['kind'] == 'synth' else {}))
def pair_diff(st, kind):
    rb = {d['pair']: d['b'] for d in data if d['kind'] == 'real' and d['st'] == st}
    dd = [abs(d['b'] - rb[d['pair']]) for d in data if d['kind'] == kind and d['st'] == st]
    return dict(max_abs_b_diff=float(max(dd)), mean_abs_b_diff=float(np.mean(dd))) if dd else None
bins = {}
for st in BINS:
    pc = bin_auc('pc', st, SC['pc']); r1 = bin_auc('r1', st, SC['r1']) if FULL else None
    readable = pc is not None and pc >= PC_MIN
    if not FULL: v = 'PC-ONLY (judge calibration): ' + ('PC >= .85' if readable else ('PC < .85' if pc is not None else 'no PC data'))
    elif not readable: v = 'UNREADABLE (PC < .85)' if pc is not None else 'UNREADABLE (no PC data)'
    elif r1 is None: v = 'NO R1 DATA'
    else: v = 'PASS' if r1 <= PASS_MAX else ('ITERATE' if r1 <= ITER_MAX else 'FAIL')
    if A.dry: v = 'DRY (not a result): ' + v
    sides = ('real', 'synth', 'blank') if FULL else ('real', 'blank')
    bins[st] = dict(pc_auc=pc, readable=readable, verdict=v,
                    pc_auc_per_fold={h: bin_auc('pc', st, [r for r in SC['pc'] if r[2] == h]) for h in (0, 1)},
                    pc_ci95_segment_bootstrap=boot_ci('pc', st),
                    sides={k: side_stats([d for d in data if d['kind'] == k and d['st'] == st]) for k in sides},
                    b_match={k: pair_diff(st, k) for k in sides if k != 'real'})
    if FULL:
        bins[st].update(r1_auc=r1, r1_auc_per_fold={h: bin_auc('r1', st, [r for r in SC['r1'] if r[2] == h]) for h in (0, 1)},
                        r1_auc_symmetric=None if r1 is None else max(r1, 1 - r1), r1_ci95_segment_bootstrap=boot_ci('r1', st))
r1_pass = all(bins[s]['verdict'] == 'PASS' for s in ('faint', 'mid')) if FULL else None
if not FULL:   # the generator must never have been imported in --pc-only mode
    assert gen is None and 'r1_gen' not in sys.modules
    assert not any(os.path.basename(getattr(m, '__file__', '') or '') == 'gen.py' for m in list(sys.modules.values())), 'a gen.py module was imported'
prov = dict(r1_py_md5=md5f(os.path.abspath(__file__)), r1_version=R1_VERSION, mode='full' if FULL else 'pc-only (generator never imported)',
            window_list_file=os.path.abspath(A.windows) if A.windows else None, window_list_md5=md5s('\n'.join(names)), windows=names,
            split_tag=A.split_tag, fold_seed=f'READERWORK8-R1|{A.split_tag}', folds=FOLD, d_final_reserve_md5=LIST_f10,
            unitscore_md5=md5f(f'{READERWORK_DS}/unitscore.py'), d1_fetch_md5=md5f(f'{READERWORK_DS}/d1_fetch.py'), p5_cuts=CUTS,
            torch=torch.__version__, numpy=np.__version__, dry=A.dry)
if FULL:
    prov.update(gen_py=os.path.abspath(A.gen), gen_py_md5=md5f(A.gen), gen_version=gen.GEN_VERSION,
                config_file=os.path.abspath(A.config), config_file_md5=md5f(A.config), shipping_config=gen.cfg_full(SHIP),
                shipping_config_md5=gen.cfg_md5(SHIP), public_variant_config=cfg, public_variant_md5=gen.cfg_md5(cfg),
                sig_file=os.path.abspath(A.sig), sig_md5=md5f(A.sig), sig_is_stub=not sig_real,
                bank_dir=os.path.abspath(A.bank), bank_index_md5=BANK_INDEX_MD5, bank_list_md5=md5s('\n'.join(BANK_NAMES)), n_bank=len(BANK_NAMES),
                n_bank_fold={f: sum(it['seg'] in FSEGS[f] for it in _I) for f in (0, 1)})
RESULT = dict(
    status=('DRY - NOT A RESULT (smoke test only; no AUC here may be reported or used)' if A.dry else
            ('RESULT' if FULL else 'PC-ONLY JUDGE CALIBRATION (real vs background-matched blank; no generator output read)')),
    rule='PF0LITE_D D3 R1 (frozen): PC AUC >= .85 per bin else UNREADABLE; R1 AUC <= .60 PASS, .60-.70 ITERATE, > .70 FAIL; R1 passes iff faint AND mid PASS',
    R1_pass_faint_mid=('DRY (no verdict)' if A.dry else (r1_pass if FULL else 'n/a (pc-only)')), bins=bins, provenance=prov,
    design=dict(crop=[28, 2 * C, 2 * C], scaling='uint8 / 255, no per-crop normalisation', kmax=KMAX, min_sep=MIN_SEP,
                centre='up to 3 crops per unit: rounded ridge centroid, then farthest-point ridge px >= 32 px apart (same rule real / synth)',
                background_statistic='b = mean SV over layers 6..21 (sv[6:22]) of the crop px with window teacher t < 64 (synthetic: on the background '
                                     'BEFORE planting, also excluding planted teacher >= 64)',
                matching=dict(b_tol=B_TOL, other_ink_tol=OTHER_TOL, blank_min=BLANK_MIN, blank_centre_edt_min=BLANK_EDT, blank_core_inkfree=2 * CORE,
                              blank_sep=BLANK_SEP, same_window=True, syn_rounds=SYN_ROUNDS, syn_nmax=SYN_NMAX,
                              unmatched='real crop dropped on all sides'),
                other_ink_max=OTHER_MAX, epochs=epochs, batch=BATCH, lr=LR, seed=SEED, threads=THREADS, n_boot=N_BOOT, folds=FOLDINFO,
                cfg_used=('gen.public_variant(shipping config) with strength_mix={component bin: 1.0} and n=units per call set by R1; synthetic bins = '
                          'RECOMPUTED unit tmed') if FULL else None),
    real_index=None if REALIDX is None else dict(
        file=os.path.abspath(A.real_index), md5=REALIDX_MD5, npz_dir=RX_NPZ, rule='real unit kept iff its rounded ridge centroid lies in the ink mask of a listed component of the same window',
        n_real_units_per_bin={b: {k: sum(PREP[n].rx_counts[b][k] for n in names) for k in ('before', 'after', 'after_if_ridge_majority')} for b in BINS},
        note='after_if_ridge_majority (>= 50 % of the unit ridge px inside) is report-only'),
    drops_per_bin=DROPBIN, per_window=REJ, drops_total={k: sum(REJ[n][k] for n in names) for k in ('real_crops', 'dropped_no_blank', 'dropped_no_synth', 'kept')},
    synth_harvest=HARV if FULL else None, attribution_report_only=ATTRIB,
    counts={k: {st: sum(d['kind'] == k and d['st'] == st for d in data) for st in BINS} for k in ('real', 'synth', 'blank')},
    unit_counts={k: {st: len({d['uid'] for d in data if d['kind'] == k and d['st'] == st}) for st in BINS} for k in ('real', 'synth', 'blank')})
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
_txt = json.dumps(RESULT, indent=1, sort_keys=True)   # serialise fully before writing (no partial OUT on error)
with open(A.out, 'w') as _f: _f.write(_txt)
TIM['total'] = time.time() - T0
json.dump(dict(timings_s={k: round(v, 2) for k, v in TIM.items()}, n_windows=len(names), out_md5=md5f(A.out)), open(A.out[:-5] + '.timing.json' if A.out.endswith('.json') else A.out + '.timing.json', 'w'), indent=1)
print('R1v2', RESULT['status'], 'counts', json.dumps(RESULT['counts']), 'units', json.dumps(RESULT['unit_counts']), 'drops', json.dumps(RESULT['drops_total']),
      'timings', json.dumps({k: round(v, 1) for k, v in TIM.items()}), flush=True)
