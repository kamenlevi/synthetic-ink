"""REFUTER copy (code/refute_reloc.py) of code/faint_diag.py (itself a diagnostic copy of obs.py v4); dev tag the painter lab-PC-dev3 only, report-only.
ADDED ONLY --tp-zero {off,replace,identity}: transplant onto the component's OWN original position (relocation distance 0; allow check skipped
because the spot holds the original ink). identity = no voxel change (outv = sv), only the planted-unit recomputation / crop selection.
faint_diag.py: DIAGNOSTIC copy of code/obs.py v4 (md5 90dff6d1...), report-only, dev tags only. Identical crop / match / probe code;
ADDED only per-crop recording: unit ink px / ridge px (unitscore rule), own-unit crop fraction, other teacher-field ink (>= 128, not own unit) in the
64 / 128 / 256 boxes, the real unit's PLACE_Bll component, argus3 P (central 128 x 128, float16), and the out-of-fold real-vs-blank / real-vs-synth probe scores.
Writes OUT (= obs OUT) + OUT.percrop.json + OUT.P128.npz. Original obs docstring follows.
the painter lab R1 v2 judges, obs.py v4 (= v3 code/obs_v3.py ac660c28 + ONLY: D1b TRAIN windows accepted (role D1 or D1b, split TRAIN, reserve / DEV refused as before)); v3 (= v2 code/obs_v2.py 7b7c65cd + ONLY --tp-compose {add,replace} for --transplant, replace = gen.py compose rule; default add = v2) (v1 = code/obs_v1.py md5 95042a7e; v2 changes ONLY the argus3 probe features + its fixed C) (the lead 22:5x scope; the checker faint-bin amendments 1-5): argus3-feature probe = PRIMARY R1 judge for ALL bins, plus a
channelized Hotelling observer (CHO), the frozen small CNN numbers (from r1.py's OUT.json, never re-trained) and 5 frozen forensic cues.
CROPS (copied from frozen r1.py md5 R1_MD5, which is NOT edited; + background matching, implemented here because no r1 v2 crop builder existed):
  windows / dry picker / safety asserts / folds ('READERWORK8-R1|<split tag>', 2 segment folds) / P5 bins / scorer units / --real-index filter /
  crop rule (28 x 64 x 64 uint8; up to 3 crops per unit: rounded ridge centroid, then farthest-point ridge px >= 32 px apart; other ink <= 5 %)
  
  BACKGROUND MATCHING (same window only, no cross-window fill): b(crop) = mean SV over layers 6..21 on the crop's NON-ink px (non-ink = not
  teacher >= 128 and not planted ink). Blank: for every real crop, a random unused blank candidate of the same window with |b - b_real| <= 2;
  a real crop with no matched blank is DROPPED (counted). Synthetic (default mode): per real unit, gen.plant(n=4, strength_mix={bin: 1},
  gen.public_variant(config), fold's bank, never this window, r1's allow mask = teacher-blank papyrus, so the amplitude spread is r1's) with
  gen.positions swapped (in this process's module copy only; gen.py untouched) for 30 seeded halo-centre draws on allow px with
  |Bmap - b_unit| <= 2 (Bmap = b of the 64 x 64 box centred at each px); the first recomputed planted scorer unit (unitscore rule on the
  planted teacher field, as r1) of the SAME bin whose first crop has |b - b_unit| <= 2 is kept (<= 8 calls). Bank draws are restricted to
  components whose own ink mask passes the scorer-unit size rule (>= 150 ink px, >= 20 ridge px): r1's harvest keeps only such units anyway
  (most faint components are blobs with < 20 ridge px); this saves planting calls (post-planting eligibility is still required).
  --transplant: the synthetic side is the unit's OWN bank component (--real-index INDEX component whose mask holds the unit's ridge centroid;
  residual R x (weight > 0) = gen mode 'bank', amp 1, no rotation / scale / depth shift, seeded stochastic rounding of touched voxels, truth = tv
  minus other ink (dilate 3) on dil x (weight > 0), as gen.plant) re-planted in its own window so that the unit's ridge centroid lands on a matched px, halo >= 98 % in allow (<= 12 tries); the
  recomputed unit that holds the shifted ridge centroid, else the nearest one within 32 px. --pc-only: real + matched blank only; the generator is never imported.
Stroke mask (cues only; v2 probe is mask-free): real = teacher >= 128 in the crop; synthetic = the planted exact mask(s); blank = the mask of
  the real crop it was matched to.
OBSERVERS (train on one segment fold, score the other, swap, pool; training pooled over bins with r1's per-bin class-balance weights):
  
    or the planted SV for the synthetic side; reflect-padded at window edges), layers 6..22 (the a3k0 contract sv[6:23]), a3k0.norm on the
    context, a3k0.fwd in batches of 2. v2 feature vector (12, pre-declared, mask-free, no bottleneck): P = sigmoid(final logit map) on the
    256 context; Pb = cv2.GaussianBlur(P, sigma 1.5) on the full context (scorer convention), then cropped. c32 = central 32 x 32, c64 =
    central 64 x 64 (= the crop). For each of P, Pb: [c32 mean, c32 max, c32 p90, c32 p75, c64 mean, c64 p90]  (6 x 2 = 12).
    L2 logistic regression (r1's fit_lr Newton, standardised features) with C = 1.0 fixed (no tuning): penalty lambda = 1 / (C n_train)
    on the mean weighted log-loss (= sklearn's C convention).
  cho: 3 depth bands (mean layers 10-13, 14-17, 18-21, /255) x 6 Laguerre-Gauss channels (a = 14 px, centre 31.5, 31.5); Hotelling template
    (S' = .9 S + .1 diag S, S = mean weighted class covariance); scalar score.
  cnn_frozen: r1 OUT.json (--r1-out) pc_auc / r1_auc + their CIs (r1's crops are NOT background-matched; its syn-vs-blank is unavailable).
  Per observer and bin: pc_auc = AUC(real, blank) and syn_vs_blank_auc = AUC(synth, blank) from the real-vs-blank model; real_vs_syn_auc from
  the real-vs-synth model. CIs: segment-block bootstrap (1000 draws, seed 'the painter lab-OBS-boot|<tag>'); paired diff syn_vs_blank - pc (same draws).
  PRIMARY verdict per bin (argus3_probe; frozen R1 thresholds): PC >= .85 else UNREADABLE; real_vs_syn <= .60 PASS, <= .70 ITERATE, else FAIL.
CUES (FROZEN with this file; single-feature logistic real-vs-synth, same folds; auc_sym = max(AUC, 1 - AUC); CI report-only); L = layers 6..21;
  ring = dilate(mask, 6) minus dilate(mask, 2): bp_noise_ratio = log(mean_L sd(DoG_{1,3})[mask] / mean_L sd(DoG_{1,3})[ring]); empty_bins =
  empty uint8 histogram bins between min and max of the L voxels on the mask; edge_grad = mean_L gradient magnitude on dilate1 - erode1 of the
  mask; hp_nps (2 features) = (layer - G_2 layer) x G_1(dilate(mask, 3)), |FFT|^2 mean over L, radial bins [1/16,1/8,1/4,3/8,1/2] c/px:
  slope of log P vs log f + mean log P; depth_of_max = argmax over 28 layers of (mask mean - ring mean).
FAINT SUBSTITUTE (the checker accepted with amendments; labelled 'PENDING the checker acceptance' unless --accepted): triggered iff no observer PC >= .85;
  best = highest pc_auc of {cnn_frozen, argus3_probe, cho}; FLOOR best pc CI lo >= .60 else UNJUDGEABLE; (a) paired CI of syn_vs_blank - pc
  inside +-.05; (b) best real_vs_syn <= .58; (c) every cue auc_sym <= .60. PASS / FAIL / UNJUDGEABLE (None = BLOCKED: criterion not evaluable).

  --config C --gen G)] [--r1-out R1OUT.json] [--expect-centre-md5 H] [--accepted]
Safety: md5(LIST_b0c.json) asserted; no reserved / DEV segment; D1 TRAIN windows only. CPU, 6 threads; abort if peak RSS > RSS_MAX.
Determinism: same inputs = byte-identical OUT.json (timings in OUT.timing.json)."""
import os, sys
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[_v] = '6'
sys.dont_write_bytecode = True
import argparse, ast, glob, hashlib, importlib.util, json, random, re, resource, time, zlib
import numpy as np
from scipy import ndimage as ndi
from scipy.special import eval_laguerre
from scipy.stats import rankdata
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R1_PATH, R1_MD5 = f'{HERE}/r1.py', '191364e472aed57be545078b5c8af330'      # source of the copied crop code (provenance only)
A3K0_PATH, A3K0_MD5 = f'{HERE}/a3k0.py', '333a2254d191213c7571f52c40050e67'
READERWORK_DS = 'LABS/READERWORK/ds'; LIST_f10 = '1da6cdbcf57055debbbb2dcf4c488542'
BINS = ('faint', 'mid', 'strong'); C = 32; OTHER_MAX, BLANK_MIN, BLANK_EDT = .05, .90, 24; KMAX, MIN_SEP = 3, 32      # = r1
B_TOL, B_LAYERS, SYN_TRIES, SYN_N, TP_TRIES, TP_POS, TP_DIST = 2.0, (6, 22), 8, 4, 12, 200, 32
CTX, A3_BATCH, C_A3, LAM = 256, 2, 1.0, 1e-2
A3_FEATURES = [f'{m}_{r}_{q}' for m in ('P', 'Pb') for r, q in (('c32', 'mean'), ('c32', 'max'), ('c32', 'p90'), ('c32', 'p75'), ('c64', 'mean'), ('c64', 'p90'))]
LG_A, LG_N, SHRINK, BANDS = 14.0, 6, .1, ((10, 14), (14, 18), (18, 22)); CUE_L = slice(6, 22); N_BOOT = 1000
PC_MIN, PASS_MAX, ITER_MAX = .85, .60, .70                                     # FROZEN R1 thresholds
FLOOR_LO, EQ_MARGIN, RS_MAX, CUE_MAX = .60, .05, .58, .60                      # the checker faint substitute
RSS_MAX = 11 << 30
T0 = time.time(); TIM = {}; RSS = {}
def md5f(p): return hashlib.md5(open(p, 'rb').read()).hexdigest()
def md5s(s): return hashlib.md5(s.encode()).hexdigest()
def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def tick(k, t0): TIM[k] = TIM.get(k, 0.) + time.time() - t0
def rss_check(where):
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; r = r if sys.platform == 'darwin' else r * 1024
    if r > RSS_MAX: sys.exit(f'ABORT: peak RSS {r / 2**30:.2f} GB > {RSS_MAX / 2**30:.0f} GB at {where}')
    RSS[where] = round(r / 2 ** 30, 2); return r

ap = argparse.ArgumentParser()
for a in ('--d1root', '--split-tag', '--out'): ap.add_argument(a, required=True)
for a in ('--bank', '--sig', '--config', '--gen', '--real-index', '--windows', '--r1-out', '--expect-centre-md5'): ap.add_argument(a)
for a in ('--dry', '--pc-only', '--transplant', '--accepted'): ap.add_argument(a, action='store_true')
ap.add_argument('--tp-compose', default='add', choices=['add', 'replace', 'replace1w'])   # REFUTER-3: replace1w = single weighting
ap.add_argument('--tp-zero', default='off', choices=['off', 'replace', 'identity'])
ap.add_argument('--tp-variants', default='')   # REFUTER-2: comma list of zero-distance operator variants (transplant mode)
ap.add_argument('--gen-config', default='')
ap.add_argument('--gen-bank', default='')   # REFUTER-3: bank dir override for gen* variants (bank_index_md5 set to its INDEX md5)   # REFUTER-2: frozen gen config for gen* variants   # REFUTER   # v3: transplant composition (replace = gen.py compose 'replace' rule)
A = ap.parse_args()
assert not (A.pc_only and A.transplant), '--pc-only and --transplant are exclusive'
MODE = 'pc_only' if A.pc_only else ('transplant' if A.transplant else 'synth')
if MODE == 'synth': assert all((A.bank, A.sig, A.config, A.gen)), 'synth mode needs --bank --sig --config --gen'
if MODE == 'transplant': assert A.real_index, '--transplant needs --real-index (the component bank whose components are re-planted)'
torch.set_num_threads(6); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)

#
rb = open(f'{READERWORK_DS}/LIST_b0c.json', 'rb').read()
assert hashlib.md5(rb).hexdigest() == LIST_f10, 'LIST_b0c md5 mismatch'
RES = {s for v in json.loads(rb)['reserved'].values() for s in v}; assert len(RES) == 15
_src = open(f'{READERWORK_DS}/d1_fetch.py').read(); _m = re.search(r'DEVSEGS\s*=\s*(\{[^}]*\})', _src, re.S)
DEVSEGS = set(ast.literal_eval(_m.group(1))); assert len(DEVSEGS) == 10, 'DEVSEGS parse'
SPL = {s['seg']: s['split'] for s in json.load(open(f'{READERWORK_DS}/SPLIT.json'))['segments']}
CUTS = json.load(open(f'{READERWORK_DS}/P5_RESULT.json'))['stratum_cuts_teacher']; assert list(CUTS) == [208.0, 226.0], CUTS
strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
U = load_mod('obs_unitscore', f'{READERWORK_DS}/unitscore.py')
gen = load_mod('obs_gen', os.path.abspath(A.gen)) if MODE == 'synth' else None

#
ALLW = {os.path.basename(d): d for d in sorted(glob.glob(f'{A.d1root}/a8_*')) if os.path.exists(f'{d}/win.json')}
if A.windows:
    names = [os.path.basename(l.strip().rstrip('/')) for l in open(A.windows) if l.strip() and not l.startswith('#')]
    assert names and len(set(names)) == len(names), 'window list empty / duplicated'
    for n in names: assert n in ALLW, f'window {n} not in d1root'
else:
    names = sorted(ALLW)
    if A.dry:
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
    assert j['role'] in ('D1', 'D1b') and SPL.get(j['seg']) == 'TRAIN', f'not a D1 / D1b TRAIN window: {n}'   # v4: D1b accepted (TRAIN only)
    assert j['seg'] not in RES, f'REFUSED: reserved segment {j["seg"]} ({n})'
    assert j['seg'] not in DEVSEGS, f'REFUSED: DEV segment {j["seg"]} ({n})'
    assert not any(x in rp for x in ('LIST_9f7', 'LIST_ec5', 'LIST_153', 'devdata')) and not any(x in n for x in ('0841', '0211', 'TEST')), rp
    WJ[n] = j
SEGS = sorted({j['seg'] for j in WJ.values()}); _s = list(SEGS); random.Random(f'READERWORK8-R1|{A.split_tag}').shuffle(_s)
FOLD = {s: i % 2 for i, s in enumerate(_s)}; WF = {n: FOLD[WJ[n]['seg']] for n in names}
assert len({FOLD[s] for s in SEGS}) == 2, 'need segments in both folds'
FSEGS = {f: {s for s in SEGS if FOLD[s] == f} for f in (0, 1)}

# ---------------- config / bank (synth mode) ----------------
if MODE == 'synth':
    SHIP = json.load(open(A.config)); cfg = gen.public_variant(SHIP); sig = json.load(open(A.sig))
    assert all(k in sig for k in ('centerline', 'pca')), 'a real signature is required'
    if cfg['mode'] == 'mean': assert 'D_mean' in sig
    BANK_INDEX_MD5 = md5f(f'{A.bank}/INDEX.json'); BWIN = {}
    for it in json.load(open(f'{A.bank}/INDEX.json'))['items']:
        assert it['seg'] not in RES and it['seg'] not in DEVSEGS, f'REFUSED: reserved / DEV segment in the bank: {it["name"]}'; BWIN[it['name']] = it['win']
    BANKS, ELIG = {}, {}
    def eligible(name, d):
        """The component's own ink mask passes the scorer-unit size rule (>= 150 ink px, >= 20 ridge px; unitscore ridge = EDT 3x3 local max)."""
        if name not in ELIG:
            with np.load(f'{d}/{name}.npz', allow_pickle=False) as z: m = np.pad(z['mask'], 2)
            e = ndi.distance_transform_edt(m); ELIG[name] = bool(m.sum() >= 150 and (m & (e >= ndi.maximum_filter(e, 3)) & (e >= 1)).sum() >= 20)
        return ELIG[name]
    def wbank(f, n):
        if (f, n) not in BANKS:
            bk = gen.Bank(A.bank, segments=FSEGS[f], exclude=RES, exclude_wins={n})
            for it in bk.items: assert it['seg'] in FSEGS[f] and it['seg'] not in RES and it['seg'] not in DEVSEGS and it['win'] != n, it
            bk.by = {s_: [i for i in ix if eligible(bk.items[i]['name'], bk.dir)] for s_, ix in bk.by.items()}   # draw only unit-eligible components
            BANKS[(f, n)] = bk
        return BANKS[(f, n)]
SEED = int(cfg.get('seed', 0)) if MODE == 'synth' else 0
def rng_for(*parts): return np.random.default_rng([SEED & 0xffffffff, zlib.crc32('|'.join(map(str, ('OBS', MODE, A.split_tag) + parts)).encode())])

def lowpass_t(vol, dl, y0, x0, sig):   #
    L, H, W = vol.shape; h, w = dl.shape; pd = int(3 * sig); ya, xa = max(0, y0 - pd), max(0, x0 - pd); yb, xb = min(H, y0 + h + pd), min(W, x0 + w + pd)
    m = np.ones((yb - ya, xb - xa), np.float32); m[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w][dl] = 0
    den = ndi.gaussian_filter(m, sig, mode='nearest'); out = np.empty((L, h, w), np.float32)
    for l in range(L):
        num = ndi.gaussian_filter(vol[l, ya:yb, xa:xb].astype(np.float32) * m, sig, mode='nearest'); out[l] = (num / np.maximum(den, 1e-6))[y0 - ya:y0 - ya + h, x0 - xa:x0 - xa + w]
    return out
# ---------------- --real-index (r1 rule) + component lookup (transplant) ----------------
REALIDX = None
if A.real_index:
    _RX = json.load(open(A.real_index)); REALIDX_MD5 = md5f(A.real_index); RX_NPZ = _RX.get('npz_dir') or A.bank; REALIDX = {}
    for it in _RX['items']:
        assert it['seg'] not in RES and it['seg'] not in DEVSEGS, f'REFUSED: reserved / DEV segment in --real-index: {it["name"]}'
        if it['win'] in WJ: REALIDX.setdefault(it['win'], []).append(it)
def comp_label(n, H, W):
    """Label map (H, W) int32: index + 1 of the --real-index component of window n whose ink mask covers the px (later items win on overlap)."""
    lab = np.zeros((H, W), np.int32); its = REALIDX.get(n, [])
    for i, it in enumerate(its):
        with np.load(f'{RX_NPZ}/{it["name"]}.npz', allow_pickle=False) as z:
            mk = z['mask']; y0, x0 = int(z['y0']), int(z['x0']); assert str(z['win']) == n
        lab[y0:y0 + mk.shape[0], x0:x0 + mk.shape[1]][mk[:H - y0, :W - x0]] = i + 1
    return lab, its

#
def integral(m): ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1)); ii[1:, 1:] = m.cumsum(0).cumsum(1); return ii
def boxmean(ii, cy, cx): return (ii[cy + C, cx + C] - ii[cy - C, cx + C] - ii[cy + C, cx - C] + ii[cy - C, cx - C]) / (4 * C * C)
def inb(cy, cx, H, W): return C <= cy <= H - C and C <= cx <= W - C
def sl(cy, cx): return (slice(cy - C, cy + C), slice(cx - C, cx + C))
def unit_table(t, pap):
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
    return lab2, [dict(k=k + 1, cy=int(round(sy[k] / nr[k])), cx=int(round(sx[k] / nr[k])), tmed=float(tm[k]), nink=int(nink[k]), nr=int(nr[k]), ry=ry[o2][b0[k]:b0[k + 1]], rx=rx[o2][b0[k]:b0[k + 1]])
                  for k in range(K) if ids[k] > 0 and nink[k] >= 150 and nr[k] >= 20]
def centres(u):
    cs = [(u['cy'], u['cx'])]; ry, rx = u['ry'].astype(float), u['rx'].astype(float); d = np.hypot(ry - u['cy'], rx - u['cx'])
    while len(cs) < KMAX and len(d):
        i = int(np.argmax(d))
        if d[i] < MIN_SEP: break
        cs.append((int(u['ry'][i]), int(u['rx'][i]))); d = np.minimum(d, np.hypot(ry - ry[i], rx - rx[i]))
    return cs
def unit_crops(vol, lab2, u, ink_all, H, W, rej):
    """r1's rule; returns (ci, cy, cx, crop) for in-bounds centres with other ink <= 5 %."""
    out = []
    for ci, (cy, cx) in enumerate(centres(u)):
        if not inb(cy, cx, H, W): rej['border'] += 1; continue
        s = sl(cy, cx); own = lab2[s] == u['k']; other = (ink_all[s] & ~own).mean()
        if other > OTHER_MAX: rej['other'] += 1; continue
        out.append((ci, cy, cx, vol[:, s[0], s[1]].copy()))
    return out
def boxfrac(m, cy, cx, h):
    H, W = m.shape; return float(m[max(0, cy - h):min(H, cy + h), max(0, cx - h):min(W, cx + h)].mean())
def ctxinfo(other, own, cy, cx):
    return dict(own=float(own[sl(cy, cx)].mean()), oth64=boxfrac(other, cy, cx, 32), oth128=boxfrac(other, cy, cx, 64), oth256=boxfrac(other, cy, cx, 128))
def bval(vol, ink_all, cy, cx):
    s = sl(cy, cx); m = ~ink_all[s]; return float(vol[B_LAYERS[0]:B_LAYERS[1], s[0], s[1]].astype(np.float32).mean(0)[m].mean()) if m.any() else np.nan

# ---------------- argus3 probe features (a3k0 unchanged) ----------------
assert md5f(A3K0_PATH) == A3K0_MD5, 'a3k0.py is not the frozen file'
t0 = time.time(); a3 = load_mod('a3k0_frozen', A3K0_PATH); assert a3.check_verbatim(); a3.load('cpu', 6); tick('a3_load', t0)
import cv2
A3Q = []
def ctx_of(vol, cy, cx):
    H, W = vol.shape[1:]; h = CTX // 2; y0, y1, x0, x1 = cy - h, cy + h, cx - h, cx + h
    c = vol[6:23, max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    return np.pad(c, ((0, 0), (max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W))), mode='reflect') if (y0 < 0 or x0 < 0 or y1 > H or x1 > W) else c.copy()
def a3_flush():
    if not A3Q: return
    t0 = time.time()
    with torch.no_grad():
        x = torch.from_numpy(np.stack([a3.norm(c.astype(np.float32)) for _, c in A3Q]))[:, None]
        P = torch.sigmoid(a3.fwd(x)[:, 0].float()).numpy()
    h = CTX // 2
    for k, (d, _) in enumerate(A3Q):
        f = []
        for M in (P[k], cv2.GaussianBlur(P[k], (0, 0), 1.5)):
            c32 = M[h - 16:h + 16, h - 16:h + 16].astype(np.float64); c64 = M[h - C:h + C, h - C:h + C].astype(np.float64)
            f += [c32.mean(), c32.max(), np.percentile(c32, 90), np.percentile(c32, 75), c64.mean(), np.percentile(c64, 90)]
        d['_a3'] = np.array(f); d['_P128'] = P[k][h - 64:h + 64, h - 64:h + 64].astype(np.float16); d['Pctx256'] = float(P[k].mean())
    A3Q.clear(); tick('a3_features', t0); rss_check('argus3')
def a3_add(d, vol):
    A3Q.append((d, ctx_of(vol, d['_cy'], d['_cx'])))
    if len(A3Q) >= A3_BATCH: a3_flush()

# ---------------- per-window build ----------------
data = []; REJ = {}; MATCH = {k: {b: 0 for b in BINS} for k in ('real_crops', 'real_no_blank', 'units', 'units_no_synth')}
def rec(kind, x, st, n, uid, ci, cy, cx, mask, b, **kw):
    return dict(x=x, kind=kind, st=st, seg=WJ[n]['seg'], win=n, fold=WF[n], uid=uid, ci=ci, _cy=int(cy), _cx=int(cx), _mask=mask, b=b, **kw)
def planted_crops(n, outv, tp, pmask, ink128, pap, H, W, want_st, b_u, rej, pick=None):
    """Recompute scorer units on the planted teacher field; return the crops of ONE recomputed unit (bin want_st, first crop |b - b_u| <= 2)."""
    lab2, pu = unit_table(tp, pap); ink_all = ink128 | (tp >= 128)
    if not pu: rej['syn_no_unit'] += 1
    if pick is not None:
        k0 = int(lab2[pick]) if 0 <= pick[0] < H and 0 <= pick[1] < W else 0; hit = [v for v in pu if v['k'] == k0]
        pu = hit or [v for v in sorted(pu, key=lambda v: np.hypot(v['cy'] - pick[0], v['cx'] - pick[1]))[:1] if np.hypot(v['cy'] - pick[0], v['cx'] - pick[1]) <= TP_DIST]
        if not pu: rej['tp_far'] += 1
    for v in pu:
        if strat(v['tmed']) != want_st: rej['syn_bin_mismatch'] += 1; continue
        cr = unit_crops(outv, lab2, v, ink_all, H, W, rej)
        if not cr: rej['syn_no_crop'] += 1; continue
        bs = [bval(outv, ink_all, cy, cx) for _, cy, cx, _ in cr]
        if not abs(bs[0] - b_u) <= B_TOL: rej['syn_b_mismatch'] += 1; continue
        _own = lab2 == v['k']; _oth = ink_all & ~_own; v['_ctx'] = {(cy, cx): ctxinfo(_oth, _own, cy, cx) for _, cy, cx, _ in cr}
        return v, [(ci, cy, cx, c, pmask[sl(cy, cx)].copy(), bb) for (ci, cy, cx, c), bb in zip(cr, bs)]
    return None, []
VSTAT = {}; WINC = {}
def cb_background(sv_, t_):   #
    import cv2 as _cv
    svf = sv_.astype(np.float32); pap_ = pap; near_ = ndi.distance_transform_edt(~(t_ >= 64)) < 8; ok = ((t_ <= 64) & ~near_ & pap_).astype(np.float32)
    def bgf(sb):
        w_ = _cv.GaussianBlur(ok, (0, 0), sb); B_ = np.empty(svf.shape, np.float32)
        for l in range(svf.shape[0]): B_[l] = _cv.GaussianBlur(svf[l] * ok, (0, 0), sb) / np.maximum(w_, 1e-3)
        return B_, w_
    B12, w12 = bgf(12.0); B36, _ = bgf(36.0); al = np.clip(w12 / .05, 0, 1)[None]; return al * B12 + (1 - al) * B36
if A.tp_variants:
    assert MODE == 'transplant' and A.tp_zero == 'replace', '--tp-variants needs --transplant --tp-zero replace'
    if any(v.startswith('gen') for v in A.tp_variants.split(',')):
        gen = load_mod('obs_gen', os.path.abspath(f'{HERE}/frozen/gen_60458c50.py')); assert md5f(f'{HERE}/frozen/gen_60458c50.py').startswith('60458c50')
        GCFG = gen.public_variant(json.load(open(A.gen_config)))
        if A.gen_bank: GCFG = dict(GCFG, bank=A.gen_bank, bank_index_md5=md5f(f'{A.gen_bank}/INDEX.json'))
        GBK = gen.Bank(GCFG['bank']); assert GBK.index_md5 == GCFG['bank_index_md5']
        _res0 = gen.residual
        def res1w(u_, cfg_, sig_):   # REFUTER-3: single weighting through the frozen compose: (R / W) is weighted once by wv
            w_ = u_['weight']; return (np.where(w_ > 0, u_['R'] / np.where(w_ > 0, w_, 1), 0) * (w_ > 0)[None]).astype(np.float32)
        GIDX = {it_['name']: i_ for i_, it_ in enumerate(GBK.items)}
for n in names:
    t0 = time.time(); wd = ALLW[n]; fold = WF[n]
    WINC.clear()
    t = np.load(f'{wd}/truth.npy').astype(np.float32); pap = np.load(f'{wd}/pap.npy').astype(bool); H, W = t.shape
    sv = np.load(f'{wd}/sv.npy'); assert sv.shape == (28, H, W) and sv.dtype == np.uint8
    near = ndi.distance_transform_edt(~(t >= 64)) < 8; ink128 = t >= 128; allow = (t <= 64) & ~near & pap
    lab2, units = unit_table(t, pap); n_all = len(units); rej = {k: 0 for k in ('border', 'other', 'syn_bank_empty', 'syn_no_place', 'syn_no_unit', 'syn_bin_mismatch', 'syn_no_crop', 'syn_b_mismatch', 'tp_no_comp', 'tp_far')}
    if REALIDX is not None:
        clab, comps = comp_label(n, H, W); units = [u for u in units if clab[u['cy'], u['cx']] > 0]
    I = sv[B_LAYERS[0]:B_LAYERS[1]].astype(np.float32).mean(0); ni = ~ink128
    ii_v, ii_n = integral(I * ni), integral(ni)
    BM = np.full((H, W), np.nan, np.float32); yy, xx = np.mgrid[C:H - C + 1, C:W - C + 1]
    BM[C:H - C + 1, C:W - C + 1] = ((ii_v[yy + C, xx + C] - ii_v[yy - C, xx + C] - ii_v[yy + C, xx - C] + ii_v[yy - C, xx - C]) /
                                     np.maximum(ii_n[yy + C, xx + C] - ii_n[yy - C, xx + C] - ii_n[yy + C, xx - C] + ii_n[yy - C, xx - C], 1)); del yy, xx
    ii_b, ii_o = integral(allow), integral(ink128)
    far = ndi.distance_transform_edt(~(t > 64)) > BLANK_EDT; far[:C] = far[H - C + 1:] = far[:, :C] = far[:, W - C + 1:] = False
    cy_, cx_ = np.nonzero(far); ok = (boxmean(ii_b, cy_, cx_) >= BLANK_MIN) & (boxmean(ii_o, cy_, cx_) <= OTHER_MAX)
    bc = np.stack([cy_[ok], cx_[ok]], 1); bcb = BM[bc[:, 0], bc[:, 1]]; bused = np.zeros(len(bc), bool); del far, cy_, cx_, ok
    rngb = rng_for('blank', n); tick('prep', t0)
    for u in units:
        st = strat(u['tmed']); t0 = time.time(); cr = unit_crops(sv, lab2, u, ink128, H, W, rej); kept = []
        _own = lab2 == u['k']; _oth = ink128 & ~_own; _ck = int(clab[u['cy'], u['cx']]) if REALIDX is not None else 0
        _comp = comps[_ck - 1]['name'] if _ck > 0 else None
        for ci, cy, cx, c in cr:
            b = bval(sv, ink128, cy, cx); MATCH['real_crops'][st] += 1
            cand = np.nonzero(~bused & (np.abs(bcb - b) <= B_TOL))[0]
            if not len(cand): MATCH['real_no_blank'][st] += 1; continue
            j = int(rngb.choice(cand)); bused[j] = True; by, bx = map(int, bc[j]); mask = ink128[sl(cy, cx)].copy()
            dr = rec('real', c, st, n, f'{n}|real|{u["k"]}', ci, cy, cx, mask, b, tmed=u['tmed'], unk=u['nink'], unr=u['nr'], comp=_comp, **ctxinfo(_oth, _own, cy, cx)); s = sl(by, bx)
            db = rec('blank', sv[:, s[0], s[1]].copy(), st, n, f'{n}|blank|{by}|{bx}', 0, by, bx, mask, bval(sv, ink128, by, bx), pair=dr['uid'])
            data.extend([dr, db]); a3_add(dr, sv); a3_add(db, sv); kept.append(dr)
        tick('real_blank', t0)
        if not kept or MODE == 'pc_only': continue
        MATCH['units'][st] += 1; b_u = kept[0]['b']; mz = allow & (np.abs(np.nan_to_num(BM, nan=-1e9) - b_u) <= B_TOL); got = None
        mzy, mzx = np.nonzero(mz); del mz
        t0 = time.time()
        if MODE == 'synth' and not A.tp_variants:
            bk = wbank(fold, n)
            if not bk.by[st]: rej['syn_bank_empty'] += 1
            else:
                def mpos(H_, W_, h, w, cfg_, rng, state):   # matched placement: halo centre on a px with |Bmap - b_unit| <= 2 (else = gen scatter)
                    for _ in range(30):
                        if not len(mzy): return
                        i = int(rng.integers(len(mzy))); yield int(mzy[i]) - h // 2, int(mzx[i]) - w // 2
                for tr in range(SYN_TRIES):
                    _gp = gen.positions; gen.positions = mpos
                    try: outv, truth, pu_, masks = gen.plant(sv, allow, bk, dict(cfg, strength_mix={st: 1.0}), rng_for('synth', n, u['k'], tr), sig, n=SYN_N)
                    finally: gen.positions = _gp
                    if not pu_: rej['syn_no_place'] += 1; continue
                    for q in pu_: assert BWIN[q['src']] != n and FOLD.get(q['seg']) == fold and q['seg'] not in RES and q['seg'] not in DEVSEGS, q
                    pm = np.zeros((H, W), bool)
                    for m in masks: pm |= m
                    v, crs = planted_crops(n, outv, truth.astype(np.float32), pm, ink128, pap, H, W, st, b_u, rej)
                    if v is not None: got = (v, crs, outv, dict(src=pu_[0]['src'], src_seg=pu_[0]['seg'], try_=tr)); break
                    del outv
        elif A.tp_variants:   # REFUTER-2: zero-distance operator decomposition, one try per variant, all variants on the same unit
            ci_ = int(clab[u['cy'], u['cx']]) - 1
            if ci_ < 0: rej['tp_no_comp'] += 1
            else:
                it = comps[ci_]
                with np.load(f'{RX_NPZ}/{it["name"]}.npz', allow_pickle=False) as z:
                    R16 = z['R']; R = R16.astype(np.float32); wgt = z['weight'].astype(np.float32); mk = z['mask']; dl = z['dil'] & (wgt > 0)
                    tv = np.where(ndi.binary_dilation(z['other'], iterations=3), 0, z['tv']).astype(np.uint8); oy, ox = int(z['y0']), int(z['x0'])
                h, w = mk.shape; y0, x0 = oy, ox
                if not (y0 + h <= H and x0 + w <= W): rej['syn_no_place'] += 1
                else:
                    VSTAT.setdefault('R_outside_wgt_nonzero', 0); VSTAT['R_outside_wgt_nonzero'] += int((R[:, ~(wgt > 0)] != 0).sum())   # (3): truncation no-op?
                    blk = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32); wv = (wgt * dl)[None].astype(np.float32); chm = np.broadcast_to(wv > 0, blk.shape)
                    if 'Bb' not in WINC:   # cbank's own background (D1 estimator + sigma-36 blend), once per window
                        WINC['Bb'] = cb_background(sv, t)
                    Bb = WINC['Bb'][:, y0:y0 + h, x0:x0 + w]
                    VSTAT.setdefault('R_vs_bank_maxerr', []).append(float(np.abs(((blk - Bb) * wgt[None])[chm] - R[chm]).max()))
                    Bt = lowpass_t(sv, dl, y0, x0, 12.0)
                    Rlp = (blk - Bt) * wgt[None] * dl[None]                         # R re-estimated against the halo-excluded low-pass (= Bt's estimator)
                    VSTAT.setdefault('R_vs_Rlp_maxerr', []).append(float(np.abs(Rlp[chm] - R[chm]).max()))
                    for var in A.tp_variants.split(','):
                        rng = rng_for('transplant', n, u['k']) if var == 'obs' else rng_for('transplant', n, u['k'], var)
                        outv = sv.copy(); info = dict(src=it['name'], src_seg=it['seg'], try_=0, var=var)
                        if var.startswith('gen'):
                            gcfg = dict(GCFG, min_allow=0.0, strength_mix={it['strength']: 1.0})
                            if 'a1' in var: gcfg['amp_match'] = 'none'
                            if 'nonm' in var: gcfg.pop('noise_match', None); gcfg.pop('snap', None)
                            GBK.by = {s_: ([GIDX[it['name']]] if s_ == it['strength'] else []) for s_ in GBK.by}
                            _gp = gen.positions; gen.positions = lambda *a_, **k_: iter([(y0 - 1, x0 - 1)])   # gen.warp pads the block by 1 px per side
                            if '1w' in var: gen.residual = res1w
                            try: outv, gtruth, pu_, masks = gen.plant(sv, allow, GBK, gcfg, rng, None, n=1)
                            finally: gen.positions = _gp; gen.residual = _res0
                            if not pu_: rej['syn_no_place'] += 1; continue
                            assert (pu_[0]['y0'], pu_[0]['x0']) == (y0 - 1, x0 - 1) and pu_[0]['src'] == it['name']
                            info.update(amp=pu_[0]['amp'], nm=pu_[0].get('nm'))
                        else:
                            Bv = Bb if 'btB' in var else Bt; Rv = Rlp if 'Rlp' in var else R
                            if 'hard' in var: wv_ = dl[None].astype(np.float32); slab = blk + wv_ * (Bv + Rv - blk)
                            elif 'tfix' in var: slab = blk + wv * (Bv - blk) + Rv                  # residual already carries the taper: weight it once
                            else: slab = blk + wv * (Bv + Rv - blk)                               # obs / gen rule (residual weighted twice)
                            sl_ = slab[chm]; ov = blk[chm]
                            if var.endswith('rint'): q = np.rint(sl_)
                            else: q = np.floor(sl_ + rng.random(int(chm.sum()), dtype=np.float32))
                            if 'keep' in var: q = np.where(np.abs(sl_ - ov) < .5, ov, q)
                            o = outv[:, y0:y0 + h, x0:x0 + w]; o[chm] = np.clip(q, 0, 255).astype(np.uint8)
                        dv = outv[:, y0:y0 + h, x0:x0 + w].astype(np.float32)[chm] - blk[chm]
                        VSTAT.setdefault('fid', []).append(dict(win=n, k=u['k'], st=st, var=var, rms=float(np.sqrt((dv ** 2).mean())), mean=float(dv.mean()), frac_changed=float((dv != 0).mean())))
                        tp = np.zeros((H, W), np.float32); tp[y0:y0 + h, x0:x0 + w] = np.where(dl, tv, 0); pm = np.zeros((H, W), bool); pm[y0:y0 + h, x0:x0 + w] = mk
                        v, crs = planted_crops(n, outv, tp, pm, ink128, pap, H, W, st, b_u, rej, pick=(u['cy'], u['cx']))
                        if v is None: VSTAT.setdefault('fail', {}).setdefault(var, 0); VSTAT['fail'][var] += 1; del outv; continue
                        for ci, cy, cx, c, pmk, bb in crs:
                            d = rec('synth', c, st, n, f'{n}|syn|{u["k"]}|{v["k"]}|{var}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u["k"]}', unk=v['nink'], unr=v['nr'], **v['_ctx'][(cy, cx)], **info)
                            data.append(d); a3_add(d, outv)
                        a3_flush(); del outv
        else:   # transplant: the unit's own component, re-planted in its own window at a matched spot
            ci_ = int(clab[u['cy'], u['cx']]) - 1
            if ci_ < 0: rej['tp_no_comp'] += 1
            else:
                it = comps[ci_]
                with np.load(f'{RX_NPZ}/{it["name"]}.npz', allow_pickle=False) as z:
                    R = z['R'].astype(np.float32); wgt = z['weight'].astype(np.float32); mk = z['mask']; dl = z['dil'] & (wgt > 0)
                    tv = np.where(ndi.binary_dilation(z['other'], iterations=3), 0, z['tv']).astype(np.uint8); oy, ox = int(z['y0']), int(z['x0'])
                R *= (wgt > 0)[None]; h, w = mk.shape; rng = rng_for('transplant', n, u['k'])
                for tr in range(TP_TRIES):
                    pos = None
                    if A.tp_zero != 'off' and oy + h <= H and ox + w <= W: pos = (oy, ox)   # REFUTER: zero-distance (own position)
                    for _ in range((TP_POS if len(mzy) else 0) if A.tp_zero == 'off' else 0):
                        i = int(rng.integers(len(mzy))); y0, x0 = int(mzy[i]) - (u['cy'] - oy), int(mzx[i]) - (u['cx'] - ox)
                        if 0 <= y0 and 0 <= x0 and y0 + h <= H and x0 + w <= W and allow[y0:y0 + h, x0:x0 + w][dl].mean() >= .98: pos = (y0, x0); break
                    if pos is None: rej['syn_no_place'] += 1; break
                    y0, x0 = pos; outv = sv.copy()
                    if A.tp_zero == 'identity': slab = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32); ch = np.zeros(slab.shape, bool)   # REFUTER: no change
                    elif A.tp_compose == 'replace1w':   # REFUTER-3: single weighting (R already carries W)
                        blk = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32); wv = (wgt * dl)[None].astype(np.float32)
                        slab = blk + wv * (lowpass_t(sv, dl, y0, x0, 12.0) - blk) + R; ch = np.broadcast_to(wv > 0, slab.shape)
                    elif A.tp_compose == 'replace':   # v3: target texture under the tapered halo -> target low-pass (sigma 12, halo excluded) + R
                        blk = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32); wv = (wgt * dl)[None].astype(np.float32)
                        slab = blk + wv * (lowpass_t(sv, dl, y0, x0, 12.0) + R - blk); ch = np.broadcast_to(wv > 0, slab.shape)
                    else:
                        slab = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32) + R; ch = R != 0
                    q = np.floor(slab[ch] + rng.random(int(ch.sum()), dtype=np.float32)); o = outv[:, y0:y0 + h, x0:x0 + w]; o[ch] = np.clip(q, 0, 255).astype(np.uint8)
                    tp = np.zeros((H, W), np.float32); tp[y0:y0 + h, x0:x0 + w] = np.where(dl, tv, 0); pm = np.zeros((H, W), bool); pm[y0:y0 + h, x0:x0 + w] = mk
                    v, crs = planted_crops(n, outv, tp, pm, ink128, pap, H, W, st, b_u, rej, pick=(u['cy'] - oy + y0, u['cx'] - ox + x0))
                    if v is not None: got = (v, crs, outv, dict(src=it['name'], src_seg=it['seg'], try_=tr, clipped=int(((q < 0) | (q > 255)).sum()))); break
                    del outv
        if A.tp_variants: pass
        elif got is None: MATCH['units_no_synth'][st] += 1
        else:
            v, crs, outv, info = got
            for ci, cy, cx, c, pmk, bb in crs:
                d = rec('synth', c, st, n, f'{n}|syn|{u["k"]}|{v["k"]}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u["k"]}', unk=v['nink'], unr=v['nr'], **v['_ctx'][(cy, cx)], **info)
                data.append(d); a3_add(d, outv)
            a3_flush(); del outv
        tick('synth' if MODE == 'synth' else 'transplant', t0)
    a3_flush(); REJ[n] = dict(units=n_all, units_after_real_index=len(units), blank_candidates=int(len(bc)), **rej)
    del sv, I, BM, ii_v, ii_n, ii_b, ii_o, t; rss_check('window')
assert all('_a3' in d for d in data)
COUNTS = {k: {st: sum(d['kind'] == k and d['st'] == st for d in data) for st in BINS} for k in ('real', 'synth', 'blank')}
UCOUNTS = {k: {st: len({d['uid'] for d in data if d['kind'] == k and d['st'] == st}) for st in BINS} for k in ('real', 'synth', 'blank')}
CENTRE_MD5 = md5s(json.dumps(sorted([d['kind'], d['win'], d['uid'], int(d['ci']), d['_cy'], d['_cx'], d['st']] for d in data)))
_h = hashlib.md5()
for d in sorted(data, key=lambda d: (d['kind'], d['win'], d['uid'], int(d['ci']))): _h.update(d['x'].tobytes())
CROP_MD5 = _h.hexdigest()
if A.expect_centre_md5: assert CENTRE_MD5 == A.expect_centre_md5, f'crop centre md5 {CENTRE_MD5} != expected'
R1OUT = None; R1CHK = None
if A.r1_out:
    R1OUT = json.load(open(A.r1_out)); pv = R1OUT['provenance']
    if not A.dry: assert R1OUT['status'] == 'RESULT' and not pv['dry'], 'r1 OUT is not a RESULT'
    assert pv['split_tag'] == A.split_tag and pv['windows'] == names, 'r1 OUT: different split tag / windows'
    if MODE == 'synth': assert pv['shipping_config_md5'] == gen.cfg_md5(SHIP) and pv['bank_index_md5'] == BANK_INDEX_MD5 and pv['gen_py_md5'] == md5f(A.gen)
    R1CHK = dict(r1_py_md5=pv['r1_py_md5'], counts_equal=R1OUT['counts'] == COUNTS, unit_counts_equal=R1OUT['unit_counts'] == UCOUNTS,
                 centre_md5_equal=(R1OUT.get('crop_set', {}).get('centre_md5') == CENTRE_MD5) if 'crop_set' in R1OUT else None)
    if 'crop_set' in R1OUT: assert R1CHK['centre_md5_equal'], 'crop centres differ from the r1 OUT (v2 crop_set.centre_md5)'

# ---------------- fit / score ----------------
def weights(ds):   #
    w = np.zeros(len(ds))
    for b in BINS:
        for y in (0, 1):
            ix = [i for i, d in enumerate(ds) if d['st'] == b and (d['kind'] == 'real') == y]; nb = sum(d['st'] == b for d in ds)
            if ix: w[ix] = nb / (2. * len(ix))
    return w / w.mean()
def fit_lr(Xtr, wtr, ytr, Xte, lam=LAM, iters=50):
    med = np.nanmedian(Xtr, 0) if np.isnan(Xtr).any() else np.zeros(Xtr.shape[1]); med = np.where(np.isnan(med), 0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; X, Xt = (Xtr - mu) / sd, (Xte - mu) / sd
    X = np.hstack([X, np.ones((len(X), 1))]); Xt = np.hstack([Xt, np.ones((len(Xt), 1))]); b = np.zeros(X.shape[1]); reg = lam * np.eye(X.shape[1]); reg[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b)); gr = X.T @ (wtr * (p - ytr)) / len(ytr) + reg @ b; Hs = (X * (wtr * p * (1 - p))[:, None]).T @ X / len(ytr) + reg
        b -= np.linalg.solve(Hs + 1e-9 * np.eye(len(b)), gr)
    return Xt @ b
def fit_cho(Xtr, wtr, ytr, Xte):
    mu = [np.average(Xtr[ytr == y], 0, wtr[ytr == y]) for y in (0, 1)]
    S = sum(np.cov(Xtr[ytr == y].T, aweights=wtr[ytr == y], bias=True) for y in (0, 1)) / 2
    S = (1 - SHRINK) * S + SHRINK * np.diag(np.diag(S)); return Xte @ np.linalg.solve(S + 1e-12 * np.eye(len(S)), mu[1] - mu[0])
FOLDA = np.array([d['fold'] for d in data]); KIND = np.array([d['kind'] for d in data]); ST = np.array([d['st'] for d in data]); SEGA = np.array([d['seg'] for d in data])
def run_obs(F, fit, task):
    neg = 'blank' if task == 'pc' else 'synth'; sc = np.full(len(data), np.nan)
    for held in (0, 1):
        tri = np.nonzero((FOLDA != held) & np.isin(KIND, ['real', neg]))[0]; tei = np.nonzero((FOLDA == held) & (np.isin(KIND, ['real', neg]) | (task == 'pc')))[0]
        if not len(tri) or not len(tei) or len(set(KIND[tri])) < 2: continue
        sc[tei] = fit(F[tri].astype(np.float64), weights([data[i] for i in tri]), (KIND[tri] == 'real').astype(float), F[tei].astype(np.float64))
    return sc
def auc(pos, neg):
    if not len(pos) or not len(neg): return None
    r = rankdata(np.concatenate([pos, neg])); return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
BOOT_SEGS = sorted(set(SEGA.tolist())); _br = np.random.default_rng(zlib.crc32(f'PAINTERS-OBS-boot|{A.split_tag}'.encode()))
DRAWS = [_br.integers(len(BOOT_SEGS), size=len(BOOT_SEGS)) for _ in range(N_BOOT)]
def pair_auc(sc, st, pk, nk, extra=None):
    ok = (ST == st) & ~np.isnan(sc) & (True if extra is None else extra); return auc(sc[ok & (KIND == pk)], sc[ok & (KIND == nk)])
def boot(sc, st, pairs):
    kinds = {k for p in pairs for k in p}; ix = {k: {s: np.nonzero((SEGA == s) & (ST == st) & (KIND == k) & ~np.isnan(sc))[0] for s in BOOT_SEGS} for k in kinds}
    out = np.full((N_BOOT, len(pairs)), np.nan)
    for r, dr in enumerate(DRAWS):
        segs = [BOOT_SEGS[i] for i in dr]
        for j, (pk, nk) in enumerate(pairs):
            a = auc(sc[np.concatenate([ix[pk][s] for s in segs])], sc[np.concatenate([ix[nk][s] for s in segs])]); out[r, j] = np.nan if a is None else a
    return out
def ci(v):
    v = v[~np.isnan(v)]; return dict(lo=float(np.percentile(v, 2.5)), hi=float(np.percentile(v, 97.5)), n_valid=int(len(v))) if len(v) else None
def obs_report(sc_pc, sc_rs):
    out = {}
    for st in BINS:
        bp = boot(sc_pc, st, [('real', 'blank'), ('synth', 'blank')]); br = boot(sc_rs, st, [('real', 'synth')]) if sc_rs is not None else None
        rs = None if sc_rs is None else pair_auc(sc_rs, st, 'real', 'synth')
        out[st] = dict(pc_auc=pair_auc(sc_pc, st, 'real', 'blank'), syn_vs_blank_auc=pair_auc(sc_pc, st, 'synth', 'blank'), real_vs_syn_auc=rs,
                       pc_auc_per_fold={h: pair_auc(sc_pc, st, 'real', 'blank', FOLDA == h) for h in (0, 1)},
                       real_vs_syn_auc_per_fold=None if sc_rs is None else {h: pair_auc(sc_rs, st, 'real', 'synth', FOLDA == h) for h in (0, 1)},
                       pc_ci95=ci(bp[:, 0]), syn_vs_blank_ci95=ci(bp[:, 1]), real_vs_syn_ci95=None if br is None else ci(br[:, 0]),
                       diff_syn_minus_real_vs_blank_ci95=ci(bp[:, 1] - bp[:, 0]))
    return out
HAS_SYN = MODE != 'pc_only'
F_A3 = np.stack([d['_a3'] for d in data]) if data else np.zeros((0, 12))
_yy, _xx = np.mgrid[0:64, 0:64] - 31.5; _r2 = _yy ** 2 + _xx ** 2
LG = np.stack([np.sqrt(2) / LG_A * np.exp(-np.pi * _r2 / LG_A ** 2) * eval_laguerre(j, 2 * np.pi * _r2 / LG_A ** 2) for j in range(LG_N)]).reshape(LG_N, -1)
F_CHO = np.stack([np.concatenate([LG @ (d['x'][a:b].astype(np.float64).mean(0) / 255.).ravel() for a, b in BANDS]) for d in data])
t0 = time.time()
OBS = dict(argus3_probe=obs_report(run_obs(F_A3, lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2]))), 'pc'), run_obs(F_A3, lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2]))), 'rs') if HAS_SYN else None),
           cho=obs_report(run_obs(F_CHO, fit_cho, 'pc'), run_obs(F_CHO, fit_cho, 'rs') if HAS_SYN else None))
tick('observers', t0)
if R1OUT is not None:
    OBS['cnn_frozen'] = {st: dict(pc_auc=R1OUT['bins'][st]['pc_auc'], syn_vs_blank_auc=None, real_vs_syn_auc=R1OUT['bins'][st]['r1_auc'],
                                  pc_ci95=R1OUT['bins'][st]['pc_ci95_segment_bootstrap'], syn_vs_blank_ci95=None,
                                  real_vs_syn_ci95=R1OUT['bins'][st]['r1_ci95_segment_bootstrap'], diff_syn_minus_real_vs_blank_ci95=None,
                                  source='r1 OUT.json (frozen CNN, not re-trained; r1 crop set, not background-matched); syn_vs_blank unavailable') for st in BINS}

# ---------------- forensic cues ----------------
RB = np.array([1 / 16, 1 / 8, 1 / 4, 3 / 8, .5 + 1e-9]); FR = np.hypot(np.fft.fftfreq(64)[:, None], np.fft.fftfreq(64)[None])
RBI = [(FR >= RB[k]) & (FR < RB[k + 1]) for k in range(4)]; LFC = np.log([np.sqrt(RB[k] * min(RB[k + 1], .5)) for k in range(4)])
def cue_row(x, m):
    if m.sum() < 5: return [np.nan] * 6
    ring = ndi.binary_dilation(m, iterations=6) & ~ndi.binary_dilation(m, iterations=2)
    if ring.sum() < 5: return [np.nan] * 6
    xf = x.astype(np.float32); xl = xf[CUE_L]
    dog = ndi.gaussian_filter(xl, (0, 1, 1)) - ndi.gaussian_filter(xl, (0, 3, 3))
    bp = float(np.log(dog[:, m].std(1).mean() / max(dog[:, ring].std(1).mean(), 1e-9)))
    v = x[CUE_L][:, m].ravel(); h = np.bincount(v, minlength=256)[int(v.min()):int(v.max()) + 1]; eb = float((h == 0).sum())
    gy, gx = np.gradient(xl, axis=(1, 2)); edge = ndi.binary_dilation(m, iterations=1) & ~ndi.binary_erosion(m, iterations=1)
    eg = float(np.hypot(gy, gx)[:, edge].mean()) if edge.any() else np.nan
    win = ndi.gaussian_filter(ndi.binary_dilation(m, iterations=3).astype(np.float32), 1)
    hp = (xl - ndi.gaussian_filter(xl, (0, 2, 2))) * win[None]; P = (np.abs(np.fft.fft2(hp)) ** 2).mean(0) / max(float((win ** 2).sum()), 1e-9)
    lp = np.log(np.array([P[b].mean() for b in RBI]) + 1e-12)
    return [bp, eb, eg, float(np.polyfit(LFC, lp, 1)[0]), float(lp.mean()), float(np.argmax(xf[:, m].mean(1) - xf[:, ring].mean(1)))]
CUES = dict(bp_noise_ratio=[0], empty_bins=[1], edge_grad=[2], hp_nps=[3, 4], depth_of_max=[5]); CUE_OUT = None
if HAS_SYN:
    t0 = time.time(); F_CUE = np.array([cue_row(d['x'], d['_mask']) for d in data], np.float64); CUE_OUT = {}
    for name, cols in CUES.items():
        sc = run_obs(F_CUE[:, cols], fit_lr, 'rs'); CUE_OUT[name] = {}
        for st in BINS:
            a = pair_auc(sc, st, 'real', 'synth')
            CUE_OUT[name][st] = dict(auc=a, auc_sym=None if a is None else max(a, 1 - a), ci95_report_only=ci(boot(sc, st, [('real', 'synth')])[:, 0]),
                                     n_nan_rows={k: int(np.isnan(F_CUE[(ST == st) & (KIND == k)][:, cols]).any(1).sum()) for k in ('real', 'synth', 'blank')})
    tick('cues', t0)

# ---------------- verdicts ----------------
PRIMARY = {}
for st in BINS:
    o = OBS['argus3_probe'][st]; pc, rs = o['pc_auc'], o['real_vs_syn_auc']; readable = pc is not None and pc >= PC_MIN
    if not readable: v = 'UNREADABLE (PC < .85)' if pc is not None else 'UNREADABLE (no PC data)'
    elif not HAS_SYN: v = 'PC ONLY (no synthetic side)'
    elif rs is None: v = 'NO R1 DATA'
    else: v = 'PASS' if rs <= PASS_MAX else ('ITERATE' if rs <= ITER_MAX else 'FAIL')
    if MODE == 'transplant' and readable and rs is not None: v = 'TRANSPLANT CALIBRATION (not a generator verdict): ' + v
    if A.dry: v = 'DRY (not a result): ' + v
    PRIMARY[st] = dict(judge='argus3_probe', pc_auc=pc, real_vs_syn_auc=rs, readable=readable, verdict=v)
def decide(st='faint'):
    order = [o for o in ('cnn_frozen', 'argus3_probe', 'cho') if o in OBS]; pcs = {o: OBS[o][st]['pc_auc'] for o in order}
    D = dict(bin=st, observers_available=order, pc_auc=pcs, substitute_triggered=not any(v is not None and v >= PC_MIN for v in pcs.values()))
    if not HAS_SYN: return dict(D, decision=None, reason='no synthetic side in this mode')
    cand = [o for o in order if pcs[o] is not None]
    if not cand: return dict(D, best=None, decision='UNJUDGEABLE', reason='no observer has a PC AUC')
    best = max(cand, key=lambda o: (pcs[o], -order.index(o))); B = OBS[best][st]; lo = (B['pc_ci95'] or {}).get('lo'); floor = lo is not None and lo >= FLOOR_LO
    D.update(best=best, floor=dict(pc_ci95_lo=lo, ok=floor, rule='best pc CI lower bound >= .60'))
    if not floor: return dict(D, decision='UNJUDGEABLE', reason='floor not met; (a)-(c) not read')
    dci = B['diff_syn_minus_real_vs_blank_ci95']; a_ok = None if dci is None else bool(-EQ_MARGIN <= dci['lo'] and dci['hi'] <= EQ_MARGIN)
    b_ok = None if B['real_vs_syn_auc'] is None else bool(B['real_vs_syn_auc'] <= RS_MAX)
    cs = {k: v[st]['auc_sym'] for k, v in CUE_OUT.items()}; c_ok = None if any(v is None for v in cs.values()) else bool(max(cs.values()) <= CUE_MAX)
    D['criteria'] = dict(a=dict(diff_ci95=dci, ok=a_ok, rule='paired CI of syn_vs_blank - real_vs_blank inside [-.05, .05]'),
                         b=dict(real_vs_syn_auc=B['real_vs_syn_auc'], ok=b_ok, rule='<= .58'),
                         c=dict(cue_auc_sym=cs, ok=c_ok, rule='every cue max(AUC, 1-AUC) <= .60'))
    oks = [a_ok, b_ok, c_ok]
    if any(v is False for v in oks): return dict(D, decision='FAIL', reason='an evaluable criterion fails')
    if all(v is True for v in oks): return dict(D, decision='PASS', reason='floor, (a), (b), (c) met')
    return dict(D, decision=None, reason='BLOCKED: a criterion is not evaluable (e.g. (a) for cnn_frozen: no syn-vs-blank in r1 output)')
label = ('the checker ACCEPTED (--accepted)' if A.accepted else 'PENDING the checker acceptance') + (' | transplant calibration, not a generator verdict' if MODE == 'transplant' else '')
if A.dry: label = 'DRY (not a result; no AUC / decision may be reported) | ' + label
def side(ds):
    return dict(n=len(ds), n_units=len({d['uid'] for d in ds}), mean_b=float(np.nanmean([d['b'] for d in ds])) if ds else None,
                mean_int=float(np.mean([d['x'].mean() for d in ds])) if ds else None, n_segments=len({d['seg'] for d in ds}), n_windows=len({d['win'] for d in ds}))
RESULT = dict(
    status='DRY - NOT A RESULT (smoke test only; no AUC here may be reported or used)' if A.dry else 'RESULT', mode=MODE,
    primary_r1=PRIMARY, faint_substitute=dict(label=label, **decide()), observers=OBS, cues_real_vs_synth=CUE_OUT,
    crop_set=dict(counts=COUNTS, unit_counts=UCOUNTS, centre_md5=CENTRE_MD5, crop_bytes_md5=CROP_MD5, matching=MATCH, per_window=REJ, r1_out_check=R1CHK,
                  sides={st: {k: side([d for d in data if d['kind'] == k and d['st'] == st]) for k in ('real', 'synth', 'blank')} for st in BINS}),
    provenance=dict(obs_py_md5=md5f(os.path.abspath(__file__)), crop_code_from_r1_md5=R1_MD5, a3k0_py_md5=A3K0_MD5, split_tag=A.split_tag,
                    fold_seed=f'READERWORK8-R1|{A.split_tag}', folds=FOLD, windows=names, window_list_md5=md5s('\n'.join(names)), d_final_reserve_md5=LIST_f10,
                    unitscore_md5=md5f(f'{READERWORK_DS}/unitscore.py'), p5_cuts=CUTS, real_index_md5=REALIDX_MD5 if A.real_index else None,
                    gen_py_md5=md5f(A.gen) if MODE == 'synth' else None, gen_version=gen.GEN_VERSION if MODE == 'synth' else None,
                    shipping_config_md5=gen.cfg_md5(SHIP) if MODE == 'synth' else None, config_file_md5=md5f(A.config) if MODE == 'synth' else None,
                    public_variant_md5=gen.cfg_md5(cfg) if MODE == 'synth' else None, bank_index_md5=BANK_INDEX_MD5 if MODE == 'synth' else None,
                    sig_md5=md5f(A.sig) if MODE == 'synth' else None, dry=A.dry, accepted=A.accepted, torch=torch.__version__, numpy=np.__version__),
    design=dict(b='mean SV layers 6..21 over non-ink px of the 64x64 crop', b_tol=B_TOL, syn_tries=SYN_TRIES, tp_tries=TP_TRIES,
                probe=dict(context=CTX, layers='6..22', norm='a3k0.norm per context', batch=A3_BATCH, C=C_A3, lam='1/(C n_train)', n_features=int(F_A3.shape[1]), feature_names=A3_FEATURES,
                           features='v2: sigmoid map P and cv2 blur(P, 1.5): c32 mean/max/p90/p75, c64 mean/p90 (12)'),
                cho=dict(bands=BANDS, lg_a=LG_A, lg_n=LG_N, shrink=SHRINK), cues=CUES, n_boot=N_BOOT, boot_seed=f'PAINTERS-OBS-boot|{A.split_tag}',
                thresholds=dict(pc_min=PC_MIN, pass_max=PASS_MAX, iter_max=ITER_MAX, floor_lo=FLOOR_LO, eq_margin=EQ_MARGIN, rs_max=RS_MAX, cue_max=CUE_MAX),
                blank_mask='mask of the matched real crop'))
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
_txt = json.dumps(RESULT, indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
with open(A.out, 'w') as _f: _f.write(_txt)
TIM['total'] = time.time() - T0; rss_check('end')
json.dump(dict(timings_s={k: round(v, 2) for k, v in TIM.items()}, peak_rss_gb=RSS, n_crops=len(data), out_md5=md5f(A.out)),
          open(A.out[:-5] + '.timing.json' if A.out.endswith('.json') else A.out + '.timing.json', 'w'), indent=1)
print('OBS', RESULT['status'], MODE, 'counts', json.dumps(COUNTS), 'match', json.dumps(MATCH), 'centre_md5', CENTRE_MD5,
      'timings', json.dumps({k: round(v, 1) for k, v in TIM.items()}), 'rss', RSS.get('end'), flush=True)

# ---------------- DIAG dump (added) ----------------
_lr = lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2])))
SC_PC = run_obs(F_A3, _lr, 'pc'); SC_RS = run_obs(F_A3, _lr, 'rs')
KEYS = ('kind', 'st', 'seg', 'win', 'fold', 'uid', 'ci', '_cy', '_cx', 'b', 'tmed', 'unk', 'unr', 'comp', 'src', 'src_seg', 'own', 'oth64', 'oth128', 'oth256', 'Pctx256', 'real_uid', 'pair', 'try_', 'var', 'amp', 'nm')
rows = []
for i, d in enumerate(data):
    r = {k: d.get(k) for k in KEYS}; r['a3'] = [float(v) for v in d['_a3']]; r['sc_pc'] = None if np.isnan(SC_PC[i]) else float(SC_PC[i])
    r['sc_rs'] = None if np.isnan(SC_RS[i]) else float(SC_RS[i]); r['mask_frac'] = float(d['_mask'].mean()); rows.append(r)
_b = A.out[:-5] if A.out.endswith('.json') else A.out
json.dump(dict(obs_out=A.out, a3_features=A3_FEATURES, rows=rows), open(_b + '.percrop.json', 'w'), default=lambda o: o.item() if hasattr(o, 'item') else str(o))
np.savez_compressed(_b + '.P128.npz', P=np.stack([d['_P128'] for d in data]))
print('DIAG dump', len(rows), flush=True)
json.dump(VSTAT, open(_b + '.vstat.json', 'w'))
