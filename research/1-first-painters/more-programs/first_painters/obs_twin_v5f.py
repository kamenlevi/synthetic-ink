"""the painter lab R1 v2 judges, obs_v5d.py v5d = obs_v5c.py (md5 0dbfa4ff, NOT edited) + ONLY this change (the checker the test rules-12-15 07:34, LOG_EXT2 1704):
  SUBSTITUTE CRITERION (c) = RAW AND CROSS-FIT: (c) passes only if EVERY one of the 6 scalars has BOTH raw auc_sym <= .60 AND cross-fit auc_sym
    <= .60. hp_nps's slope and level count separately; its cross-fit exists only as one 2-feature fit, so that cue value is applied to both.
    UNEVALUABLE (ok = None, reasons in criteria.c.unevaluable_why; never a pass) if any raw or cross-fit value is missing, or if the cross-fit
    left any of the bin's real / synth crops unscored (a fold that could not be fitted; the pooled AUC would silently cover one fold only).
    Values > .60 are listed in criteria.c.failing also when the bin is unevaluable.
v5c header follows (its "raw decides, cross-fit report-only" rule, then pending, is superseded by the test rules above).
obs_v5c.py v5c = obs_v5b.py (md5 c990676c, NOT edited) + ONLY this change:
  SUBSTITUTE CRITERION (c) ON RAW CUES: the v4 cue AUCs are cross-fit with training pooled over bins, so the two fold models can carry opposite
    directions (e.g. set by another bin) and a bin's consistent effect partly cancels when the folds are pooled. Converse limit of the raw
    AUC: an effect whose SIGN differs between segments cancels in the raw value but not in the cross-fit one (kept, report-only). (c) now uses auc_sym = max(AUC, 1 - AUC) of each raw scalar cue, pooled over the bin's real vs synthetic crops, no
    fitted direction; threshold .60 unchanged. The 2-feature cue hp_nps has no single raw scalar, so its slope and mean level are tested
    separately: 6 scalars (5 cues), all must be <= .60. NaN rows are left out and counted. New key cues_raw_real_vs_synth, with a report-only
    segment-block 95 % CI of the raw (directional) AUC (v4's draws). The cross-fit values stay in cues_real_vs_synth, and v5b's (c) in
    criteria.c_v5b_crossfit_report_only, both report-only.
  Per-crop cue values: sidecar <OUT>.percrop_cues.json (all crops, data order, NaN = null); its name and md5 are in percrop_cues.
v5b header follows.
obs_v5b.py v5b = obs_v5.py (md5 8dfe4472, NOT edited) + ONLY the 2 fixes the checker required (LOG_EXT2 1694) + 1 flag OFF by default:
  FIX 1 --tp-gen-md5 H and --tp-config-md5 H2 (both REQUIRED with --tp-gen): assert md5(file G) == H and gen.cfg_md5(C) == H2 (shipping-config md5,
    as gen.cfg_md5 / the freeze records it); both in transplant_gen.
  FIX 2 SECONDARY VETO in code. test rules text (checks/work/ext2/PAINTERS_FILEDS_1215.txt md5 0c989372, line 17, 22:33 Proposal-2
    test rules, amendment (1)): "SECONDARY VETO: in any bin where a secondary judge (frozen small CNN or CHO) itself reaches PC >= .85, its
    real-vs-synthetic AUC > .70 is a FAIL for that bin regardless of the primary." Same rule restated at line 19 (23:23, correction (a)) and
    line 11 (00:03 mid test rules, condition (1): substitute bins carry the veto too). Implemented: secondaries = cho (always) and cnn_frozen
    (when --r1-out is given); veto fires in a bin iff a secondary's point PC >= .85 AND its point real-vs-synth AUC > .70. STRICTEST READING
    where the text leaves room: point estimates (not CI bounds) for both PC and AUC; applies to EVERY bin and both rules (original R1 and
    substitute), and to a secondary that is also the substitute's 'best' observer; a missing secondary number = no veto from that judge
    (reported). Direction: literal one-sided AUC > .70 (as the primary's .60 / .70 thresholds); max(AUC, 1 - AUC) is reported beside it,
    report-only. The veto is in primary_r1[bin] (secondary_veto + verdict prefix 'FAIL (secondary veto)'), in substitute_by_bin / faint_
    substitute (decision FAIL) and in the new verdict_by_bin (rule = original R1 if argus3 PC >= .85 else substitute; veto overrides to FAIL).
  FLAG --blank-v2 (default OFF; PENDING the checker; off = v5 byte for byte apart from new report keys): blank rng seed = crc32('OBS|BLANK|<split
    tag>|<window>') (independent of config seed and mode); k = 3 b-matched blanks per real crop drawn without replacement (window-wide, as v4;
    fewer if unavailable, counted in matching.real_short_blank / blank_shortfall; none = real crop dropped as v4); all blanks pooled on the blank side of every AUC
    and of every observer's training (r1 class-balance weights already equalise class mass per bin); same segment-block bootstrap.
  New report key crop_set.blank_centre_md5 (blank records only) in all modes.
v5 header follows.
obs_v5.py v5 = obs.py v4 (md5 90dff6d1, NOT edited) + ONLY the two the checker-accepted round-5 amendments:
  A (the checker 1690) LEAK GATE THROUGH THE FROZEN GENERATOR: new --tp-gen G --tp-config C (with --transplant). The unit's OWN --real-index bank
    component (same clab / comps lookup as v4) is re-planted by G's gen.plant(cfg = gen.public_variant(C), strength_mix {bin: 1}, n = 1) with a
    one-component bank (gen.Bank(<real-index dir>, exclude = reserved; own window NOT excluded), per unit bk.by = {bin: [that component]}).
    gen.positions is swapped (as synth mode's mpos) for <= 200 seeded draws of a matched px (allow, |Bmap - b_u| <= 2): top-left = px minus the
    unit's ridge centroid mapped through the warp (gen.warp wrapped only to read its geo / warped dil); gen's own bounds / min_allow / used
    checks apply; noise recolouring, snap, gain, composition all from C. pick = the mapped centroid if the warp is an identity (rot 0, no
    rot90 / flip, sx = sy = 1), else the planted-mask centroid (recorded: pick_rule). K independent successful placements per unit (strong 4,
    mid / faint 2; own rng each, <= 12 tries each; own synth records, same real_uid); then per bin, if synth crops > real crops, synth records
    are subsampled to the real crop count (seeded) BEFORE any statistic (features live on the records, so they drop with them).
    Transplant mode (both variants) adds component-block bootstrap CIs (resample real units; a unit's real crops, matched blanks and all its K
    placements move together) next to v4's segment-block CIs, and a leak_gate block (argus3 real-vs-transplant <= .60, threshold unchanged).
    Without --tp-gen, --transplant is v4's code path unchanged.
  B (the checker 1687) SUBSTITUTE CRITERION (a) -> TOST: paired 90 % CI (same segment-block draws, percentiles 5 / 95) of syn_vs_blank - real_vs_blank
    inside [-.10, +.10]. (b) <= .58, (c) cues <= .60, floor, trigger unchanged; v4's 95 % +-.05 (a) kept as report-only (criteria.a_v4_report_only).
    decide() is reported per bin (substitute_by_bin; applies = triggered and floor met) besides v4's faint_substitute key; bins with PC >= .85
    keep the original R1 (primary_r1, unchanged).
  Everything else (crops, matching, synth mode, observers, cues, folds, seeds, thresholds) is v4 byte for byte; new report keys only.
v4 header follows.
obs.py v4 (= v3 code/obs_v3.py ac660c28 + ONLY: D1b TRAIN windows accepted (role D1 or D1b, split TRAIN, reserve / DEV refused as before)); v3 (= v2 code/obs_v2.py 7b7c65cd + ONLY --tp-compose {add,replace} for --transplant, replace = gen.py compose rule; default add = v2) (v1 = code/obs_v1.py md5 95042a7e; v2 changes ONLY the argus3 probe features + its fixed C) (the lead 22:5x scope; the checker faint-bin amendments 1-5): argus3-feature probe = PRIMARY R1 judge for ALL bins, plus a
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

  | (--bank B --sig S --config C --gen G)] [--r1-out R1OUT.json] [--expect-centre-md5 H] [--accepted]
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
TOST_MARGIN, TOST_PCT = .10, (5.0, 95.0)                                       # v5 (the checker 1687): (a) = paired 90 % CI inside [-.10, +.10]
TP_K, LEAK_MAX = dict(faint=2, mid=2, strong=4), .60                           # v5 (the checker 1690): placements per unit; leak threshold (unchanged)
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
ap.add_argument('--tp-compose', default='add', choices=['add', 'replace'])   # v3: transplant composition (replace = gen.py compose 'replace' rule)
ap.add_argument('--tp-gen'); ap.add_argument('--tp-config')                  # v5: transplant through the frozen generator
ap.add_argument('--tp-gen-md5'); ap.add_argument('--tp-config-md5')          # v5b fix 1
ap.add_argument('--blank-v2', action='store_true')                            # v5b flag (default OFF, pending the checker)
ap.add_argument('--folds-json', help="JSON with fold_of_segment {segment: 0 | 1}: replaces the shuffled fold assignment (nothing else)")
ap.add_argument('--purge-source', action='store_true', help='LOO-group pass: no training crop may share an overlap group with the scored crop, by background or by source letter')
ap.add_argument('--record-placements', action='store_true', help='ink run of the pair: --out gets the accepted placements; stops before features and statistics')
ap.add_argument('--replay-placements', help='placements file of the ink run: plant exactly those, no own acceptance test')
A = ap.parse_args()
assert not A.purge_source or A.folds_json, '--purge-source needs --folds-json'
assert A.dry or not A.folds_json or A.purge_source or getattr(A, 'record_placements', False), 'REFUSED: a judging run with --folds-json needs --purge-source (the judge the test rulese1a67)'
TPG = A.tp_gen is not None
assert (A.tp_gen is None) == (A.tp_config is None), 'v5: --tp-gen and --tp-config go together'
if TPG: assert A.transplant, 'v5: --tp-gen / --tp-config need --transplant'
if TPG: assert A.tp_gen_md5 and A.tp_config_md5, 'v5b: --tp-gen needs --tp-gen-md5 and --tp-config-md5'
assert not (A.pc_only and A.transplant), '--pc-only and --transplant are exclusive'
MODE = 'pc_only' if A.pc_only else ('transplant' if A.transplant else 'synth')
if MODE == 'synth': assert all((A.bank, A.sig, A.config, A.gen)), 'synth mode needs --bank --sig --config --gen'
assert not (A.record_placements and A.replay_placements) and (MODE == 'synth' or not (A.record_placements or A.replay_placements)), 'record / replay: synth mode, one of them'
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
if TPG: gen = load_mod('obs_gen', os.path.abspath(A.tp_gen))                 # v5: this process's module copy only (G is not edited)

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
FOLD = {s: i % 2 for i, s in enumerate(_s)}; FJ_MD5 = None; GROUP = None; FJ_FOLD = None
if A.folds_json:
    _fj = open(A.folds_json, 'rb').read(); FJ_MD5 = hashlib.md5(_fj).hexdigest(); _fg = json.loads(_fj)['groups']; _fj = json.loads(_fj)['fold_of_segment']; FJ_FOLD = dict(_fj); GROUP = {s: g for g, ss in _fg.items() for s in ss}
    assert sum(map(len, _fg.values())) == len(GROUP) and all(s in GROUP for s in SEGS) and all(len({_fj[s] for s in ss}) == 1 for ss in _fg.values()), 'groups: every segment in one group, every group in one fold'
    _ms = [s for s in SEGS if s not in _fj]; assert not _ms, f'--folds-json lacks segments {_ms}'; FOLD = {s: _fj[s] for s in SEGS}; assert all(type(v) is int and v in (0, 1) for v in FOLD.values()), 'folds must be 0 / 1'
WF = {n: FOLD[WJ[n]['seg']] for n in names}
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
TWIN_K = dict(strong=4, mid=2, faint=2)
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
TP = None
if TPG:   # v5: one Bank over the --real-index bank (own window NOT excluded: the component is re-planted into its own window)
    TP_SHIP = json.load(open(A.tp_config)); tp_cfg = gen.public_variant(TP_SHIP)
    assert md5f(A.tp_gen) == A.tp_gen_md5, f'v5b: md5({A.tp_gen}) = {md5f(A.tp_gen)} != --tp-gen-md5 {A.tp_gen_md5}'
    assert gen.cfg_md5(TP_SHIP) == A.tp_config_md5, f'v5b: cfg_md5({A.tp_config}) = {gen.cfg_md5(TP_SHIP)} != --tp-config-md5 {A.tp_config_md5}'
    TP_BANKDIR = os.path.dirname(os.path.abspath(A.real_index))
    TPB = gen.Bank(TP_BANKDIR, segments=None, exclude=RES)
    assert TPB.index_md5 == REALIDX_MD5, 'v5: --real-index must be the bank INDEX.json that gen.Bank reads'
    for it in TPB.items: assert it['seg'] not in RES and it['seg'] not in DEVSEGS, it
    TPB_IX = {it['name']: i for i, it in enumerate(TPB.items)}
    _sp = A.sig or TP_SHIP.get('sig'); tp_sig = json.load(open(_sp)) if _sp else None
    if _sp and not A.sig and TP_SHIP.get('sig_md5'): assert md5f(_sp) == TP_SHIP['sig_md5'], 'tp sig md5'
    TP = dict(stat={st: dict(units=0, units_no_placement=0, placements_ok=0, placements_failed=0, tries=0, pick_mapped_centroid=0, pick_mask_centroid=0,
                             plants=0, halo_px=0, changed_px=0, changed_px_outside_halo=0, changed_vox=0) for st in BINS}, sub=None)
    _GWARP = gen.warp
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
    return lab2, [dict(k=k + 1, cy=int(round(sy[k] / nr[k])), cx=int(round(sx[k] / nr[k])), tmed=float(tm[k]), ry=ry[o2][b0[k]:b0[k + 1]], rx=rx[o2][b0[k]:b0[k + 1]])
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
        d['_a3'] = np.array(f)
    A3Q.clear(); tick('a3_features', t0); rss_check('argus3')
def a3_add(d, vol):
    A3Q.append((d, ctx_of(vol, d['_cy'], d['_cx'])))
    if len(A3Q) >= A3_BATCH: a3_flush()

# ---------------- pair lock ----------------
PL_REC, PL_IN, PL_BAD, PL_B, PL_MD5 = [], None, [], [], None
PL_KEYS = ('y0', 'x0', 'h', 'w', 'strength', 'src', 'seg', 'rot_deg', 'rot90', 'flip', 'sx', 'sy', 'gen_seed', 'model', 'M_px', 'M_cut_px')
def pl_head(): return dict(split_tag=A.split_tag, windows=names, folds_json_md5=FJ_MD5, folds=FOLD, gen_py_md5=md5f(A.gen), sig_md5=md5f(A.sig), real_index_md5=REALIDX_MD5 if A.real_index else None, blank_v2=A.blank_v2, dry=A.dry, obs_py_md5=md5f(os.path.abspath(__file__)))
def pl_sig(pu_, truth, pm):
    """everything that fixes a placement, apart from the painted pixels"""
    return json.loads(json.dumps(dict(units=[{k: q[k] for k in PL_KEYS if k in q} for q in pu_], truth_md5=hashlib.md5(truth.tobytes()).hexdigest(), mask_md5=hashlib.md5(pm.tobytes()).hexdigest()), default=lambda o: o.item()))
if A.record_placements: a3_add = lambda d, vol: None
if A.replay_placements:
    _pj = json.load(open(A.replay_placements)); PL_MD5 = md5f(A.replay_placements); _h1, _h2 = _pj['head'], json.loads(json.dumps(pl_head()))
    assert _h1 == _h2, ('placements come from a different setup', [k for k in _h2 if _h1.get(k) != _h2[k]])
    _c1, _c2 = _pj['config'], json.loads(json.dumps(gen.cfg_full(SHIP))); _df = {k for k in set(_c1) | set(_c2) if _c1.get(k) != _c2.get(k)}; assert _df <= {'bank', 'bank_index_md5', 'content'}, f'configs differ in {sorted(_df)}'
    PL_IN = {(p['win'], p['unit'], p['try_']): p for p in _pj['placements']}; assert len(PL_IN) == len(_pj['placements'])
def replay_crops(p, pu_, outv, truth, pm, ink128, pap, H, W, st, b_u, rej):
    """The accepted unit and crops of the ink run, taken from outv. Only exact agreement of everything but the pixels counts; b is recorded, not tested."""
    tp = truth.astype(np.float32); lab2, pu = unit_table(tp, pap); ink_all = ink128 | (tp >= 128); why = []; v = next((v for v in pu if v['k'] == p['planted_unit']), None)
    if pl_sig(pu_, truth, pm) != p['sig']: why.append('units / truth / mask')
    if b_u != p['b_unit'] or st != p['st']: why.append('real unit')
    cr = unit_crops(outv, lab2, v, ink_all, H, W, rej) if v is not None else []
    if [[int(a) for a in c[:3]] for c in cr] != [c[:3] for c in p['crops']] or not cr: why.append('crops')
    if why: PL_BAD.append(dict(win=p['win'], unit=p['unit'], try_=p['try_'], st=p['st'], why=why)); return None, []
    bs = [bval(outv, ink_all, cy, cx) for _, cy, cx, _ in cr]; PL_B.append((st, bs[0], p['crops'][0][3], b_u)); return v, [(ci, cy, cx, c, pm[sl(cy, cx)].copy(), bb) for (ci, cy, cx, c), bb in zip(cr, bs)]

# ---------------- per-window build ----------------
data = []; REJ = {}; MATCH = {k: {b: 0 for b in BINS} for k in ('real_crops', 'real_no_blank', 'units', 'units_no_synth')}
BLANK_K = 3 if A.blank_v2 else 1; BV2 = {k: {b: 0 for b in BINS} for k in ('real_short_blank', 'blank_shortfall', 'blanks')}   # v5b --blank-v2
def rec(kind, x, st, n, uid, ci, cy, cx, mask, b, **kw):
    return dict(x=x, kind=kind, st=st, seg=WJ[n]['seg'], win=n, fold=WF[n], uid=uid, ci=ci, _cy=int(cy), _cx=int(cx), _mask=mask, b=b, **kw)
def srcs_of(pu_, masks, cy, cx, v):
    """segments of every planted letter whose ink mask touches the crop or the accepted unit's ridge (a ring's centre crop can be empty); none found: all letters of the try"""
    assert len(pu_) == len(masks); s = sl(cy, cx); r = {q['seg'] for q, m in zip(pu_, masks) if m[s].any() or m[v['ry'], v['rx']].any()}; return sorted(r or {q['seg'] for q in pu_})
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
        return v, [(ci, cy, cx, c, pmask[sl(cy, cx)].copy(), bb) for (ci, cy, cx, c), bb in zip(cr, bs)]
    return None, []
for n in names:
    t0 = time.time(); wd = ALLW[n]; fold = WF[n]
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
    rngb = np.random.default_rng(zlib.crc32(f'OBS|BLANK|{A.split_tag}|{n}'.encode())) if A.blank_v2 else rng_for('blank', n); tick('prep', t0)
    for u in units:
        st = strat(u['tmed']); t0 = time.time(); cr = unit_crops(sv, lab2, u, ink128, H, W, rej); kept = []
        for ci, cy, cx, c in cr:
            b = bval(sv, ink128, cy, cx); MATCH['real_crops'][st] += 1
            cand = np.nonzero(~bused & (np.abs(bcb - b) <= B_TOL))[0]
            if not len(cand): MATCH['real_no_blank'][st] += 1; continue
            mask = ink128[sl(cy, cx)].copy()
            if not A.blank_v2:   # v4 / v5 path, unchanged
                j = int(rngb.choice(cand)); bused[j] = True; by, bx = map(int, bc[j])
                dr = rec('real', c, st, n, f'{n}|real|{u["k"]}', ci, cy, cx, mask, b, tmed=u['tmed']); s = sl(by, bx)
                db = rec('blank', sv[:, s[0], s[1]].copy(), st, n, f'{n}|blank|{by}|{bx}', 0, by, bx, mask, bval(sv, ink128, by, bx), pair=dr['uid'])
                data.extend([dr, db]); a3_add(dr, sv); a3_add(db, sv); kept.append(dr)
            else:                # v5b --blank-v2: k = 3 b-matched blanks without replacement (fewer if unavailable, counted)
                js = [int(x) for x in rngb.choice(cand, size=min(BLANK_K, len(cand)), replace=False)]; bused[js] = True
                if len(js) < BLANK_K: BV2['real_short_blank'][st] += 1; BV2['blank_shortfall'][st] += BLANK_K - len(js)
                dr = rec('real', c, st, n, f'{n}|real|{u["k"]}', ci, cy, cx, mask, b, tmed=u['tmed']); data.append(dr); a3_add(dr, sv); kept.append(dr)
                for jb, j in enumerate(js):
                    by, bx = map(int, bc[j]); s = sl(by, bx); BV2['blanks'][st] += 1
                    db = rec('blank', sv[:, s[0], s[1]].copy(), st, n, f'{n}|blank|{by}|{bx}', jb, by, bx, mask, bval(sv, ink128, by, bx), pair=dr['uid'])
                    data.append(db); a3_add(db, sv)
        tick('real_blank', t0)
        if not kept or MODE == 'pc_only': continue
        MATCH['units'][st] += 1; b_u = kept[0]['b']; mz = allow & (np.abs(np.nan_to_num(BM, nan=-1e9) - b_u) <= B_TOL); got = None
        mzy, mzx = np.nonzero(mz); del mz
        t0 = time.time()
        if MODE == 'synth':
            bk = wbank(fold, n); got_k = []   # twin gate: K placements per unit
            if not bk.by[st]: rej['syn_bank_empty'] += 1
            else:
                def mpos(H_, W_, h, w, cfg_, rng, state):   # matched placement: halo centre on a px with |Bmap - b_unit| <= 2 (else = gen scatter)
                    for _ in range(30):
                        if not len(mzy): return
                        i = int(rng.integers(len(mzy))); yield int(mzy[i]) - h // 2, int(mzx[i]) - w // 2
                for tr in range(SYN_TRIES * TWIN_K[st]):
                    kk = tr // SYN_TRIES
                    if any(g_[4] == kk for g_ in got_k): continue
                    if PL_IN is not None and (n, u['k'], tr) not in PL_IN: continue
                    _gp = gen.positions; gen.positions = mpos
                    try: outv, truth, pu_, masks = gen.plant(sv, allow, bk, dict(cfg, strength_mix={st: 1.0}), rng_for('synth', n, u['k'], tr), sig, n=SYN_N)
                    finally: gen.positions = _gp
                    if not pu_: rej['syn_no_place'] += 1; continue
                    for q in pu_: assert BWIN[q['src']] != n and FOLD.get(q['seg']) == fold and q['seg'] not in RES and q['seg'] not in DEVSEGS, q
                    pm = np.zeros((H, W), bool)
                    for m in masks: pm |= m
                    if PL_IN is not None: v, crs = replay_crops(PL_IN[(n, u['k'], tr)], pu_, outv, truth, pm, ink128, pap, H, W, st, b_u, rej)
                    else: v, crs = planted_crops(n, outv, truth.astype(np.float32), pm, ink128, pap, H, W, st, b_u, rej)
                    if v is not None:
                        if A.record_placements: PL_REC.append(dict(win=n, unit=u['k'], place=kk, try_=tr, st=st, planted_unit=int(v['k']), b_unit=b_u, sig=pl_sig(pu_, truth, pm), crops=[[int(ci), int(cy), int(cx), bb, hashlib.md5(c.tobytes()).hexdigest()] for ci, cy, cx, c, _, bb in crs]))
                        got_k.append((v, None, None, None, kk))
                        for ci, cy, cx, c, pmk, bb in crs:
                            d = rec('synth', c, st, n, f'{n}|syn|{u["k"]}|p{kk}|{v["k"]}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u["k"]}', src=pu_[0]['src'], src_seg=pu_[0]['seg'], try_=tr, k_place=kk)
                            d['_srcs'] = srcs_of(pu_, masks, cy, cx, v); data.append(d); a3_add(d, outv)
                        a3_flush()
                    del outv
            got = got_k or None
        elif TPG:   # v5 transplant: the unit's own component re-planted by the FROZEN generator (cfg C), K independent placements
            ci_ = int(clab[u['cy'], u['cx']]) - 1; got = []; S_ = TP['stat'][st]; S_['units'] += 1
            if ci_ < 0: rej['tp_no_comp'] += 1
            else:
                it = comps[ci_]; bi = TPB_IX[it['name']]; assert TPB.items[bi]['win'] == n and TPB.items[bi]['name'] == it['name']
                with np.load(f'{RX_NPZ}/{it["name"]}.npz', allow_pickle=False) as z: oy, ox = int(z['y0']), int(z['x0'])
                TPB.by = {s_: [] for s_ in gen.SI}; TPB.by[st] = [bi]          # one-component bank, drawn under the unit's bin
                p0 = np.array([u['cx'] - ox, u['cy'] - oy], float)            # unit ridge centroid in the component block (x, y)
                WS = {}
                def wwarp(R, maps, cfg_, rng_):                               # gen.warp unchanged; only its geo / warped halo are read
                    Rw, mw, geo = _GWARP(R, maps, cfg_, rng_); h0, w0 = maps['mask'].shape; H2, W2 = mw['mask'].shape
                    M = cv2.getRotationMatrix2D((w0 / 2, h0 / 2), geo['rot_deg'] + 90 * geo['rot90'], 1.0); Af = np.diag([geo['sx'], geo['sy']]) @ M[:, :2]
                    if geo['flip']: Af = np.diag([-1.0, 1.0]) @ Af
                    q_ = Af @ (p0 - [w0 / 2, h0 / 2]) + [W2 / 2, H2 / 2]
                    WS.update(geo=geo, dil=mw['dil'].astype(bool), cyw=int(round(q_[1])), cxw=int(round(q_[0])),
                              ident=geo['rot_deg'] == 0 and geo['rot90'] == 0 and not geo['flip'] and geo['sx'] == 1 and geo['sy'] == 1)
                    return Rw, mw, geo
                def tpos(H_, W_, h, w, cfg_, rng, state):                     # matched placement: the mapped ridge centroid lands on a matched px
                    for _ in range(TP_POS):
                        if not len(mzy): return
                        i = int(rng.integers(len(mzy))); yield int(mzy[i]) - WS['cyw'], int(mzx[i]) - WS['cxw']
                for kk in range(TP_K[st]):
                    ok_k = False
                    for tr in range(TP_TRIES):
                        S_['tries'] += 1; _gp, _gw = gen.positions, gen.warp; gen.positions, gen.warp = tpos, wwarp
                        try: outv, truth, pu_, masks = gen.plant(sv, allow, TPB, dict(tp_cfg, strength_mix={st: 1.0}), rng_for('transplant', n, u['k'], kk, tr), tp_sig, n=1)
                        finally: gen.positions, gen.warp = _gp, _gw
                        if not pu_: rej['syn_no_place'] += 1; del outv; continue
                        q = pu_[0]; assert q['src'] == it['name'] and len(masks) == 1, q
                        y0, x0 = q['y0'], q['x0']; halo = np.zeros((H, W), bool); halo[y0:y0 + q['h'], x0:x0 + q['w']] = WS['dil']
                        chv = outv != sv; chp = chv.any(0); S_['plants'] += 1; S_['halo_px'] += int(halo.sum()); S_['changed_vox'] += int(chv.sum()); S_['changed_px'] += int(chp.sum()); S_['changed_px_outside_halo'] += int((chp & ~halo).sum()); del chv
                        if WS['ident']: pick, prule = (y0 + WS['cyw'], x0 + WS['cxw']), 'mapped_centroid'
                        else: my_, mx_ = np.nonzero(masks[0]); pick, prule = (int(round(my_.mean())), int(round(mx_.mean()))), 'mask_centroid'
                        v, crs = planted_crops(n, outv, truth.astype(np.float32), masks[0], ink128, pap, H, W, st, b_u, rej, pick=pick)
                        if v is None: del outv; continue
                        S_['pick_' + prule] += 1; S_['placements_ok'] += 1; ok_k = True
                        info = dict(src=it['name'], src_seg=it['seg'], try_=tr, k_place=kk, pick_rule=prule, amp=float(q['amp']), nm=q.get('nm'),
                                    clipped=int(q['clipped_vox_window']), tp_y0=int(y0), tp_x0=int(x0))
                        for ci, cy, cx, c, pmk, bb in crs:
                            d = rec('synth', c, st, n, f'{n}|syn|{u["k"]}|p{kk}|{v["k"]}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u["k"]}', **info)
                            data.append(d); a3_add(d, outv)
                        a3_flush(); del outv; got.append(kk); break
                    if not ok_k: S_['placements_failed'] += 1
            if not got: S_['units_no_placement'] += 1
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
                    for _ in range(TP_POS if len(mzy) else 0):
                        i = int(rng.integers(len(mzy))); y0, x0 = int(mzy[i]) - (u['cy'] - oy), int(mzx[i]) - (u['cx'] - ox)
                        if 0 <= y0 and 0 <= x0 and y0 + h <= H and x0 + w <= W and allow[y0:y0 + h, x0:x0 + w][dl].mean() >= .98: pos = (y0, x0); break
                    if pos is None: rej['syn_no_place'] += 1; break
                    y0, x0 = pos; outv = sv.copy()
                    if A.tp_compose == 'replace':   # v3: target texture under the tapered halo -> target low-pass (sigma 12, halo excluded) + R
                        blk = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32); wv = (wgt * dl)[None].astype(np.float32)
                        slab = blk + wv * (lowpass_t(sv, dl, y0, x0, 12.0) + R - blk); ch = np.broadcast_to(wv > 0, slab.shape)
                    else:
                        slab = sv[:, y0:y0 + h, x0:x0 + w].astype(np.float32) + R; ch = R != 0
                    q = np.floor(slab[ch] + rng.random(int(ch.sum()), dtype=np.float32)); o = outv[:, y0:y0 + h, x0:x0 + w]; o[ch] = np.clip(q, 0, 255).astype(np.uint8)
                    tp = np.zeros((H, W), np.float32); tp[y0:y0 + h, x0:x0 + w] = np.where(dl, tv, 0); pm = np.zeros((H, W), bool); pm[y0:y0 + h, x0:x0 + w] = mk
                    v, crs = planted_crops(n, outv, tp, pm, ink128, pap, H, W, st, b_u, rej, pick=(u['cy'] - oy + y0, u['cx'] - ox + x0))
                    if v is not None: got = (v, crs, outv, dict(src=it['name'], src_seg=it['seg'], try_=tr, clipped=int(((q < 0) | (q > 255)).sum()))); break
                    del outv
        if TPG:   # v5: K placements, each already turned into records (got = list of placements)
            if not got: MATCH['units_no_synth'][st] += 1
        elif got is None: MATCH['units_no_synth'][st] += 1
        elif MODE == 'synth': pass   # twin gate: records already added per placement
        else:
            v, crs, outv, info = got
            for ci, cy, cx, c, pmk, bb in crs:
                d = rec('synth', c, st, n, f'{n}|syn|{u["k"]}|{v["k"]}', ci, cy, cx, pmk, bb, tmed=v['tmed'], real_uid=f'{n}|real|{u["k"]}', **info)
                if MODE == 'synth': d['_srcs'] = srcs_of(pu_, masks, cy, cx, v)
                data.append(d); a3_add(d, outv)
            a3_flush(); del outv
        tick('synth' if MODE == 'synth' else 'transplant', t0)
    a3_flush(); REJ[n] = dict(units=n_all, units_after_real_index=len(units), blank_candidates=int(len(bc)), **rej)
    del sv, I, BM, ii_v, ii_n, ii_b, ii_o, t; rss_check('window')
if A.record_placements:
    os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True); _cn = {st: dict(placements=sum(p['st'] == st for p in PL_REC), crops=sum(len(p['crops']) for p in PL_REC if p['st'] == st), units=len({(p['win'], p['unit']) for p in PL_REC if p['st'] == st})) for st in BINS}
    with open(A.out, 'w') as _f: json.dump(dict(status='DRY' if A.dry else 'PLACEMENTS', head=pl_head(), config=gen.cfg_full(SHIP), config_md5=gen.cfg_md5(SHIP), bank_index_md5=BANK_INDEX_MD5, counts=_cn, matching=MATCH, per_window=REJ, placements=PL_REC), _f, indent=1, default=lambda o: o.item())
    print('PLACEMENTS', json.dumps(_cn), md5f(A.out), 'timings', json.dumps({k: round(v, 1) for k, v in TIM.items()}), flush=True); sys.exit(0)
PAIR = None
if PL_IN is not None:
    _ok = {(d['win'], int(d['real_uid'].split('|')[-1]), d['try_']) for d in data if d['kind'] == 'synth'}; _seen = {(b['win'], b['unit'], b['try_']) for b in PL_BAD}
    PL_BAD += [dict(win=k[0], unit=k[1], try_=k[2], st=p['st'], why=['never reached']) for k, p in PL_IN.items() if k not in _ok and k not in _seen]
    PAIR = dict(placements_file=os.path.abspath(A.replay_placements), placements_md5=PL_MD5, n_placements=len(PL_IN), n_replayed=len(_ok), not_replayed=PL_BAD,
                first_crop_b_REPORT_ONLY={st: dict(n=sum(x[0] == st for x in PL_B), mean_twin_minus_ink=float(np.mean([x[1] - x[2] for x in PL_B if x[0] == st])) if any(x[0] == st for x in PL_B) else None, n_twin_outside_b_tol=sum(x[0] == st and abs(x[1] - x[3]) > B_TOL for x in PL_B)) for st in BINS})
    print('PAIR LOCK', len(_ok), 'of', len(PL_IN), 'placements replayed; not replayed:', PL_BAD, flush=True)
assert all('_a3' in d for d in data)
if TPG:   # v5: per bin, subsample synth records to the real crop count (seeded) BEFORE any statistic; features live on the records
    TP['sub'] = {}; _drop = set()
    for st in BINS:
        si = [i for i, d in enumerate(data) if d['kind'] == 'synth' and d['st'] == st]; nr = sum(d['kind'] == 'real' and d['st'] == st for d in data)
        pl = lambda ix: len({(data[i]['real_uid'], data[i]['k_place']) for i in ix})
        keep = si
        if len(si) > nr:
            r_ = np.random.default_rng(zlib.crc32(f'PAINTERS-OBSV5-tpsub|{A.split_tag}|{st}'.encode())); keep = sorted(int(i) for i in r_.choice(si, nr, replace=False))
            _drop |= set(si) - set(keep)
        TP['sub'][st] = dict(real_crops=nr, synth_crops_before=len(si), synth_crops_after=len(keep), placements_before=pl(si), placements_after=pl(keep),
                             units_before=len({data[i]['real_uid'] for i in si}), units_after=len({data[i]['real_uid'] for i in keep}), subsampled=len(si) > nr)
    _n0 = len(data); data = [d for i, d in enumerate(data) if i not in _drop]
    assert len(data) == _n0 - len(_drop) and all('_a3' in d for d in data) and not A3Q
    for st in BINS: assert sum(d['kind'] == 'synth' and d['st'] == st for d in data) == TP['sub'][st]['synth_crops_after']
COUNTS = {k: {st: sum(d['kind'] == k and d['st'] == st for d in data) for st in BINS} for k in ('real', 'synth', 'blank')}
UCOUNTS = {k: {st: len({d['uid'] for d in data if d['kind'] == k and d['st'] == st}) for st in BINS} for k in ('real', 'synth', 'blank')}
CENTRE_MD5 = md5s(json.dumps(sorted([d['kind'], d['win'], d['uid'], int(d['ci']), d['_cy'], d['_cx'], d['st']] for d in data)))
_h = hashlib.md5()
for d in sorted(data, key=lambda d: (d['kind'], d['win'], d['uid'], int(d['ci']))): _h.update(d['x'].tobytes())
CROP_MD5 = _h.hexdigest()
_hb = hashlib.md5(json.dumps(sorted([d['win'], d['uid'], d['pair'], int(d['ci']), d['_cy'], d['_cx'], d['st']] for d in data if d['kind'] == 'blank')).encode())
for d in sorted((d for d in data if d['kind'] == 'blank'), key=lambda d: (d['win'], d['uid'], d['pair'])): _hb.update(d['x'].tobytes())
BLANK_MD5 = _hb.hexdigest()   # v5b: blank records only (centres, pairing, bytes)
if A.expect_centre_md5: assert CENTRE_MD5 == A.expect_centre_md5, f'crop centre md5 {CENTRE_MD5} != expected'
R1OUT = None; R1CHK = None
if A.r1_out:
    R1OUT = json.load(open(A.r1_out)); pv = R1OUT['provenance']
    if not A.dry: assert R1OUT['status'] == 'RESULT' and not pv['dry'], 'r1 OUT is not a RESULT'
    assert pv['split_tag'] == A.split_tag and pv['windows'] == names, 'r1 OUT: different split tag / windows'
    assert pv.get('folds_json_md5') == FJ_MD5, 'r1 OUT: different folds'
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
GRPA = np.array([GROUP[d['seg']] for d in data], object) if GROUP is not None else None; LOO_MISS = {}; LOO_LEFT = {}; SCORED = {}; SC_KEEP = {}
SRCG = [frozenset(GROUP[s] for s in (d.get('_srcs') or [d['src_seg']])) if d['kind'] == 'synth' else frozenset() for d in data] if GROUP is not None else None
def loo_train(g, H, use, purge):
    """training rows of the judge for overlap group g (H = groups of the scored synthetic's source letters; used only with purge)"""
    k = FJ_FOLD[next(s for s in SEGS if GROUP[s] == g)]; ok = (FOLDA == k) & (GRPA != g) & use
    if purge: bad = {g} | set(H); ok &= np.array([GRPA[i] not in bad and not (SRCG[i] & bad) for i in range(len(data))], bool)
    tri = np.nonzero(ok)[0]
    assert {FJ_FOLD[s] for s in SEGA[tri].tolist()} <= {k}, 'LOO-group judge fitted on the other cgen fold'; assert g not in {GROUP[s] for s in SEGA[tri].tolist()}, 'LOO-group judge fitted on its own overlap group'
    if purge: assert not any((SRCG[i] | {GRPA[i]}) & ({g} | set(H)) for i in tri), 'purge: shared letter left in training'
    return tri
def loo_jobs(task, purge):
    """-> [(training rows, scored rows)]: one fit per group g, with purge one per (g, source groups of the scored synthetic)"""
    neg = 'blank' if task == 'pc' else 'synth'; use = np.isin(KIND, ['real', neg]); out = []
    for g in sorted(set(GRPA.tolist())):
        te = np.nonzero((GRPA == g) & (use | (task == 'pc')))[0]; by = {}
        for i in te: by.setdefault(tuple(sorted(SRCG[i] - {g})) if purge else (), []).append(i)
        for H in sorted(by):
            tei = np.array(by[H], int); tri = loo_train(g, H, use, purge); assert {FJ_FOLD[s] for s in SEGA[tei].tolist()} == {FJ_FOLD[s] for s in SEGS if GROUP[s] == g}; out.append((tri, tei))
    return out
def loo_left(task, jobs):
    """training crops left for the crops of each bin (all bins are trained together; same_bin_* = those of the scored crop's own bin), and crops without a usable fit"""
    R_ = {k: {} for k in ('real', 'synth', 'blank')}; rows = {}
    for tri, tei in jobs:
        kt, st_ = KIND[tri], ST[tri]; c = {b: (int((st_ == b).sum()), int(((st_ == b) & (kt == 'real')).sum())) for b in BINS}; ok = len(tri) > 0 and len(set(kt)) == 2
        for i in tei:
            for w_ in ('both_folds', f'fold_{FOLDA[i]}'): rows.setdefault((KIND[i], ST[i], w_), []).append((len(tri), c[ST[i]][0], c[ST[i]][1], c[ST[i]][0] - c[ST[i]][1], ok))
    for (k, st, w_), v in sorted(rows.items()):
        v = np.array(v); R_[k].setdefault(st, {})[w_] = dict(n=len(v), unscored=int((v[:, 4] == 0).sum()), **{f'{nm}_{w}': float(fn(v[:, j])) for j, nm in enumerate(('train', 'same_bin', 'same_bin_real', 'same_bin_' + ('blank' if task == 'pc' else 'synth'))) for w, fn in (('min', np.min), ('median', np.median))})
    return R_
def run_loo(F, fit, task, purge=False):
    """run_obs with the training set inside the crop's own cgen fold, its overlap group left out. Same rows, weights, fit and scoring."""
    sc = np.full(len(data), np.nan); pn_ = 'loo_purged' if purge else 'loo_group'; jobs = loo_jobs(task, purge); LOO_LEFT.setdefault(pn_, {})[task] = loo_left(task, jobs)
    for tri, tei in jobs:
        if not len(tri) or len(set(KIND[tri])) < 2: continue
        sc[tei] = fit(F[tri].astype(np.float64), weights([data[i] for i in tri]), (KIND[tri] == 'real').astype(float), F[tei].astype(np.float64))
    LOO_MISS.setdefault(pn_, {})[task] = {k: {st: int((np.isnan(sc) & (ST == st) & (KIND == k)).sum()) for st in ('faint', 'mid', 'strong')} for k in (('real', 'blank', 'synth') if task == 'pc' else ('real', 'synth'))}   # crops no judge of this pass could score
    return sc
def run_purged(F, fit, task): return run_loo(F, fit, task, True)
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
def ci90(v):   # v5 (the checker 1687): two one-sided 5 % bounds = the 90 % percentile interval of the same bootstrap draws
    v = v[~np.isnan(v)]; return dict(lo=float(np.percentile(v, TOST_PCT[0])), hi=float(np.percentile(v, TOST_PCT[1])), n_valid=int(len(v)), level=.90) if len(v) else None
# v5: component-block bootstrap (transplant read): resample the real units of a bin; a unit's real crops, its matched blanks and ALL its K
# placements (synth real_uid) move together. Separate seeded rng (v4's segment draws are untouched).
BLOCK = np.array([d['uid'] if d['kind'] == 'real' else (d['pair'] if d['kind'] == 'blank' else d.get('real_uid', '')) for d in data], object)
def cboot(sc, st, pairs):
    units = sorted({d['uid'] for d in data if d['kind'] == 'real' and d['st'] == st}); out = np.full((N_BOOT, len(pairs)), np.nan)
    if not units: return out
    kinds = {k for p in pairs for k in p}; ok = (ST == st) & ~np.isnan(sc); ui = {x: i for i, x in enumerate(units)}
    ix = {k: [[] for _ in units] for k in kinds}
    for i in np.nonzero(ok)[0]:
        if KIND[i] in kinds and BLOCK[i] in ui: ix[KIND[i]][ui[BLOCK[i]]].append(i)
    ix = {k: [np.array(a, int) for a in v] for k, v in ix.items()}
    rr = np.random.default_rng(zlib.crc32(f'PAINTERS-OBSV5-cboot|{A.split_tag}|{st}'.encode()))
    for r in range(N_BOOT):
        dr = rr.integers(len(units), size=len(units))
        for j, (pk, nk) in enumerate(pairs):
            a = auc(sc[np.concatenate([ix[pk][i] for i in dr])], sc[np.concatenate([ix[nk][i] for i in dr])]); out[r, j] = np.nan if a is None else a
    return out
def obs_report(sc_pc, sc_rs):
    out = {}
    for st in BINS:
        bp = boot(sc_pc, st, [('real', 'blank'), ('synth', 'blank')]); br = boot(sc_rs, st, [('real', 'synth')]) if sc_rs is not None else None
        rs = None if sc_rs is None else pair_auc(sc_rs, st, 'real', 'synth')
        out[st] = dict(pc_auc=pair_auc(sc_pc, st, 'real', 'blank'), syn_vs_blank_auc=pair_auc(sc_pc, st, 'synth', 'blank'), real_vs_syn_auc=rs,
                       pc_auc_per_fold={h: pair_auc(sc_pc, st, 'real', 'blank', FOLDA == h) for h in (0, 1)},
                       real_vs_syn_auc_per_fold=None if sc_rs is None else {h: pair_auc(sc_rs, st, 'real', 'synth', FOLDA == h) for h in (0, 1)},
                       pc_ci95=ci(bp[:, 0]), syn_vs_blank_ci95=ci(bp[:, 1]), real_vs_syn_ci95=None if br is None else ci(br[:, 0]),
                       diff_syn_minus_real_vs_blank_ci95=ci(bp[:, 1] - bp[:, 0]),
                       diff_syn_minus_real_vs_blank_ci90=ci90(bp[:, 1] - bp[:, 0]))                       # v5 (TOST)
        if MODE == 'transplant':   # v5: component-block CIs beside v4's segment-block CIs
            cp = cboot(sc_pc, st, [('real', 'blank'), ('synth', 'blank')]); cr = cboot(sc_rs, st, [('real', 'synth')]) if sc_rs is not None else None
            out[st].update(pc_ci95_component_block=ci(cp[:, 0]), syn_vs_blank_ci95_component_block=ci(cp[:, 1]),
                           real_vs_syn_ci95_component_block=None if cr is None else ci(cr[:, 0]),
                           diff_syn_minus_real_vs_blank_ci95_component_block=ci(cp[:, 1] - cp[:, 0]))
    return out
HAS_SYN = MODE != 'pc_only'
F_A3 = np.stack([d['_a3'] for d in data]) if data else np.zeros((0, 12))
_yy, _xx = np.mgrid[0:64, 0:64] - 31.5; _r2 = _yy ** 2 + _xx ** 2
LG = np.stack([np.sqrt(2) / LG_A * np.exp(-np.pi * _r2 / LG_A ** 2) * eval_laguerre(j, 2 * np.pi * _r2 / LG_A ** 2) for j in range(LG_N)]).reshape(LG_N, -1)
F_CHO = np.stack([np.concatenate([LG @ (d['x'][a:b].astype(np.float64).mean(0) / 255.).ravel() for a, b in BANDS]) for d in data])
t0 = time.time()
def obs_pass(run, name):
    r_ = {}; SCORED[name] = {}; SC_KEEP[name] = {}
    for o, F_, fit_ in (('argus3_probe', F_A3, lambda *a: fit_lr(*a, lam=1. / (C_A3 * len(a[2])))), ('cho', F_CHO, fit_cho)):
        pc_ = run(F_, fit_, 'pc'); rs_ = run(F_, fit_, 'rs') if HAS_SYN else None; r_[o] = obs_report(pc_, rs_); SC_KEEP[name][o, 'pc'] = pc_; SC_KEEP[name][o, 'rs'] = rs_
        SCORED[name][o] = {t_: {k: {st: int((~np.isnan(s_) & (KIND == k) & (ST == st)).sum()) for st in BINS} for k in (('real', 'blank', 'synth') if t_ == 'pc' else ('real', 'synth'))} for t_, s_ in (('pc', pc_), ('rs', rs_)) if s_ is not None}
    return r_
OBS = obs_pass(run_obs, 'aligned'); PASSES = None
def merged(al, lo): return {o: {st: (lo if st == 'strong' else al)[o][st] for st in BINS} for o in al}   # strong = LOO-group, faint / mid = aligned (the judge 8492979d)
STRONG = 'loo_purged' if A.purge_source else 'loo_group'
if GROUP is not None:
    PASSES = dict(aligned=dict(observers=OBS), loo_group=dict(observers=obs_pass(run_loo, 'loo_group')))
    if A.purge_source: PASSES['loo_purged'] = dict(observers=obs_pass(run_purged, 'loo_purged'))
    OBS = merged(OBS, PASSES[STRONG]['observers'])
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
CF_UNSC = {}
if HAS_SYN:
    t0 = time.time(); F_CUE = np.array([cue_row(d['x'], d['_mask']) for d in data], np.float64)
    def cue_pass(run, name_):
        out_, uns_ = {}, {}
        for name, cols in CUES.items():
            sc = run(F_CUE[:, cols], fit_lr, 'rs'); out_[name] = {}; SC_KEEP.setdefault(name_, {})['cue_' + name, 'rs'] = sc
            uns_[name] = {st: int((np.isnan(sc) & (ST == st) & np.isin(KIND, ['real', 'synth'])).sum()) for st in BINS}   # v5d: crops without a cross-fit score
            for st in BINS:
                a = pair_auc(sc, st, 'real', 'synth')
                out_[name][st] = dict(auc=a, auc_sym=None if a is None else max(a, 1 - a), ci95_report_only=ci(boot(sc, st, [('real', 'synth')])[:, 0]),
                                         n_nan_rows={k: int(np.isnan(F_CUE[(ST == st) & (KIND == k)][:, cols]).any(1).sum()) for k in ('real', 'synth', 'blank')})
        return out_, uns_
    CUE_OUT, CF_UNSC = cue_pass(run_obs, 'aligned')
    if GROUP is not None:
        PASSES['aligned'].update(cues_real_vs_synth=CUE_OUT, cues_unscored=CF_UNSC)
        for _n, _r in (('loo_group', run_loo), ('loo_purged', run_purged)):
            if _n in PASSES: _cl, _ul = cue_pass(_r, _n); PASSES[_n].update(cues_real_vs_synth=_cl, cues_unscored=_ul)
        CUE_OUT, CF_UNSC = merged(CUE_OUT, PASSES[STRONG]['cues_real_vs_synth']), merged(CF_UNSC, PASSES[STRONG]['cues_unscored'])
    tick('cues', t0)
RAW_CUES = dict(bp_noise_ratio=0, empty_bins=1, edge_grad=2, hp_nps_slope=3, hp_nps_level=4, depth_of_max=5); RAW_OUT = None   # v5c
def raw_cue(pos, neg):   # v5c: direction-free AUC of one raw scalar; no fit, NaN left out
    a = auc(pos[~np.isnan(pos)], neg[~np.isnan(neg)]); return a, None if a is None else max(a, 1 - a)
if HAS_SYN:
    RAW_OUT = {}
    for name, col in RAW_CUES.items():
        x_ = F_CUE[:, col]; RAW_OUT[name] = {}
        for st in BINS:
            a, asym = raw_cue(x_[(ST == st) & (KIND == 'real')], x_[(ST == st) & (KIND == 'synth')])
            RAW_OUT[name][st] = dict(auc=a, auc_sym=asym, auc_ci95_report_only=ci(boot(x_, st, [('real', 'synth')])[:, 0]),
                                     n_used={k: int((~np.isnan(x_[(ST == st) & (KIND == k)])).sum()) for k in ('real', 'synth')},
                                     n_nan={k: int(np.isnan(x_[(ST == st) & (KIND == k)]).sum()) for k in ('real', 'synth')})

# ---------------- verdicts ----------------
SEC_PC_MIN, SEC_RS_MAX = .85, .70   # v5b: secondary veto (PAINTERS_FILEDS_1215.txt line 17 amendment (1); line 19 (a); line 11 (1))
def sec_veto(st):
    J = {}
    for o in ('cho', 'cnn_frozen'):
        if o not in OBS: continue
        pc, rs = OBS[o][st]['pc_auc'], OBS[o][st]['real_vs_syn_auc']; qual = pc is not None and pc >= SEC_PC_MIN
        J[o] = dict(pc_auc=pc, real_vs_syn_auc=rs, real_vs_syn_auc_sym_report_only=None if rs is None else max(rs, 1 - rs), qualifies=qual,
                    veto=bool(qual and rs is not None and rs > SEC_RS_MAX), not_evaluable=bool(qual and rs is None))
    return dict(judges=J, veto=any(j['veto'] for j in J.values()), vetoed_by=[o for o, j in J.items() if j['veto']],
                rule='a secondary (cho / cnn_frozen) with its own PC >= .85 in the bin and real-vs-synth AUC > .70 FAILS the bin regardless of the primary (point estimates)')
VETO = {st: sec_veto(st) if HAS_SYN else None for st in BINS}
PRIMARY = {}
for st in BINS:
    o = OBS['argus3_probe'][st]; pc, rs = o['pc_auc'], o['real_vs_syn_auc']; readable = pc is not None and pc >= PC_MIN
    if not readable: v = 'UNREADABLE (PC < .85)' if pc is not None else 'UNREADABLE (no PC data)'
    elif not HAS_SYN: v = 'PC ONLY (no synthetic side)'
    elif rs is None: v = 'NO R1 DATA'
    else: v = 'PASS' if rs <= PASS_MAX else ('ITERATE' if rs <= ITER_MAX else 'FAIL')
    if MODE == 'transplant' and readable and rs is not None: v = 'TRANSPLANT CALIBRATION (not a generator verdict): ' + v
    if VETO[st] is not None and VETO[st]['veto']: v = f'FAIL (secondary veto: {",".join(VETO[st]["vetoed_by"])}) | primary: ' + v   # v5b
    if A.dry: v = 'DRY (not a result): ' + v
    PRIMARY[st] = dict(judge='argus3_probe', pc_auc=pc, real_vs_syn_auc=rs, readable=readable, verdict=v, secondary_veto=VETO[st])
def crit_a_tost(d90):   # v5 criterion (a): None = not evaluable
    return None if d90 is None else bool(-TOST_MARGIN <= d90['lo'] and d90['hi'] <= TOST_MARGIN)
def crit_c(raw, cf, unscored):   # v5d (the checker 07:34): raw AND cross-fit <= .60 for every scalar; missing = None (UNEVALUABLE), never a pass
    cue_of = {k: 'hp_nps' if k.startswith('hp_nps_') else k for k in raw}; P = {k: dict(raw=raw[k], crossfit=cf.get(c), crossfit_from=c) for k, c in cue_of.items()}
    bad_ = lambda v: v is None or not np.isfinite(v)
    why = [f'{k}: raw value missing' for k, v in P.items() if bad_(v['raw'])] + [f'{k}: cross-fit value missing' for k, v in P.items() if bad_(v['crossfit'])]
    why += [f'{c}: cross-fit left {unscored[c]} real / synth crops unscored (fold not fitted)' for c in sorted(set(cue_of.values())) if unscored.get(c, 0)]
    if not P: why.append('no cue values')
    failing = [f'{k}: {w}' for k, v in P.items() for w in ('raw', 'crossfit') if not bad_(v[w]) and v[w] > CUE_MAX]
    return dict(scalars=P, ok=None if why else not failing, status='UNEVALUABLE' if why else ('FAIL' if failing else 'PASS'), unevaluable_why=why, failing=failing,
                rule='the checker 07:34: every one of the 6 scalars has raw AND cross-fit auc_sym <= .60 (hp_nps 2-feature cross-fit applied to slope and level)')
def decide(st='faint'):
    order = [o for o in ('cnn_frozen', 'argus3_probe', 'cho') if o in OBS]; pcs = {o: OBS[o][st]['pc_auc'] for o in order}
    D = dict(bin=st, observers_available=order, pc_auc=pcs, substitute_triggered=not any(v is not None and v >= PC_MIN for v in pcs.values()))
    if not HAS_SYN: return dict(D, decision=None, reason='no synthetic side in this mode')
    D['secondary_veto'] = VETO[st]   # v5b: a veto FAILS the substitute bin too, before floor / (a)-(c) (00:03 test rules condition (1); strictest reading)
    if VETO[st]['veto']: return dict(D, decision='FAIL', reason='secondary veto: ' + ','.join(VETO[st]['vetoed_by']))
    cand = [o for o in order if pcs[o] is not None and not (GROUP is not None and st == 'strong' and o == 'cnn_frozen')]   # strong: the aligned CNN is a veto only
    if not cand: return dict(D, best=None, decision='UNJUDGEABLE', reason='no observer has a PC AUC')
    best = max(cand, key=lambda o: (pcs[o], -order.index(o))); B = OBS[best][st]; lo = (B['pc_ci95'] or {}).get('lo'); floor = lo is not None and lo >= FLOOR_LO
    D.update(best=best, floor=dict(pc_ci95_lo=lo, ok=floor, rule='best pc CI lower bound >= .60'))
    if not floor: return dict(D, decision='UNJUDGEABLE', reason='floor not met; (a)-(c) not read')
    dci = B['diff_syn_minus_real_vs_blank_ci95']; a_v4 = None if dci is None else bool(-EQ_MARGIN <= dci['lo'] and dci['hi'] <= EQ_MARGIN)   # v4 rule: report-only
    a_ok = crit_a_tost(B.get('diff_syn_minus_real_vs_blank_ci90'))                                                                           # v5: TOST
    b_ok = None if B['real_vs_syn_auc'] is None else bool(B['real_vs_syn_auc'] <= RS_MAX)
    cf = {k: v[st]['auc_sym'] for k, v in CUE_OUT.items()}; cf_ok = None if any(v is None for v in cf.values()) else bool(max(cf.values()) <= CUE_MAX)   # v5b rule: report-only
    CC = crit_c({k: v[st]['auc_sym'] for k, v in RAW_OUT.items()}, cf, {k: v[st] for k, v in CF_UNSC.items()}); c_ok = CC['ok']
    D['criteria'] = dict(a=dict(diff_ci90=B.get('diff_syn_minus_real_vs_blank_ci90'), ok=a_ok, rule='TOST (the checker 1687): paired 90 % CI of syn_vs_blank - real_vs_blank inside [-.10, +.10]'),
                         a_v4_report_only=dict(diff_ci95=dci, ok=a_v4, rule='v4 (report-only, not used): paired 95 % CI inside [-.05, .05]'),
                         b=dict(real_vs_syn_auc=B['real_vs_syn_auc'], ok=b_ok, rule='<= .58'),
                         c=CC,
                         c_v5b_crossfit_report_only=dict(cue_auc_sym=cf, ok=cf_ok, rule='v5b (report-only, not used): every cross-fit cue max(AUC, 1-AUC) <= .60'))
    oks = [a_ok, b_ok, c_ok]
    if any(v is False for v in oks): return dict(D, decision='FAIL', reason='an evaluable criterion fails')
    if all(v is True for v in oks): return dict(D, decision='PASS', reason='floor, (a) TOST, (b), (c) met')
    if c_ok is None: return dict(D, decision=None, reason='BLOCKED: (c) UNEVALUABLE: ' + '; '.join(CC['unevaluable_why']))
    return dict(D, decision=None, reason='BLOCKED: a criterion is not evaluable (e.g. (a) for cnn_frozen: no syn-vs-blank in r1 output)')
LEAK = None
if MODE == 'transplant':   # v5: leak gate read (threshold unchanged: argus3 real-vs-transplant <= .60), both CI kinds
    LEAK = {st: dict(real_vs_transplant_auc=OBS['argus3_probe'][st]['real_vs_syn_auc'], threshold=LEAK_MAX,
                     leak=None if OBS['argus3_probe'][st]['real_vs_syn_auc'] is None else bool(OBS['argus3_probe'][st]['real_vs_syn_auc'] > LEAK_MAX),
                     ci95_segment_block=OBS['argus3_probe'][st]['real_vs_syn_ci95'], ci95_component_block=OBS['argus3_probe'][st].get('real_vs_syn_ci95_component_block'),
                     via='frozen generator (--tp-gen)' if TPG else 'v4 obs transplant code') for st in BINS}
TPREP = None if not TPG else dict(K=TP_K, per_bin=TP['stat'], subsample=TP['sub'], tp_gen_md5=md5f(A.tp_gen), tp_gen_version=gen.GEN_VERSION,
                                  tp_gen_md5_expected=A.tp_gen_md5, tp_config_md5_expected=A.tp_config_md5, md5_asserts='passed',
                                  tp_config_file_md5=md5f(A.tp_config), tp_shipping_config_md5=gen.cfg_md5(TP_SHIP), tp_public_variant_md5=gen.cfg_md5(tp_cfg),
                                  tp_bank_index_md5=TPB.index_md5, placement='gen.positions -> matched px minus warped ridge centroid; gen allow / min_allow / used checks')
label = ('the checker ACCEPTED (--accepted)' if A.accepted else 'PENDING the checker acceptance') + (' | transplant calibration, not a generator verdict' if MODE == 'transplant' else '')
if A.dry: label = 'DRY (not a result; no AUC / decision may be reported) | ' + label
SUBST = {st: dict(label=label, applies=None, **decide(st)) for st in BINS}   # v5: substitute read per bin (applies = triggered and floor met)
for st in BINS: SUBST[st]['applies'] = bool(SUBST[st]['substitute_triggered'] and (SUBST[st].get('floor') or {}).get('ok', False))
VERDICT = {}   # v5b: per-bin verdict = original R1 (argus3 PC >= .85) else the substitute; a secondary veto overrides to FAIL
for st in BINS:
    rule = 'original R1' if PRIMARY[st]['readable'] else 'substitute'
    base = PRIMARY[st]['verdict'] if rule == 'original R1' else SUBST[st]['decision']
    vt = VETO[st] is not None and VETO[st]['veto']
    VERDICT[st] = dict(rule=rule, verdict=('FAIL (secondary veto)' if vt else base), base_verdict_before_veto=base, secondary_veto=vt,
                       note=('DRY (not a result) | ' if A.dry else '') + ('transplant calibration, not a generator verdict' if MODE == 'transplant' else ''))
FLAGS = None
if GROUP is not None:
    def _rs(p, o, st): return PASSES[p]['observers'][o][st]['real_vs_syn_auc']
    PN = [p for p in ('aligned', 'loo_group', 'loo_purged') if p in PASSES]; FLAGS = {st: [] for st in BINS}
    _d = {st: None if not HAS_SYN or _rs(STRONG, 'argus3_probe', st) is None or _rs('aligned', 'argus3_probe', st) is None else _rs(STRONG, 'argus3_probe', st) - _rs('aligned', 'argus3_probe', st) for st in BINS}
    if _d['strong'] is not None and _d['strong'] > .10: FLAGS['strong'].append('fold coupling')
    for st in ('faint', 'mid'):
        _v = VERDICT[st]; _o = 'argus3_probe' if _v['rule'] == 'original R1' else SUBST[st].get('best'); _t = PASS_MAX if _v['rule'] == 'original R1' else RS_MAX
        if HAS_SYN and str(_v['verdict']).replace('DRY (not a result): ', '') == 'PASS' and OBS[_o][st]['real_vs_syn_auc'] >= _t - .10 - 1e-12: FLAGS[st].append('near the threshold; the fold read may flatter')
    def strong_fail_safe():
        """the judge (11) 2.3 on the purged pass -> reasons why strong is UNEVALUABLE (empty = evaluable)"""
        why = []; P_, U_ = (PASSES[p]['observers'] for p in ('loo_purged', 'loo_group')); n_ = SCORED['loo_purged']['argus3_probe']; pc = P_['argus3_probe']['strong']['pc_auc']
        if pc is None or pc < PC_MIN: why.append(f'positive control: argus3 probe real-vs-blank {pc} < {PC_MIN}')
        a_, b_ = U_['cho']['strong']['pc_auc'], P_['cho']['strong']['pc_auc']
        if a_ is not None and a_ >= SEC_PC_MIN and (b_ is None or b_ < SEC_PC_MIN): why.append(f'positive control: the purge takes CHO real-vs-blank from {a_} to {b_} (< {SEC_PC_MIN})')
        if HAS_SYN:
            for t_ in ('rs', 'pc'):
                for k in ('real', 'synth'):
                    if not n_[t_][k]['strong']: why.append(f'no scored {k} crop ({t_})')
                nt = COUNTS['synth']['strong']; un = nt - n_[t_]['synth']['strong']
                if nt and un > .10 * nt: why.append(f'{un} of {nt} synthetic crops unscored ({t_}) > 10 %')
        return why
    FAILSAFE = None
    if A.purge_source and MODE == 'synth':
        FAILSAFE = strong_fail_safe(); UNEV = 'UNEVALUABLE = NOT PASSED'
        if FAILSAFE:
            VERDICT['strong'] = dict(VERDICT['strong'], verdict=UNEV, verdict_before_fail_safe=VERDICT['strong']['verdict'], unevaluable_why=FAILSAFE)
            PRIMARY['strong'] = dict(PRIMARY['strong'], verdict=UNEV, verdict_before_fail_safe=PRIMARY['strong']['verdict']); SUBST['strong'] = dict(SUBST['strong'], decision=UNEV, decision_before_fail_safe=SUBST['strong'].get('decision'))
    def common_reads():
        """every read on the crops that ALL passes scored (like for like)"""
        out = {}
        for o, t_ in SC_KEEP['aligned']:
            S_ = [SC_KEEP[p][o, t_] for p in PN]
            if any(s is None for s in S_): continue
            ok = np.all([~np.isnan(s) for s in S_], 0); pairs = dict(real_vs_blank=('real', 'blank'), syn_vs_blank=('synth', 'blank')) if t_ == 'pc' else dict(real_vs_syn=('real', 'synth'))
            out[f'{o}|{t_}'] = {st: dict(n={k: int((ok & (ST == st) & (KIND == k)).sum()) for k in (('real', 'blank', 'synth') if t_ == 'pc' else ('real', 'synth'))}, **{nm: {p: pair_auc(s, st, *pr, ok) for p, s in zip(PN, S_)} for nm, pr in pairs.items()}) for st in BINS}
        return out
    PASSES.update(decides=dict(faint='aligned', mid='aligned', strong=STRONG, cnn_frozen='aligned folds; veto only in strong'), real_vs_syn_strong_pass_minus_aligned=_d, unscored_crops=LOO_MISS, filed='the judge (7) 8492979d, (11) d17e1a67; the checker 10:56',
                  n_groups_per_fold={k: len({GROUP[s] for s in SEGS if FOLD[s] == k}) for k in (0, 1)}, purge_source=bool(A.purge_source), training_left=LOO_LEFT, common_scored_subset=common_reads(), strong_fail_safe=FAILSAFE,
                  cnn_aligned_strong=None if 'cnn_frozen' not in OBS else OBS['cnn_frozen']['strong'],
                  synth_with_source_letter_in_another_group_REPORT_ONLY={st: dict(n_synth=int(((KIND == 'synth') & (ST == st)).sum()), n=int(sum(bool(SRCG[i] - {GRPA[i]}) and ST[i] == st for i in range(len(data))))) for st in BINS})
    for p in PN: PASSES[p]['n_scored'] = SCORED[p]
    def show():
        _f = lambda v: 'n/a' if v is None else f'{v:.3f}'
        for st in BINS:
            for p in PN:
                for o in ('argus3_probe', 'cho'):
                    q = PASSES[p]['observers'][o][st]; w = q['real_vs_syn_auc_per_fold'] or {0: None, 1: None}; cm = PASSES['common_scored_subset'].get(f'{o}|rs', {}).get(st, {}).get('real_vs_syn', {}).get(p)
                    print(f"{st:6s} {p:10s} {o:12s} real-vs-blank {_f(q['pc_auc'])} (fold 0 {_f(q['pc_auc_per_fold'][0])}, fold 1 {_f(q['pc_auc_per_fold'][1])}) real-vs-synth {_f(q['real_vs_syn_auc'])} (fold 0 {_f(w[0])}, fold 1 {_f(w[1])}) on the common subset {_f(cm)}", '<- decides' if p == PASSES['decides'][st] else '')
                if HAS_SYN: print(f"{st:6s} {p:10s} cues (folded)", {c: _f(v[st]['auc_sym']) for c, v in PASSES[p]['cues_real_vs_synth'].items()})
            if 'cnn_frozen' in OBS: print(f"{st:6s} CNN aligned: real-vs-blank {_f(OBS['cnn_frozen'][st]['pc_auc'])} real-vs-synth {_f(OBS['cnn_frozen'][st]['real_vs_syn_auc'])}", '(veto only)' if st == 'strong' else '')
        print('STRONG', VERDICT['strong']['verdict'], '| fail-safe', FAILSAFE)
    def show_counts():
        for p in PN[1:]:
            for t_ in LOO_LEFT.get(p, {}):
                print(f'{p} {t_} unscored', json.dumps(LOO_MISS[p][t_]))
                for k in ('real', 'synth'):
                    for st in BINS:
                        for w_, v in LOO_LEFT[p][t_][k].get(st, {}).items(): print(f"{p} {t_} {st} {k} {w_}: training crops min {v['train_min']:.0f} median {v['train_median']:.0f}, same bin min {v['same_bin_min']:.0f} median {v['same_bin_median']:.0f}, n {v['n']} unscored {v['unscored']}")
    show_counts()
    if not A.dry: show(); print('FLAGS', json.dumps(FLAGS), flush=True)
def side(ds):
    return dict(n=len(ds), n_units=len({d['uid'] for d in ds}), mean_b=float(np.nanmean([d['b'] for d in ds])) if ds else None,
                mean_int=float(np.mean([d['x'].mean() for d in ds])) if ds else None, n_segments=len({d['seg'] for d in ds}), n_windows=len({d['win'] for d in ds}))
PERCROP = None
if HAS_SYN:   # v5c: per-crop cue sidecar (json floats round-trip exactly)
    _pc = dict(cues=list(RAW_CUES), crop_bytes_md5=CROP_MD5, centre_md5=CENTRE_MD5, split_tag=A.split_tag, status='DRY - NOT A RESULT' if A.dry else 'RESULT',
               rows=[dict(kind=d['kind'], st=d['st'], seg=d['seg'], win=d['win'], fold=d['fold'], uid=d['uid'], ci=int(d['ci']), cy=d['_cy'], cx=d['_cx'],
                          real_uid=d['uid'] if d['kind'] == 'real' else d.get('pair', d.get('real_uid')), cue=[None if np.isnan(v) else float(v) for v in F_CUE[i]]) for i, d in enumerate(data)])
    _pp = (A.out[:-5] if A.out.endswith('.json') else A.out) + '.percrop_cues.json'; os.makedirs(os.path.dirname(os.path.abspath(_pp)), exist_ok=True)
    with open(_pp, 'w') as _f: json.dump(_pc, _f)
    PERCROP = dict(file=os.path.basename(_pp), md5=md5f(_pp), n_rows=len(data))
RESULT = dict(
    **(dict(passes=PASSES, flags=FLAGS) if GROUP is not None else {}),
    cues_raw_real_vs_synth=RAW_OUT, percrop_cues=PERCROP, **(dict(pair_lock=PAIR) if PAIR else {}),
    status='DRY - NOT A RESULT (smoke test only; no AUC here may be reported or used)' if A.dry else 'RESULT', mode=MODE,
    primary_r1=PRIMARY, faint_substitute=dict(label=label, **decide()), observers=OBS, cues_real_vs_synth=CUE_OUT,
    substitute_by_bin=SUBST, leak_gate=LEAK, transplant_gen=TPREP, verdict_by_bin=VERDICT,
    crop_set=dict(blank_centre_md5=BLANK_MD5, blank_v2=dict(on=A.blank_v2, k=BLANK_K, seed=f'crc32(OBS|BLANK|{A.split_tag}|<window>)', **BV2) if A.blank_v2 else None, counts=COUNTS, unit_counts=UCOUNTS, centre_md5=CENTRE_MD5, crop_bytes_md5=CROP_MD5, matching=MATCH, per_window=REJ, r1_out_check=R1CHK,
                  sides={st: {k: side([d for d in data if d['kind'] == k and d['st'] == st]) for k in ('real', 'synth', 'blank')} for st in BINS}),
    provenance=dict(obs_py_md5=md5f(os.path.abspath(__file__)), crop_code_from_r1_md5=R1_MD5, a3k0_py_md5=A3K0_MD5, split_tag=A.split_tag,
                    fold_seed=None if FJ_MD5 else f'READERWORK8-R1|{A.split_tag}', folds=FOLD, **(dict(folds_json=os.path.abspath(A.folds_json), folds_json_md5=FJ_MD5) if FJ_MD5 else {}), windows=names, window_list_md5=md5s('\n'.join(names)), d_final_reserve_md5=LIST_f10,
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
                v5b=dict(secondary_veto=dict(pc_min=SEC_PC_MIN, rs_max=SEC_RS_MAX, judges=['cho', 'cnn_frozen'], filed='PAINTERS_FILEDS_1215.txt 0c989372 line 17 (1)'),
                         blank_v2=A.blank_v2, blank_k=BLANK_K),
                v5=dict(tost_margin=TOST_MARGIN, tost_ci=.90, leak_max=LEAK_MAX, tp_k=TP_K, component_block_boot_seed=f'PAINTERS-OBSV5-cboot|{A.split_tag}|<bin>',
                        tp_subsample_seed=f'PAINTERS-OBSV5-tpsub|{A.split_tag}|<bin>'),
                blank_mask='mask of the matched real crop'))
os.makedirs(os.path.dirname(os.path.abspath(A.out)), exist_ok=True)
_txt = json.dumps(RESULT, indent=1, sort_keys=True, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
with open(A.out, 'w') as _f: _f.write(_txt)
TIM['total'] = time.time() - T0; rss_check('end')
json.dump(dict(timings_s={k: round(v, 2) for k, v in TIM.items()}, peak_rss_gb=RSS, n_crops=len(data), out_md5=md5f(A.out)),
          open(A.out[:-5] + '.timing.json' if A.out.endswith('.json') else A.out + '.timing.json', 'w'), indent=1)
print('OBS', RESULT['status'], MODE, 'counts', json.dumps(COUNTS), 'match', json.dumps(MATCH), 'centre_md5', CENTRE_MD5,
      'timings', json.dumps({k: round(v, 1) for k, v in TIM.items()}), 'rss', RSS.get('end'), flush=True)
