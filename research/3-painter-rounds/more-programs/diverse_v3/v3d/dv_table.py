"""lab diverse dv_table.py: TABLE v2.1's means table on the P4B side, for the test rules (c) (the test rules): "TABLE v2.1's means stay GREEN against P4B-side letters, with its controls passing".

SOURCES (md5-asserted, all read-only):
  difftable.py 1b560b6327e3d17584551c0b7872dca0 (lab difftable, TABLE v2.1), imported unchanged as DT: ROWS, est / est_draws / tform ((199) t-form 99 % place interval), boot_prof + fall (fall-off rows),
    diff_iv (CONTROLS_v2's null), DOFFS / OFFS / BN. No statistic is re-typed here.
  T_P4_VC_P4B.json cd2ef46231bf393febfba976e37e91d3 (p4mirror/big; fe3host/methodB.py bcf84ffc 'targets VC', basics.py 9ab417d2 real()), key 'basics': 1 264 P4B faint letters in 161 places,
    x = own - NEAR 1 (as difftable's bands: the plain own - NEAR 1 values, no mean_near), frame s = tr2's surface.
  variety.py (lab variety, read 718161c9cdd8b4c7afa64aa6f9d9cd77): the painted view-row format (difftable.view_stats + place / arm / host / view / k / pair) and the frame-analogue choice below.
FRAME-ANALOGUE DISCLOSURE: difftable's frame is E4 (lab depth h_site); here the REAL rows are in frame s (tr2's surface, as filed in T_P4_VC_P4B.json) and the PAINTED frame-dependent rows (depth, dose,
  EDGE, fall-off, dCV, centroid, grey) are read from the painted view's 'E3' frame (efree surface of the bare host under K), which lab variety calls "real's frame analogue". Row NAMES are difftable's
  (they still say "(E4)") so the mapping to TABLE v2.1 is one-to-one; every such row carries the note "frame s (real) / E3 (painted)". The two frames are analogues, not the same estimator.
CONTEXT DISCLOSURE: real context share = float(isfinite(d_K_other_ink)) as variety uses it: the OLDER window-label rule (lab > 0), not difftable's fixed rule (lab != 255, != own id); the painted
  side is view_stats' 'ctx' (fixed rule, own component, fragments and neighbours as other ink). Not like-for-like.
FED ROWS: fed crop mean / std are not graded (no P4B fed reference). The fed label contrast ratio (struct, [.5, 2]) is computed only if the views JSON carries a 'fed' list, as mean syn con / mean
  real_ink con over that JSON's own batches (difftable divides by BASICS.json's fed real-ink con instead).
CONTROLS: CONTROLS_v2's NULL is mirrored exactly (places sorted, alternating halves; DT.diff_iv half A - half B t 99 % interval must contain 0; 200 random splits beside, seed 199).
  CONTROLS_v2's PLANTS (dose / depth / erode, voxel edits re-measured through basics.real) cannot be mirrored from filed per-letter values, so every row uses the fallback form (task brief):
  P4B places split at random into two halves (seed 280); NULL-SPLIT = half 1's est() point inside half 2's band; PLANTED = half 1's values + 1.5 x half 2's band half-width must read RED
  (est is a weighted mean, so the shift moves the point exactly; fall-off: the shift is applied to half 1's fall-off point). Minus-direction plant printed beside, not gating.
  A row is GRADABLE only if NULL (v2 form), NULL-SPLIT and PLANTED all pass; otherwise it reads "checker cannot grade (...)" and never RED.
GRADING: as difftable.table: painted point = DT.est over painted views clustered by the view's 'place'; GREEN = point inside the P4B band [lo, hi]; MATERIAL = RED and outside by more than half the
  band width; struct rows exact (cut mean 0, label-0 sum 0, reach max <= 11). A painted point that est cannot form (< 20 views or < 5 places) reads 'n/a', never GREEN.
--half P4A (the test rules, Part B on tonight's split): the same table against P4A letters instead, T_P4_VC_P4A.json 9dc74c58b5737a9f1761fca1f20881a4 (fe3host/out; 1 351 letters, same methodB / basics chain).
  Each half's bands, controls and selftest use ONLY that half's letters; the other half's file is never opened. Outputs are named by the half (out/*_P4A_* / out/*_P4B_*). Default --half P4B
  (the P4B code path and its numbers are unchanged from the first version, 57eced26, which wrote the P4B outputs).

       dv_table.py controls [--half H]                      -> out/CONTROLS_<H>_TABLE.json / .txt (once; needs the bands)
       dv_table.py grade VIEWS_JSON TAG [--arm A] [--half H] -> out/TABLE_<H>_<TAG>.json / .txt (once per TAG; needs bands and controls)
       dv_table.py selftest [--half H]                      real letters of H mapped into the painted format: all rows GREEN; depth o=+1 shifted 3 x half-width: RED on that row only. Prints PASS / FAIL.
  H = P4B (default) or P4A.
CPU only, nice >= 15, <= 4 threads, < 4 GB."""
import os, sys, json, time, argparse, hashlib, resource, warnings
for _v in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_v] = '4'
LB = 'LABS/'; HERE = f'{LB}/diverse_v3/v3d'; OUT = f'{HERE}/out'; DTD = f'{LB}/difftable'
HALVES = {'P4B': (f'{LB}/p4mirror/big/T_P4_VC_P4B.json', 'cd2ef46231bf393febfba976e37e91d3', 'P4B (training side of (281) Part A)', '(281) 3 (c)'),          # Part A (mirror build)
          'P4A': (f'{LB}/fe3host/out/T_P4_VC_P4A.json', '9dc74c58b5737a9f1761fca1f20881a4', 'P4A (training side of (281a) Part B)', '(281a) / (281) 3 (c)')}          # Part B (tonight's split)
DT_MD5 = '1b560b6327e3d17584551c0b7872dca0'
def set_half(h, out=None):
    """the half whose letters make the bands (only that half's letters are read) and its output paths"""
    global H, REAL, REAL_MD5, HALF_NOTE, RULE, OUT, BANDS, CONTROLS
    H = h; REAL, REAL_MD5, HALF_NOTE, RULE = HALVES[h]; OUT = out or OUT; BANDS = f'{OUT}/BANDS_{H}_TABLE.json'; CONTROLS = f'{OUT}/CONTROLS_{H}_TABLE.json'
set_half('P4B')
CSEED, CTL_SEED200 = 280, 199
def md5f(f): return hashlib.md5(open(f, 'rb').read()).hexdigest()
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30
md5f(f'{DTD}/difftable.py') == DT_MD5 or stop(f'difftable.py is not {DT_MD5}')
import numpy as np
sys.path.insert(0, DTD); _argv = sys.argv; sys.argv = [sys.argv[0]]
try: import difftable as DT          # 1b560b63, unchanged: asserts its own pins, sets 3 threads; its main does not run
finally: sys.argv = _argv
warnings.filterwarnings('ignore', category=RuntimeWarning)          # nanmean of all-nan places (boot_prof), as difftable
ME = md5f(os.path.abspath(__file__))
OFFS = list(DT.OFFS); BN = list(DT.BN)
# ---------------------------------------------------------------- rows (difftable's names; real extractor on a 'basics' letter of the chosen half, painted extractor on a view row)
NAMES = [r[0] for r in DT.ROWS]
SHAPE = [(0, 'K area (px)'), (1, 'K box h (px)'), (2, 'K box w (px)'), (3, 'K parts (8-conn components)'), (5, 'stroke width of K (px)')]
DEPTH = [(o_, f'depth o={o_:+d} (E4)') for o_ in DT.DOFFS]
DOSE = 'core dose (s+1, s+2 over CORE)'; EDGE = [(j, f'EDGE {b}') for j, b in enumerate(BN)]
FALL = [(.5, 'fall-off to 1/2 of deep (sd px)'), (.25, 'fall-off to 1/4 of deep (sd px)')]
DCV = [(i, b, f'dCV {nm} s+{i + 1}') for i in range(2) for b, nm in enumerate(('FINE', 'MIDDLE'))]
CY, CX_, GREY = 'rise centroid off y (px)', 'rise centroid off x (px)', 'grey at s+1 in CORE (as rendered)'
CTX = 'context share (other ink in K canvas, box > 0, != 255)'
CUT, LAB0, REACH = NAMES[0], NAMES[1], NAMES[2]
FEDM, FEDS, FEDC = 'fed crop mean (normalised)', 'fed crop std (normalised)', 'fed label contrast ratio syn / real-ink'
FRAME_NOTE = 'frame s (real, tr2 surface) / E3 (painted, variety\'s frame analogue); difftable\'s name kept'
def fl(x):
    try: return float(x) if x is not None else np.nan
    except (TypeError, ValueError): return np.nan
def e3(o):
    """the painted view's E3 frame statistics, or None (view_stats writes o['E3'] only when the frame exists)"""
    d = o.get('E3'); fr = o.get('frames')
    return None if d is None or (isinstance(fr, dict) and fr.get('E3', -1) < 0) else d
def pf(key, *idx):
    def f(o):
        d = e3(o)
        if d is None or d.get(key) is None: return np.nan
        x = d[key]
        for i in idx: x = x[i] if x is not None else None
        return fl(x)
    return f
RX, PX = {}, {}          # row -> real extractor, painted extractor
for j, nm in SHAPE: RX[nm] = (lambda j: lambda o: fl(o['shape'][j]))(j); PX[nm] = (lambda j: lambda o: fl(o['shape'][j]) if o.get('shape') is not None else np.nan)(j)
for o_, nm in DEPTH: RX[nm] = (lambda i: lambda o: fl(o['depth'][i]))(OFFS.index(o_)); PX[nm] = pf('depth', OFFS.index(o_))
RX[DOSE] = lambda o: fl(o['dose']); PX[DOSE] = pf('dose')
for j, nm in EDGE: RX[nm] = (lambda j: lambda o: fl(o['edge'][j]))(j); PX[nm] = pf('edge', j)
for i, b, nm in DCV: RX[nm] = (lambda i, b: lambda o: fl(o['dcv'][i][b]))(i, b); PX[nm] = pf('dcv', i, b)
RX[CY] = lambda o: fl(o['cen_off'][0]); PX[CY] = pf('cen', 0); RX[CX_] = lambda o: fl(o['cen_off'][1]); PX[CX_] = pf('cen', 1)
RX[GREY] = lambda o: fl(o['grey_core_mean']); PX[GREY] = pf('grey')
RX[CTX] = lambda o: float(np.isfinite(fl(o['d_K_other_ink']))); PX[CTX] = lambda o: fl(o.get('ctx'))
FRAMEROWS = {nm for _, nm in DEPTH} | {DOSE} | {nm for _, nm in EDGE} | {nm for _, nm in FALL} | {nm for *_, nm in DCV} | {CY, CX_, GREY}
LEVEL = [nm for _, nm in SHAPE] + [nm for _, nm in DEPTH] + [DOSE] + [nm for _, nm in EDGE]          # est rows in difftable's order, then fall-off, then the rest
REST = [nm for *_, nm in DCV] + [CY, CX_, GREY, CTX]
CROWS = LEVEL + [nm for _, nm in FALL] + REST
assert CROWS == list(DT.CROWS), 'row list differs from difftable CROWS'
assert all(n in NAMES for n in CROWS + [FEDM, FEDS, FEDC]) and OFFS == list(range(-3, 9))
META = {r[0]: r for r in DT.ROWS}
def edge_real(o): return np.array([fl(x) for x in o['edge']], float)
def edge_paint(o):
    d = e3(o); return np.array([fl(x) for x in d['edge']], float) if d is not None and d.get('edge') is not None else np.full(len(BN), np.nan)
def jdump(obj, f):
    json.dump(obj, open(f + '.tmp', 'w'), indent=1, default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v) if isinstance(v, (np.floating, np.integer)) else str(v)); os.replace(f + '.tmp', f)
# ---------------------------------------------------------------- real (the chosen half only)
def load_real():
    md5f(REAL) == REAL_MD5 or stop(f'{REAL} is not {REAL_MD5}'); J = json.load(open(REAL)); J.get('half') == H or stop(f'real file is not the {H} half'); return J['basics']
def bands():
    os.path.exists(BANDS) and stop(f'BANDS_{H}_TABLE.json exists: the bands are frozen'); t0 = time.time(); L = load_real(); rp = np.array([o['place'] for o in L]); B = {}
    for nm in LEVEL + REST:
        v = np.array([RX[nm](o) for o in L], float); e = DT.est(v, rp)
        B[nm] = dict(v=e[0], lo=e[1], hi=e[2], n_places=e[3], n=int(np.isfinite(v).sum()), source=f'{H} T_P4_VC_{H}.json basics, own - NEAR 1, DT.est (199) t 99 %, places clustered', **({'frame': FRAME_NOTE} if nm in FRAMEROWS else {}))
    ER = np.stack([edge_real(o) for o in L])
    for frac, nm in FALL: v, lo, hi, nn = DT.boot_prof(ER, rp, lambda p, frac=frac: DT.fall(p, frac)); B[nm] = dict(v=v, lo=lo, hi=hi, nan_draws=nn, n_places=len(set(rp)), source=f'{H} EDGE profile, DT.boot_prof + DT.fall, place bootstrap 2000, (199) t', frame=FRAME_NOTE)
    B[CTX].update(rule='float(isfinite(d_K_other_ink)): the OLDER window-label rule (lab > 0), as lab variety; difftable recomputes TR2 (i) with lab != 255 & != own id', n_hits=int(np.sum([RX[CTX](o) for o in L])))
    B['_real_s_profile_-3..+8'] = [DT.est([fl(o['depth'][j]) for o in L], rp)[:3] for j in range(len(OFFS))]
    B[CUT] = dict(target='exact 0', kind='struct'); B[LAB0] = dict(target='exact 0', kind='struct'); B[REACH] = dict(target='<= 11', kind='struct')
    B[FEDM] = dict(graded=False, note=f'not graded (no {H} fed reference)'); B[FEDS] = dict(graded=False, note=f'not graded (no {H} fed reference)')
    B[FEDC] = dict(target='[.5, 2]', kind='struct', note="graded only if the views JSON carries 'fed': mean syn con / mean real_ink con of that JSON's batches")
    B['_meta'] = dict(code=ME, difftable=DT_MD5, real=REAL_MD5, real_letters=len(L), real_places=len(set(rp)), half=HALF_NOTE, ref='own - NEAR 1 (no mean_near, as difftable bands)',
                      form='(199) t: point +- t(.995, G-1) SE_boot sqrt(G/(G-1)), G = places; 4000 place draws seed 59 (fall-off 2000)', frame=FRAME_NOTE, when=time.strftime('%Y-%m-%d %H:%M:%S'))
    os.makedirs(OUT, exist_ok=True); jdump(B, BANDS); print(f'BANDS_{H}_TABLE.json {md5f(BANDS)}: {len(L)} {H} letters, {len(set(rp))} places; {time.time() - t0:.0f} s; peak RSS {rss():.2f} GB')
    for k_ in CROWS: d = B[k_]; print(f'  {k_:58s} {d["v"]:+.4f} [{d["lo"]:+.4f}, {d["hi"]:+.4f}]' + (f'  n {d["n"]}' if 'n' in d else f'  nan draws {d["nan_draws"]:.3f}') + ('  (frame s / painted E3)' if k_ in FRAMEROWS else ''))
    for k_ in (CUT, LAB0, REACH, FEDC): print(f'  {k_:58s} struct {B[k_]["target"]}')
    for k_ in (FEDM, FEDS): print(f'  {k_:58s} {B[k_]["note"]}')
# ---------------------------------------------------------------- controls (the chosen half only)
def load_bands():
    os.path.exists(BANDS) or stop(f'no BANDS_{H}_TABLE.json (run bands first)'); return json.load(open(BANDS))
def controls():
    os.path.exists(CONTROLS) and stop(f'CONTROLS_{H}_TABLE.json exists: the controls run once'); t0 = time.time(); Bd = load_bands(); L = load_real()
    place = np.array([o['place'] for o in L]); D = {nm: np.array([RX[nm](o) for o in L], float) for nm in LEVEL + REST}; ER = np.stack([edge_real(o) for o in L])
    fr = {nm: (lambda p, frac=frac: DT.fall(p, frac)) for frac, nm in FALL}
    def diff(nm, mA, mB, nb=4000):
        if nm in fr: return DT.diff_iv(ER[mA], place[mA], ER[mB], place[mB], prof=fr[nm], nb=nb)
        return DT.diff_iv(D[nm][mA], place[mA], D[nm][mB], place[mB], nb=nb)
    def band(nm, m):
        if nm in fr: v, lo, hi, _ = DT.boot_prof(ER[m], place[m], fr[nm]); return v, lo, hi
        e = DT.est(D[nm][m], place[m]); return e[0], e[1], e[2]
    pls = sorted(set(place.tolist())); halfA = set(pls[::2]); inA = np.array([p in halfA for p in place])          # CONTROLS_v2 (198) 1: places sorted by id, alternating
    up = np.unique(place); s1 = set(np.random.default_rng(CSEED).choice(up, len(up) // 2, replace=False).tolist()); h1 = np.array([p in s1 for p in place])          # fallback split, seed 280
    rng = np.random.default_rng(CTL_SEED200); spl = [set(rng.permutation(pls)[:len(pls) // 2]) for _ in range(200)]
    C = dict(code=ME, bands=md5f(BANDS), real=REAL_MD5, halfA=sorted(halfA), halfB=sorted(set(pls) - halfA), split1=sorted(s1), split2=sorted(set(pls) - s1), rows={},
             form=dict(null='CONTROLS_v2 mirrored: DT.diff_iv(half A - half B) t 99 % contains 0 (places sorted, alternating)', split200='beside: 200 random splits (seed 199), share excluding 0 (pct / t), 1000 draws',
                       null_split='fallback: random split seed 280; half 1 est point inside half 2 band', planted='fallback: half 1 values + 1.5 x half 2 band half-width must read RED (fall-off: on the point); minus beside',
                       why_fallback=f'CONTROLS_v2 plants (dose / depth / erode) edit voxels and re-measure through basics.real; {H} has only filed per-letter values'))
    print(f'controls: {len(L)} {H} letters; v2 halves A {inA.sum()} / {len(halfA)} places, B {(~inA).sum()} / {len(pls) - len(halfA)}; split (seed 280) 1: {h1.sum()} / {len(s1)}, 2: {(~h1).sum()} / {len(up) - len(s1)}', flush=True)
    for nm in CROWS:
        d = diff(nm, inA, ~inA); r = dict(null=d, null_pass=bool(d['t'][0] <= 0 <= d['t'][1]))
        ex = np.zeros(2)
        for S in spl:
            m = np.array([p in S for p in place]); dd = diff(nm, m, ~m, nb=1000); ex += [not (dd['pct'][0] <= 0 <= dd['pct'][1]), not (dd['t'][0] <= 0 <= dd['t'][1])]
        r['split200_excl0'] = dict(pct=float(ex[0] / 200), t=float(ex[1] / 200))
        v2, lo2, hi2 = band(nm, ~h1); p1 = band(nm, h1)[0] if nm in fr else DT.est(D[nm][h1], place[h1])[0]; hw = (hi2 - lo2) / 2
        if nm in fr: pp, pm = p1 + 1.5 * hw, p1 - 1.5 * hw
        else: pp, pm = DT.est(D[nm][h1] + 1.5 * hw, place[h1])[0], DT.est(D[nm][h1] - 1.5 * hw, place[h1])[0]
        inb = lambda x: bool(np.isfinite(x) and lo2 <= x <= hi2)
        r.update(split_band=[v2, lo2, hi2], split_half_width=hw, null_split_point=p1, null_split_pass=inb(p1), planted_shift=1.5 * hw, planted_point=pp, planted_pass=bool(np.isfinite(pp) and not inb(pp)),
                 planted_minus_point=pm, planted_minus_red=bool(np.isfinite(pm) and not inb(pm)))
        r['gradable'] = bool(r['null_pass'] and r['null_split_pass'] and r['planted_pass'])
        bad = [k for k, ok in (('NULL v2', r['null_pass']), ('NULL split', r['null_split_pass']), ('PLANTED', r['planted_pass'])) if not ok]
        r['status'] = 'GATES' if r['gradable'] else 'checker cannot grade (' + ', '.join(bad) + ' failed)'; C['rows'][nm] = r
        print(f'  {nm:58s} {r["status"]}  ({time.time() - t0:.0f} s)', flush=True)
    jdump(C, CONTROLS)
    L_ = [f'CONTROLS {H} TABLE (dv_table.py {ME}; BANDS_{H}_TABLE {C["bands"]}; T_P4_VC_{H} {REAL_MD5}): {H} places only. NULL = CONTROLS_v2 form mirrored (A = sorted places [::2], {len(halfA)} places; B {len(pls) - len(halfA)});',
          f'  NULL-SPLIT / PLANTED = fallback form (random split seed 280: {len(s1)} / {len(up) - len(s1)} places; plant + 1.5 x half 2 half-width; CONTROLS_v2 voxel plants cannot be mirrored from filed per-letter values).',
          'row | NULL v2 A-B t [99 %] (pct) {200 splits excl 0 pct / t} | half 2 band | half 1 point NULL-SPLIT | planted +1.5hw point word (minus beside) | STATUS']
    for nm, r in C['rows'].items():
        n_ = r['null']; b = r['split_band']
        L_.append(f'{nm:58s} | {n_["point"]:+.4f} [{n_["t"][0]:+.4f}, {n_["t"][1]:+.4f}] (pct [{n_["pct"][0]:+.4f}, {n_["pct"][1]:+.4f}]){"" if r["null_pass"] else " FAIL"} {{{r["split200_excl0"]["pct"]:.3f} / {r["split200_excl0"]["t"]:.3f}}}'
                  f' | {b[0]:+.4f} [{b[1]:+.4f}, {b[2]:+.4f}] | {r["null_split_point"]:+.4f} {"GREEN" if r["null_split_pass"] else "RED FAIL"} | {r["planted_point"]:+.4f} {"RED" if r["planted_pass"] else "GREEN FAIL"} (minus {r["planted_minus_point"]:+.4f} {"RED" if r["planted_minus_red"] else "GREEN"}) | {r["status"]}')
    ng = sum(r['gradable'] for r in C['rows'].values()); L_.append(f'{ng} / {len(C["rows"])} rows GATE; cannot grade: ' + (', '.join(nm for nm, r in C['rows'].items() if not r['gradable']) or 'none'))
    open(CONTROLS[:-5] + '.txt', 'w').write('\n'.join(L_) + '\n'); print('\n'.join(L_)); print(f'CONTROLS_{H}_TABLE.json {md5f(CONTROLS)}, .txt {md5f(CONTROLS[:-5] + ".txt")}; {time.time() - t0:.0f} s; peak RSS {rss():.2f} GB', flush=True)
# ---------------------------------------------------------------- the table (difftable.table's grading, the half's bands, painted E3 frame)
def table(V, Bd, C, tag, fed=None, src=''):
    sp = np.array([str(o['place']) for o in V]); rows = []
    def status(nm):
        if nm not in CROWS: return 'STRUCTURAL (exact)' if META[nm][1] == 'struct' else 'NO CONTROL (fed)'
        if C is None: return 'controls not run'
        return C['rows'][nm]['status']
    def add(name, kind, val, band, green, extra='', na=False):
        raw = 'n/a' if na else 'GREEN' if green else 'RED'; word = raw
        if name in CROWS and raw != 'n/a' and (C is None or not C['rows'][name]['gradable']): word = f'checker cannot grade ({raw})' if C is not None else raw
        mat = bool(word == 'RED' and not isinstance(band, str) and np.isfinite(val) and (val < band[1] - (band[2] - band[1]) / 2 or val > band[2] + (band[2] - band[1]) / 2))
        rows.append(dict(row=name, kind=kind, paint=val, band=band, raw=raw, word=word, material=mat, status=status(name), extra=extra, frame=FRAME_NOTE if name in FRAMEROWS else None))
    def have(k): return [o[k] for o in V if o.get(k) is not None]
    cv = have('cut'); cut = float(np.mean(cv)) if cv else np.nan; add(CUT, 'struct', cut, 'exact 0', cut == 0, f'{len(cv)} views', na=not cv)
    lv = have('lab0'); l0 = float(np.sum(lv)) if lv else np.nan; add(LAB0, 'struct', l0, 'exact 0', l0 == 0, f'{len(lv)} views', na=not lv)
    rv = [x for x in have('reach') if np.isfinite(fl(x))]; rc = float(np.max(rv)) if rv else np.nan; r95 = [x for x in have('reach95') if np.isfinite(fl(x))]
    add(REACH, 'struct', rc, '<= 11', rc <= 11, f'{len(rv)} views' + (f'; p95 of per-view p95 {np.percentile(r95, 95):.2f}' if r95 else ''), na=not rv)
    n_e3 = int(sum(e3(o) is None for o in V))
    def realrow(nm):
        b = Bd[nm]; x = np.array([PX[nm](o) for o in V], float); e = DT.est(x, sp); na = not np.isfinite(e[0]); g = bool(not na and b['lo'] <= e[0] <= b['hi'])
        sk = f'; {n_e3} views without E3 skipped' if nm in FRAMEROWS else ''
        add(nm, 'real', e[0], [b['v'], b['lo'], b['hi']], g, f'paint 99 % (t) [{e[1]:+.4f}, {e[2]:+.4f}], {int(np.isfinite(x).sum())} views / {e[3]} places{sk}', na=na)
    for nm in LEVEL: realrow(nm)
    EM = np.stack([edge_paint(o) for o in V]); ok = np.isfinite(EM).any(1)
    for frac, nm in FALL:
        b = Bd[nm]
        if ok.sum() >= 20 and len(set(sp[ok])) >= 5: v, lo, hi, nn = DT.boot_prof(EM[ok], sp[ok], lambda p, frac=frac: DT.fall(p, frac)); na = not np.isfinite(v)
        else: v, lo, hi, nn, na = np.nan, np.nan, np.nan, np.nan, True
        add(nm, 'real', v, [b['v'], b['lo'], b['hi']], bool(not na and b['lo'] <= v <= b['hi']), f'paint 99 % [{lo:+.2f}, {hi:+.2f}] (99 = never within 11 px); {n_e3} views without E3 skipped', na=na)
    for nm in REST: realrow(nm)
    for nm in (FEDM, FEDS): rows.append(dict(row=nm, kind='fed', paint=np.nan, band='not graded', raw='n/a', word=f'not graded (no {H} fed reference)', material=False, status='NO CONTROL (fed)', extra='', frame=None))
    sy = [f['con'] for f in (fed or []) if f.get('kind') == 'syn' and f.get('con') is not None]; ri = [f['con'] for f in (fed or []) if f.get('kind') == 'real_ink' and f.get('con') is not None]
    if sy and ri and np.mean(ri) != 0: cr = float(np.mean(sy) / np.mean(ri)); add(FEDC, 'struct', cr, '[.5, 2]', .5 <= cr <= 2, f'{len(sy)} syn / {len(ri)} real-ink fed crops of this JSON (difftable: BASICS fed real-ink con)')
    else: rows.append(dict(row=FEDC, kind='struct', paint=np.nan, band='[.5, 2]', raw='n/a', word="not graded (no 'fed' list in the views JSON)", material=False, status='STRUCTURAL (exact)', extra='', frame=None))
    G = [r for r in rows if r['word'] == 'GREEN']; R = [r for r in rows if r['word'] == 'RED']; NC = [r for r in rows if r['word'].startswith('checker cannot grade')]; NA = [r for r in rows if r['raw'] == 'n/a']
    info = dict(views=len(V), places=len(set(sp)), views_without_E3=n_e3, arms=sorted({str(o.get('arm')) for o in V}), src=src)
    L = [f'TABLE v2.1 on {H} ({RULE}) for {tag}: {src}; {len(V)} views on {len(set(sp))} places; {n_e3} views without an E3 frame (skipped on the frame rows)',
         f'dv_table.py {ME}; difftable.py {DT_MD5} (imported); BANDS_{H}_TABLE {md5f(BANDS) if os.path.exists(BANDS) else None}; CONTROLS_{H}_TABLE {md5f(CONTROLS) if os.path.exists(CONTROLS) else None}; real T_P4_VC_{H} {REAL_MD5}.',
         f'Intervals: (199) t form, places clustered. GREEN = no difference shown at {H} real\'s 99 % resolution (not "identical"). Frame rows: real frame s / painted E3 (frame analogue; difftable names kept).',
         f'{len(G)} GREEN, {len(R)} RED ({sum(r["material"] for r in R)} MATERIAL), {len(NC)} checker cannot grade, {len(NA)} n/a / not graded, of {len(rows)} rows; RED: ' + (', '.join(r['row'] for r in R) or 'none'), '']
    for r in rows:
        bd = r['band'] if isinstance(r['band'], str) else f'{r["band"][0]:+.4f} [{r["band"][1]:+.4f}, {r["band"][2]:+.4f}]'; pv = f'{r["paint"]:+.4f}' if np.isfinite(r['paint']) else '   n/a '
        L.append(f'{r["word"]:5s}{" MATERIAL" if r["material"] else ""} | {r["row"]:58s} | paint {pv} | {H} {bd} | control: {r["status"]} | {r["extra"]}')
    return rows, info, L
def grade(path, tag, arm=None):
    f = f'{OUT}/TABLE_{H}_{tag}.json'; os.path.exists(f) and stop(f'{f} exists: one reading per TAG'); Bd = load_bands(); os.path.exists(CONTROLS) or stop(f'the {H} controls run before any grade')
    C = json.load(open(CONTROLS)); C['bands'] == md5f(BANDS) or stop('controls were run on other bands'); t0 = time.time()
    J = json.load(open(path)); V = J['views']; n0 = len(V)
    if arm is not None: V = [o for o in V if str(o.get('arm')) == arm]
    V or stop(f'no views (arm {arm})'); src = f'{os.path.basename(path)} {md5f(path)}' + (f', arm {arm} ({len(V)} of {n0} views)' if arm else '')
    rows, info, L = table(V, Bd, C, tag, J.get('fed'), src)
    jdump(dict(code=ME, difftable=DT_MD5, bands=md5f(BANDS), controls=md5f(CONTROLS), real=REAL_MD5, tag=tag, arm=arm, views_json=path, views_json_md5=md5f(path), rows=rows, info=info), f)
    open(f[:-5] + '.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print(f'TABLE_{H}_{tag}.json {md5f(f)}, .txt {md5f(f[:-5] + ".txt")}; {time.time() - t0:.0f} s; peak RSS {rss():.2f} GB', flush=True)
# ---------------------------------------------------------------- selftest
def selftest():
    Bd = load_bands(); C = json.load(open(CONTROLS)) if os.path.exists(CONTROLS) else None; L = load_real(); t0 = time.time()
    def view(o):
        return dict(place=o['place'], arm=f'REAL_{H}', shape=list(o['shape']), ctx=float(np.isfinite(fl(o['d_K_other_ink']))), cut=0., lab0=0., reach=5., reach95=5., frames={'E3': 0},
                    E3=dict(depth=list(o['depth']), dose=o['dose'], edge=list(o['edge']), dcv=[list(r) for r in o['dcv']], cen=list(o['cen_off']), grey=o['grey_core_mean']))
    V = [view(o) for o in L]; SH = 'depth o=+1 (E4)'; b = Bd[SH]; hw = (b['hi'] - b['lo']) / 2; j = OFFS.index(1)
    V2 = [view(o) for o in L]
    for v in V2: v['E3']['depth'][j] = fl(v['E3']['depth'][j]) + 3 * hw
    out = []; ok = True
    for nm_, VV, exp_red in (('unshifted', V, set()), (f'{SH} + 3 x half-width ({3 * hw:+.4f})', V2, {SH})):
        rows, info, Lt = table(VV, Bd, C, f'SELFTEST {nm_}', None, f'real {H} letters mapped into the painted format')
        graded = [r for r in rows if r['raw'] != 'n/a']; bad = [r['row'] for r in graded if (r['raw'] == 'RED') != (r['row'] in exp_red)]
        miss = [r['row'] for r in rows if r['raw'] == 'n/a' and r['row'] not in (FEDM, FEDS, FEDC)]; good = not bad and not miss; ok &= good
        out += [f'SELFTEST {nm_}: {len(graded)} graded rows; raw RED: {[r["row"] for r in graded if r["raw"] == "RED"]}; expected RED: {sorted(exp_red)}; unexpected: {bad}; n/a: {miss} -> {"PASS" if good else "FAIL"}']
        out += ['  final words of the expected-RED rows: ' + '; '.join(f'{r["row"]}: {r["word"]}{" MATERIAL" if r["material"] else ""} (paint {r["paint"]:+.4f})' for r in rows if r['row'] in exp_red)] if exp_red else []
        out += ['  ' + x for x in Lt]
    out.append(f'SELFTEST {"PASS" if ok else "FAIL"} (dv_table.py {ME}; BANDS_{H}_TABLE {md5f(BANDS)}; controls {"present" if C else "not run"}); {time.time() - t0:.0f} s; peak RSS {rss():.2f} GB')
    fo = f'{OUT}/SELFTEST_{H}_TABLE.txt'; open(fo, 'w').write('\n'.join(out) + '\n'); print('\n'.join(out)); print(f'SELFTEST_{H}_TABLE.txt {md5f(fo)}'); return ok
if __name__ == '__main__':
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15')
    p = argparse.ArgumentParser(); p.add_argument('cmd', choices=['bands', 'controls', 'grade', 'selftest']); p.add_argument('views', nargs='?'); p.add_argument('tag', nargs='?'); p.add_argument('--arm', default=None)
    p.add_argument('--half', choices=['P4A', 'P4B'], default='P4B'); a = p.parse_args(); set_half(a.half)
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == 'bands': bands()
    elif a.cmd == 'controls': controls()
    elif a.cmd == 'selftest': sys.exit(0 if selftest() else 1)
    else: (a.views and a.tag) or stop('grade VIEWS_JSON TAG [--arm A]'); grade(a.views, a.tag, a.arm)
