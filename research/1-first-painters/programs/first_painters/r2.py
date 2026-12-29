"""the painter lab QC step R2 (PF0LITE_D D3, FROZEN): READER MATCH = argus3 sees synthetic ink like real ink, per strength bin.
Corrected + tested version of READERWORK8's draft from_atra8/d3_r2.py. Gate text (PF0LITE_D.md, D3 md5 185b7f0a):
  'P6-style path AUC vs D1 / D2 decoys within +-.05 of real (faint .66-.69, mid .94, strong .97);
   the P5 recovery histogram within +-10 pp (missed / near-complete shares).'  Per bin PASS iff both pass; R2 PASS iff all 3 bins pass.

SUBCOMMANDS (python -I r2.py <cmd> ...; nice -n 10, <= 6 threads):
 build --config SHIP.json [--gen code/gen.py] [--sig D1_SIGNATURE.json] [--bank the painter lab/cbank/c1] [--n-per-window N] [--dry --limit N]
   Plants with gen.public_variant(cfg) (public surface 13.5, scatter); everything is keyed by gen.cfg_md5(shipping cfg).
   For every D1 TRAIN window (62; reserve / DEV / TEST asserted out): gen.plant() units on the window's teacher-blank papyrus
   (allow = t <= 64 & >= 8 px from t >= 64 & pap & the scorer's 72-px inner margin), bank units from OTHER segments only (and never RES / DEV).
   Synthetic truth: gen's planted SOURCE teacher field (soft values, other ink removed) on the planted halo, so the scorer recomputes units /
   medians / strata on planted ink exactly as on real ink; a planted unit whose ink / near-ink (>= 64) touches real ink (gen min_allow lets
   2 % of the footprint leave 'allow') stays in sv but is neutralised (unscored); the window's REAL ink (t >= 64) = NEUTRAL 100 (>= 64: never blank, and its 8-px 'near' halo is excluded from blank; < 128: never ink);
   0 elsewhere. Only planted units are scored. 'near' check asserted per window (see check_truth).
   Writes BASE/<GEN_VERSION>/r2/<config md5>/ (DRY: .../r2/DRY_<config md5>/) : <win>_S/{sv.npy, truth.npy, pap.npy, planted.npy, win.json} + MANIFEST.json.
 maps SYNTHDIR [--device cpu|mps] [--threads 6]
   
   
 realmaps [--threads 6] [--limit N]
   The same maps on the 62 REAL D1 TRAIN windows into BASE/real_d1_maps/<win>/p1_k+0.npy (+ symlinks to sv / truth / pap / win.json). Report-only row.
 eval SYNTHDIR [--real BASE/real_d1_maps] [--out OUT.json]
   P5-style: per planted unit r at 5 % FPR (READERWORK8 unitscore.score, frame (-8, -8)); per bin (frozen cuts 208 / 226 on the unit's truth median)
   missed (r < .1) and near-complete (r >= .8) shares vs the FROZEN DEV reference (P5_RESULT.json by_stratum bins_5pct '0.0-0.1' / '0.8-1.0'): +-.10.
   P6-style: READERWORK8 ds/p6_decoy.py (db14c5e3, run unchanged: argv ROOT p1_k+0.npy OUT P5_RESULT.json -> frozen cuts) on SYNTHDIR; path AUC d1 / d2
   per bin vs the FROZEN P6E1_RESULT.json path_auc (faint .65625 / .6875, mid .9375 / .9375, strong .96875 / .96875): +-.05 each.
   p6's positive control (strong AUC(D1) > .85) is recorded; if it fails p6 withholds faint / mid and those bins FAIL (uninformative).
   Real D1 TRAIN maps: the same numbers, REPORT-ONLY (never deciding). DRY outputs print no metric values.
Every subcommand asserts md5(LIST_b0c.json) == 1da6cdbc and that no reserved / DEV / TEST / 0841 / 0211 segment is used."""
import sys, os, glob, json, zlib, hashlib, subprocess, time, shutil, argparse, importlib.util
sys.dont_write_bytecode = True   # never write __pycache__ into READERWORK8's read-only ds/
import numpy as np
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
DS = 'LABS/READERWORK/ds'; sys.path.insert(1, DS)
D1ROOT = 'DISK/prizes_renders/READERWORK8/pod_out/a8-d1_salvage/out/d1data/D1'
BANKDIR = 'DISK/prizes_renders/the painter lab/cbank/c1'; SIGF = 'DISK/prizes_renders/READERWORK8/d1out/D1_SIGNATURE.json'
BASE = 'DISK/prizes_renders/the painter lab'; LOGD = 'LABS/first_painters/logs'; PY = sys.executable
MD5 = {'LIST_b0c.json': '1da6cdbcf57055debbbb2dcf4c488542', 'P5_RESULT.json': 'ca1802e90d5b7e8efbdde0b0d6d30142',
       'P6E1_RESULT.json': 'c92fffd36adf9dcb7ac163441c70bc5f', 'p6_decoy.py': 'db14c5e32c45c7e8936011a9329ca392',
       'unitscore.py': '085227e135d9928ef00c5e9ed63de2e9', 'SPLIT.json': 'ed8a708d62705b99c40b9abe6db7137c'}
def md5f(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 24), b''): h.update(c)
    return h.hexdigest()
for _f, _m in MD5.items(): assert md5f(f'{DS}/{_f}') == _m, f'md5 mismatch {_f}'
_rb = open(f'{DS}/LIST_b0c.json', 'rb').read(); RES = {s for v in json.loads(_rb)['reserved'].values() for s in v}
DEVSEGS = {'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE', 'PLACE',
           'PLACE', 'PLACE', 'PLACE'}   # = READERWORK8 ds/d1_fetch.py / d1_measure.py
SPL = {s['seg']: s['split'] for s in json.load(open(f'{DS}/SPLIT.json'))['segments']}
FORBID = RES | DEVSEGS
import unitscore as U
P5 = json.load(open(f'{DS}/P5_RESULT.json')); P6 = json.load(open(f'{DS}/P6E1_RESULT.json'))
CUTS = P5['stratum_cuts_teacher']; assert CUTS == [208.0, 226.0] and P6['cuts'] == CUTS
BINS = ('faint', 'mid', 'strong'); strat = lambda t: 'faint' if t < CUTS[0] else ('mid' if t < CUTS[1] else 'strong')
REF6 = {st: {k: P6['path_auc'][st][k][0] for k in ('d1', 'd2')} for st in BINS}
assert REF6 == {'faint': {'d1': 0.65625, 'd2': 0.6875}, 'mid': {'d1': 0.9375, 'd2': 0.9375}, 'strong': {'d1': 0.96875, 'd2': 0.96875}}, 'frozen P6E1 reference'
assert P6['positive_control_ok'] is True and P6['map'] == 'p1_k+0.npy' and P6['frame'] == [-8, -8] and P5['frame'] == [-8, -8]
REF5 = {st: dict(missed=P5['by_stratum'][st]['bins_5pct']['0.0-0.1'], near_complete=P5['by_stratum'][st]['bins_5pct']['0.8-1.0'],
                 n_units=P5['by_stratum'][st]['n_units']) for st in BINS}
TOL5, TOL6 = .10, .05; NEUTRAL = 100; MARGIN = 72; MAP = 'p1_k+0.npy'
assert 64 < NEUTRAL < 128

def check_seg(seg, name, role=None):
    assert seg not in RES, f'REFUSED reserved segment {seg} ({name})'
    assert seg not in DEVSEGS, f'REFUSED DEV segment {seg} ({name})'
    assert SPL.get(seg) == 'TRAIN', f'REFUSED non-TRAIN segment {seg} ({name})'
    assert not any(x in name for x in ('0841', '0211', 'TEST', 'LIST_9f7', 'devdata')), name
def d1_windows():
    W = sorted(d for d in glob.glob(f'{D1ROOT}/a8_*') if os.path.exists(f'{d}/win.json'))
    for wd in W:
        j = json.load(open(f'{wd}/win.json')); assert j['role'] == 'D1', wd; check_seg(j['seg'], wd)
    assert len(W) == 62, f'expected 62 D1 TRAIN windows, found {len(W)}'
    return W
def wins(root): return sorted(d for d in glob.glob(f'{root}/a8_*') if os.path.exists(f'{d}/win.json'))
def free_gb(p): s = os.statvfs(p); return s.f_bavail * s.f_frsize / 1e9
def atomic_save(f, a): tmp = f + '.tmp.npy'; np.save(tmp, a); os.replace(tmp, f)
def log(msg, f=None):
    line = f'{time.strftime("%H:%M:%S")} {msg}'; print(line, flush=True)
    if f: open(f, 'a').write(line + '\n')

# ---------------------------------------------------------------- build
def check_truth(t_real, ts, pap, fps, scored):
    """The scorer's ink / blank / near rules on the SYNTHETIC truth (unitscore: ink = ts >= 128; near = EDT to ts >= 64 < 8;
    blank = ts <= 64 & ~near & M). fps = per planted unit footprint (bool), scored = per unit flag.
    Asserts: (a) every REAL-ink px (t >= 64) is NEUTRAL in ts (never ink, never blank) and nothing within 8 px of real ink is blank (the 'near'
    exclusion still covers real ink); (b) all ink px lie in SCORED planted footprints and none on real ink; (c) nothing within 8 px of planted
    ink (ts >= 64 in a footprint) is blank. Returns counts."""
    near_s = ndi.distance_transform_edt(~(ts >= 64)) < 8; blank_s = (ts <= 64) & ~near_s & pap
    near_real = ndi.distance_transform_edt(~(t_real >= 64)) < 8; ink = ts >= 128
    fp_all = np.zeros_like(pap); fp_sc = np.zeros_like(pap)
    for f, ok in zip(fps, scored):
        fp_all |= f
        if ok: fp_sc |= f
    assert (ts[t_real >= 64] == NEUTRAL).all(), 'near check (a): real ink not NEUTRAL'
    assert not (blank_s & near_real).any(), 'near check (a): real ink halo counted as blank'
    assert not (ink & ~fp_sc).any() and not (ink & (t_real >= 64)).any(), 'near check (b): ink outside scored planted footprints / on real ink'
    pl64 = fp_all & (ts >= 64)
    if pl64.any(): assert not (blank_s & (ndi.distance_transform_edt(~pl64) < 8)).any(), 'near check (c): planted halo counted as blank'
    blank_o = (t_real <= 64) & ~near_real & pap
    return dict(blank_px=int(blank_s.sum()), blank_px_orig=int(blank_o.sum()), real_ink_px_neutral=int((t_real >= 64).sum()), ink_px=int(ink.sum()),
                ink_off_pap_px=int((ink & ~pap).sum()))
def build(a):
    gp = os.path.abspath(a.gen); spec = importlib.util.spec_from_file_location('gen_r2', gp); gen = importlib.util.module_from_spec(spec); spec.loader.exec_module(gen)
    cfg_ship = json.load(open(a.config)); cm = gen.cfg_md5(cfg_ship); cfg = gen.public_variant(cfg_ship)   # QC record keyed by the SHIPPING md5
    if a.dry: assert a.limit and a.limit <= 4, 'DRY: --limit <= 4 windows (CONTEXT)'
    else: assert not a.limit, '--limit only with --dry (a verdict build uses all 62 windows)'
    W = d1_windows()
    if a.limit: W = W[:: max(1, len(W) // a.limit)][:a.limit]
    sig = None
    if os.path.exists(a.sig): sig = json.load(open(a.sig))
    else: assert a.dry, f'missing D1 signature {a.sig}'
    assert cfg['mode'] == 'bank' or sig is not None, f"mode {cfg['mode']} needs the D1 signature"
    out = f'{a.base}/{gen.GEN_VERSION}/r2/{"DRY_" if a.dry else ""}{cm}' + (f'_n{a.n_per_window}' if a.n_per_window else '')
    assert '0211' not in out and '0841' not in out, f'output path contains 0211 / 0841 (p6_decoy / p1 asserts would refuse it): {out}'
    need = len(W) * 0.032; fg = free_gb(a.base); assert fg - need >= 100, f'T9 floor: free {fg:.0f} GB - {need:.1f} GB < 100 GB'
    os.makedirs(out, exist_ok=True); lf = f'{LOGD}/r2_build_{"DRY_" if a.dry else ""}{cm}.log'
    log(f'build {out} windows {len(W)} free {fg:.0f} GB need {need:.1f} GB gen {gp} {md5f(gp)} mode {cfg["mode"]}', lf)
    man = gen.manifest(cfg_ship, a.sig if sig is not None else None, a.bank, dict(step='R2 build'))
    man.update(DRY=bool(a.dry), NOT_A_RESULT=bool(a.dry), gen_py=gp, gen_py_md5=md5f(gp), r2_py_md5=md5f(os.path.abspath(__file__)), bank_dir=a.bank,
               public_variant=cfg, public_variant_md5=hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
               reserve_md5=MD5['LIST_b0c.json'], neutral_real_ink=NEUTRAL, allow_margin=MARGIN, n_per_window=a.n_per_window or cfg['units_per_window'],
               truth_rule='planted teacher field (gen) on target t < 64 px; target real ink (t >= 64) = NEUTRAL; else 0; a unit whose planted '
                          'ink / near-ink (>= 64) touches real ink is neutralised (unscored)', seed_rule="default_rng(crc32('R2|<cfg seed>|<win>'))", windows={})
    if sig is None: man['d1_signature_md5'] = 'MISSING (DRY only)'
    bank_all = gen.Bank(a.bank, exclude=FORBID); assert bank_all.items and all(it['seg'] not in FORBID for it in bank_all.items)
    for wd in W:
        wn = os.path.basename(wd); j = json.load(open(f'{wd}/win.json')); od = f'{out}/{wn}_S'
        if os.path.exists(f'{od}/win.json'):
            jj = json.load(open(f'{od}/win.json'))
            if jj.get('config_md5') == cm and jj.get('r2_rec') and jj['r2_rec'].get('r2_py_md5') == man['r2_py_md5'] and jj['r2_rec'].get('gen_py_md5') == man['gen_py_md5']:
                man['windows'][wn] = jj['r2_rec']; log(f'skip {wn} (exists, same r2 / gen / config)', lf); continue
        bank = gen.Bank(a.bank, exclude=FORBID | {j['seg']})   # bank from OTHER segments only (never reserve / DEV)
        assert bank.items and all(it['seg'] != j['seg'] and it['seg'] not in FORBID and it['win'] != wn for it in bank.items)
        rs = np.random.default_rng(zlib.crc32(f"R2|{cfg['seed']}|{wn}".encode()))
        sv = np.load(f'{wd}/sv.npy'); t = np.load(f'{wd}/truth.npy'); pap = np.load(f'{wd}/pap.npy'); H, Wd = t.shape
        inner = np.zeros((H, Wd), bool); inner[MARGIN:H - MARGIN, MARGIN:Wd - MARGIN] = True
        allow = (t <= 64) & ~(ndi.distance_transform_edt(~(t >= 64)) < 8) & pap & inner
        o, truth_g, units, masks = gen.plant(sv, allow, bank, cfg, rs, sig, n=a.n_per_window or None)
        assert len(units) == len(masks)
        ts = np.where(t >= 64, NEUTRAL, 0).astype(np.uint8); P = (truth_g > 0) & (t < 64); ts[P] = truth_g[P]   # planted px take the planted teacher value
        lab = np.zeros((H, Wd), np.uint8); fps, scored = [], []
        for i, (u, m) in enumerate(zip(units, masks)):
            assert u['seg'] != j['seg'] and u['seg'] not in FORBID and not u['src'].startswith(wn), u
            bb = np.zeros((H, Wd), bool); bb[u['y0']:u['y0'] + u['h'], u['x0']:u['x0'] + u['w']] = True
            fp = bb & (ndi.distance_transform_edt(~m) <= 13) & (truth_g > 0) if m.any() else bb & (truth_g > 0)   # dil = 12-px dilation of the mask
            lab[fp] = i + 1; hit = fp & (truth_g >= 64) & (t >= 64)
            u['mask_px'] = int(m.sum()); u['on_real_ink_px'] = int(hit.sum())
            u['mask_min_dist_real_ink'] = float(ndi.distance_transform_edt(~(t >= 64))[m].min()) if m.any() and (t >= 64).any() else None
            u['scored'] = bool(u['on_real_ink_px'] == 0 and m.any())
            if not u['scored']: ts[fp & (ts >= 64)] = NEUTRAL   # stays planted in sv, but never ink and never blank
            u['tmed_truth_mask'] = float(np.median(ts[m])) if m.any() else None; u['stratum_truth_mask'] = strat(u['tmed_truth_mask']) if m.any() else None
            fps.append(fp); scored.append(u['scored'])
        chk = check_truth(t, ts, pap, fps, scored)
        msc = np.zeros((H, Wd), bool)
        for m, ok in zip(masks, scored):
            if ok: msc |= m
        chk['ink_vs_scored_masks_xor_px'] = int(((ts >= 128) ^ msc).sum())
        tmp = od + '.tmp'; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
        np.save(f'{tmp}/sv.npy', o); np.save(f'{tmp}/truth.npy', ts); np.save(f'{tmp}/pap.npy', pap); np.save(f'{tmp}/planted.npy', lab)
        rec = dict(src_win=wn, seg=j['seg'], r2_py_md5=man['r2_py_md5'], gen_py_md5=man['gen_py_md5'], n_units=len(units), n_scored=int(sum(scored)),
                   check=chk, md5={f: md5f(f'{tmp}/{f}') for f in ('sv.npy', 'truth.npy', 'pap.npy', 'planted.npy')})
        json.dump(dict(j, role='SYNTH_R2', DRY=bool(a.dry), src_win=wn, units=units, gen_version=gen.GEN_VERSION, config_md5=cm, r2_rec=rec),
                  open(f'{tmp}/win.json', 'w'), indent=1, default=float)
        shutil.rmtree(od, ignore_errors=True); os.replace(tmp, od); man['windows'][wn] = rec
        log(f'{wn} units {len(units)} scored {int(sum(scored))} ' + ' '.join(f'{k}={v}' for k, v in chk.items()), lf)
    man['n_windows'] = len(man['windows']); man['n_units'] = sum(r['n_units'] for r in man['windows'].values()); man['n_scored'] = sum(r['n_scored'] for r in man['windows'].values())
    json.dump(man, open(f'{out}/MANIFEST.json', 'w'), indent=1, sort_keys=True, default=float)
    log(f'build done {out} MANIFEST md5 {md5f(f"{out}/MANIFEST.json")}', lf); print(out)

# ---------------------------------------------------------------- maps
def run_maps(W, device, threads, lf, tag):
    os.environ['OMP_NUM_THREADS'] = str(threads); import a3k0, cv2; cv2.setNumThreads(int(threads))
    a3k0.check_verbatim(); a3k0.load(device, threads); T = []
    for n, wd in enumerate(W):
        f = f'{wd}/{MAP}'
        if os.path.exists(f): log(f'{tag} skip {os.path.basename(wd)} (exists)', lf); continue
        t0 = time.time(); c0 = time.process_time()
        m = a3k0.predict(np.load(f'{wd}/sv.npy')[6:23].astype(np.float32)).astype(np.float16); atomic_save(f, m)
        json.dump(dict(device=device, threads=threads, a3k0_md5=md5f(f'{HERE}/a3k0.py'), map_md5=md5f(f), wall_s=time.time() - t0, cpu_s=time.process_time() - c0),
                  open(f'{wd}/p1_k+0.meta.json', 'w'), indent=1)
        T.append(time.time() - t0); eta = np.mean(T) * (len(W) - n - 1)
        log(f'{tag} {n + 1}/{len(W)} {os.path.basename(wd)} wall {T[-1]:.1f}s cpu {time.process_time() - c0:.0f}s ETA {eta / 60:.1f} min', lf)
    log(f'{tag} END {sum(os.path.exists(f"{w}/{MAP}") for w in W)}/{len(W)}', lf)
def maps(a):
    W = wins(a.synthdir); assert W, a.synthdir
    for wd in W:
        j = json.load(open(f'{wd}/win.json')); assert j['role'] == 'SYNTH_R2'; check_seg(j['seg'], wd)
    run_maps(W, a.device, a.threads, f'{LOGD}/r2_maps_{os.path.basename(a.synthdir)}.log', 'maps')
def realmaps(a):
    W = d1_windows(); out = f'{a.base}/real_d1_maps'; os.makedirs(out, exist_ok=True); R = []
    if a.limit: W = W[:a.limit]
    for wd in W:
        od = f'{out}/{os.path.basename(wd)}'; os.makedirs(od, exist_ok=True)
        for f in ('sv.npy', 'truth.npy', 'pap.npy', 'win.json'):
            if not os.path.lexists(f'{od}/{f}'): os.symlink(f'{wd}/{f}', f'{od}/{f}')
        R.append(od)
    run_maps(R, 'cpu', a.threads, f'{LOGD}/r2_realmaps.log', 'realmaps')

# ---------------------------------------------------------------- eval
def p5like(root):
    rows = []
    for wd in wins(root):
        if not os.path.exists(f'{wd}/{MAP}'): continue
        o = U.score(U.Win(wd), np.load(f'{wd}/{MAP}').astype(np.float32), -8, -8)
        if o is None: continue
        o = o[0.05]; rows += [dict(win=os.path.basename(wd), st=strat(float(tm)), tmed=float(tm), r=float(r)) for tm, r in zip(o['tmed'], o['r'])]
    out = {}
    for st in BINS:
        r = np.array([x['r'] for x in rows if x['st'] == st])
        out[st] = dict(n=int(len(r)), missed=float((r < .1).mean()) if len(r) else None, near_complete=float((r >= .8).mean()) if len(r) else None)
    return out, rows
def p6like(root, of):
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '6'))
    p = subprocess.run([PY, '-I', '-B', f'{DS}/p6_decoy.py', root, MAP, of, f'{DS}/P5_RESULT.json'], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr[-3000:]
    R = json.load(open(of)); assert R['cuts'] == CUTS and R['map'] == MAP and R['frame'] == [-8, -8]; return R
def evaluate(a):
    sd = os.path.abspath(a.synthdir); man = json.load(open(f'{sd}/MANIFEST.json')); dry = bool(man.get('DRY')); assert dry == os.path.basename(sd).startswith('DRY_')
    W = wins(sd)
    for wd in W:
        j = json.load(open(f'{wd}/win.json')); check_seg(j['seg'], wd); assert j['config_md5'] == man['config_md5'] and bool(j['DRY']) == dry
        for u in j['units']: assert u['seg'] != j['seg'] and u['seg'] not in FORBID, (wd, u['seg'])
        assert os.path.exists(f'{wd}/{MAP}'), f'missing map {wd}'
    devs = [json.load(open(f'{wd}/p1_k+0.meta.json'))['device'] if os.path.exists(f'{wd}/p1_k+0.meta.json') else 'unknown' for wd in W]
    if not dry: assert len(W) == 62 == man['n_windows'], 'verdict eval needs all 62 synthetic windows with maps'
    out = a.out or f'{sd}/R2_EVAL{"_DRY" if dry else ""}.json'
    s5, s5rows = p5like(sd); s6 = p6like(sd, f'{sd}/R2_P6_synth.json'); pa = s6.get('path_auc', {})
    R = dict(DRY=dry, NOT_A_RESULT=dry, synthdir=sd, manifest_md5=md5f(f'{sd}/MANIFEST.json'), config_md5=man['config_md5'], gen_version=man['gen_version'],
             r2_py_md5=md5f(os.path.abspath(__file__)), ref_md5={k: MD5[k] for k in ('P5_RESULT.json', 'P6E1_RESULT.json', 'p6_decoy.py', 'unitscore.py')},
             ref_frozen=dict(p5=REF5, p6=REF6, cuts=CUTS, tol_p5=TOL5, tol_p6=TOL6), n_windows=len(W),
             map_devices={d: devs.count(d) for d in sorted(set(devs))},
             synth=dict(p5=s5, p6=pa, p6_n_paths=s6.get('n_paths'), p6_drop_rate=s6.get('drop_rate'), p6_positive_control_ok=s6.get('positive_control_ok'),
                        p6_withheld=s6.get('path_auc_withheld')), bins={})
    for st in BINS:
        x = s5[st]; ok5 = x['n'] > 0 and abs(x['missed'] - REF5[st]['missed']) <= TOL5 + 1e-12 and abs(x['near_complete'] - REF5[st]['near_complete']) <= TOL5 + 1e-12
        q = pa.get(st, {}); ok6 = all(q.get(k) and q[k][0] is not None and abs(q[k][0] - REF6[st][k]) <= TOL6 + 1e-12 for k in ('d1', 'd2'))
        R['bins'][st] = dict(p5_pass=bool(ok5), p6_pass=bool(ok6), PASS=bool(ok5 and ok6), synth_p5=x, synth_p6={k: q.get(k) for k in ('d1', 'd2')},
                             ref_p5=REF5[st], ref_p6=REF6[st])
    R['R2_PASS'] = all(v['PASS'] for v in R['bins'].values())
    rr = a.real or f'{BASE}/real_d1_maps'; RW = [w for w in wins(rr) if os.path.exists(f'{w}/{MAP}')] if os.path.isdir(rr) else []
    if RW:
        for wd in RW: check_seg(json.load(open(f'{wd}/win.json'))['seg'], wd)
        r5, _ = p5like(rr); r6 = p6like(rr, f'{sd}/R2_P6_realtrain.json')
        R['real_train_REPORT_ONLY'] = dict(n_windows_with_maps=len(RW), complete=len(RW) == 62, p5=r5, p6=r6.get('path_auc'),
                                           p6_positive_control_ok=r6.get('positive_control_ok'), note='argus3 was trained on these TRAIN segments: in-sample')
    else: R['real_train_REPORT_ONLY'] = 'no real D1 maps found'
    R['validity_notes'] = ['frozen reference = DEV (inside argus3 training corpus, optimistic); synthetic backgrounds = D1 TRAIN windows (also in argus3 training)',
                           'bank residuals carry real background-estimate error (D1 self-check floor)', 'per-bin n reported; no minimum n in the frozen rule']
    json.dump(R, open(out, 'w'), indent=1, default=float)
    if dry:   # CONTEXT: no metric value from a DRY run is reported anywhere -> print structure / counts only
        print('DRY eval written (NOT A RESULT):', out, 'n_windows', len(W), 'units per bin', {st: s5[st]['n'] for st in BINS},
              'p6 paths', s6.get('n_paths'), 'real windows with maps', len(RW))
    else:
        print(json.dumps(R['bins'], indent=1, default=float), 'R2 PASS:', R['R2_PASS'])

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('build'); b.add_argument('--gen', default=f'{HERE}/gen.py'); b.add_argument('--config', required=True); b.add_argument('--sig', default=SIGF)
    b.add_argument('--bank', default=BANKDIR); b.add_argument('--base', default=BASE); b.add_argument('--dry', action='store_true'); b.add_argument('--limit', type=int, default=0)
    b.add_argument('--n-per-window', type=int, default=0, help='units attempted per window (0 = cfg units_per_window); more = more scored units per bin')
    m = sp.add_parser('maps'); m.add_argument('synthdir'); m.add_argument('--device', default='cpu', choices=('cpu', 'mps')); m.add_argument('--threads', type=int, default=6)
    r = sp.add_parser('realmaps'); r.add_argument('--threads', type=int, default=6); r.add_argument('--base', default=BASE); r.add_argument('--limit', type=int, default=0)
    e = sp.add_parser('eval'); e.add_argument('synthdir'); e.add_argument('--real', default=None); e.add_argument('--out', default=None)
    a = ap.parse_args(); assert getattr(a, 'threads', 6) <= 6
    {'build': build, 'maps': maps, 'realmaps': realmaps, 'eval': evaluate}[a.cmd](a)
