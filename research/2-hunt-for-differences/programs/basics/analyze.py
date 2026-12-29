"""lab basics analysis of out/BASICS.json -> out/TABLES.txt, out/TABLES.json. Implements PF0_BASICS e74f3453's flags as filed. Place means and 99 % intervals: tratio.est (places resampled), real and synthetic alike.
Profile-derived quantities (half / quarter fall-off sd, peak offset of the mean depth profile): place bootstrap, 2000 draws, 99 %."""
import os, sys, json
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import numpy as np
import tratio as TR
HERE = f'{LB}/basics'; J = json.load(open(os.environ.get('BASICS_JSON', f'{HERE}/out/BASICS.json'))); TO = os.environ.get('BASICS_TABLES', f'{HERE}/out'); R = J['real']; S = J['syn']; ARMS = ['MX', 'FS', 'FM', 'FE']
BN = ['<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8', '8..11']; BC = np.array([-7, -5, -3, -1, 1, 3, 5, 7, 9.5]); OFFS = list(range(-3, 9)); RING = .013
OUT = []; TAB = {}
def pr(*a): s = ' '.join(str(x) for x in a); print(s); OUT.append(s)
def arr(L, key, idx=None):
    v = []
    for o in L:
        x = o.get(key)
        if x is None: v.append(np.nan); continue
        x = np.asarray(x, float); v.append(float(x[idx]) if idx is not None else float(x))
    return np.array(v, float)
def est(v, place):
    ok = np.isfinite(v); place = np.asarray(place)
    if ok.sum() < 20 or len(set(place[ok])) < 5: return (np.nan, np.nan, np.nan, 0)
    return TR.est(v[ok][None], place[ok])
rp = np.array([o['place'] for o in R])
def views(arm, side=None): V = S[arm]['views']; return [o for o in V if side is None or o['view'] == side]
def sp(arm, side=None): return np.array([o['place'] for o in views(arm, side)])
def f3(e): return f'{e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]' if np.isfinite(e[0]) else 'n/a'
def flag_real(er, ea, log=True):
    if not (np.isfinite(er[0]) and np.isfinite(ea[0])): return ''
    out = ea[0] < er[1] or ea[0] > er[2]; big = abs(ea[0] - er[0]) >= .02 if log else (abs(ea[0] - er[0]) >= .25 * abs(er[0]) if er[0] != 0 else True)
    return 'FLAG' if out and big else ''
def row(name, kr, ka=None, idx=None, log=True, shift=0.):
    """real key kr vs synthetic key ka (default kr) per arm; shift subtracted from real (the ring)"""
    ka = ka or kr; er = est(arr(R, kr, idx) - shift, rp); line = [f'{name:28s} REAL {f3(er)}']; d = {'REAL': er}
    for a in ARMS:
        ea = est(arr(views(a), ka, idx), sp(a)); fl = flag_real(er, ea, log); d[a] = ea + (fl,); line.append(f'{a} {ea[0]:+.3f}{" " + fl if fl else ""} (d {ea[0] - er[0]:+.3f})')
    pr(' | '.join(line)); TAB[name] = d; return d
def srow(name, key, idx=None, thr=None, absv=False, side=None):
    line = [f'{name:28s}']; d = {}
    for a in ARMS:
        v = arr(views(a, side), key, idx); v = np.abs(v) if absv else v; e = est(v, sp(a, side)); fl = 'FLAG' if thr is not None and np.isfinite(e[0]) and thr(e[0]) else ''; d[a] = e + (fl,); line.append(f'{a} {f3(e)}{" " + fl if fl else ""}')
    pr(' | '.join(line)); TAB[name] = d; return d
# ---- place bootstrap for profile-derived numbers
def boot_prof(M, place, fn, nb=2000, seed=59):
    """M (n, k) per-letter profiles -> fn(place-mean profile), with a 99 % place bootstrap"""
    pl, g = np.unique(place, return_inverse=True); P = np.stack([np.nanmean(M[g == i], 0) for i in range(len(pl))]); v = fn(np.nanmean(P, 0)); rng = np.random.default_rng(seed)
    B = [fn(np.nanmean(P[rng.integers(0, len(pl), len(pl))], 0)) for _ in range(nb)]; B = np.array(B, float); return float(v), float(np.nanpercentile(B, .5)), float(np.nanpercentile(B, 99.5))
def fall(p, frac):
    """sd at which the profile first falls to frac x its deep level (bin <= -6), linear between bin centres; nan if never"""
    d = p[0]
    if not np.isfinite(d) or d <= 0: return np.nan
    t = frac * d
    for j in range(1, len(p)):
        if np.isfinite(p[j]) and p[j] <= t: return float(BC[j - 1] + (BC[j] - BC[j - 1]) * (p[j - 1] - t) / (p[j - 1] - p[j])) if p[j - 1] != p[j] else float(BC[j])
    return np.nan
pr(f'lab basics analysis of BASICS.json (code {J["code"]}): real TR2 (i) {len(R)} letters / {len(set(rp))} places; drops {J["real_drop"]}; synthetic {", ".join(f"{a} {len(views(a))} views" for a in ARMS)}; place = window (synthetic), place (real)')
pr('\n== 1. FOOTPRINT / WIDTH (support = |P| >= 1 grey level on any layer)')
srow('support area / |K|', 'area_sup_K', thr=lambda x: x > 1.5); srow('m area / |K|', 'area_m_K'); srow('IoU(support, K)', 'iou_sup_K'); srow('IoU(m, K)', 'iou_m_K')
srow('support reach sd p95 (px)', 'reach95'); srow('support reach sd max (px)', 'reach_max')
row('stroke width of K (px)', 'shape', 'shape', idx=5, log=False); srow('stroke width of support (px)', 'w_sup'); srow('stroke width of m (px)', 'w_m')
pr('fall-off from K (sd where the EDGE profile reaches 1/2 and 1/4 of its deep level; real net of the ring .013; place bootstrap 99 %):')
ER = np.stack([np.asarray(o['edge'], float) for o in R]) - RING; FO = {}
for frac in (.5, .25):
    er = boot_prof(ER, rp, lambda p: fall(p, frac)); line = [f'  1/{int(1 / frac)} at sd: REAL {f3(er)}']; FO[frac] = {'REAL': er}
    for a in ARMS:
        Ea = np.stack([np.asarray(o.get('edge', [np.nan] * 9), float) for o in views(a)]); ea = boot_prof(Ea, sp(a), lambda p: fall(p, frac)); fl = 'FLAG' if (ea[0] < er[1] or ea[0] > er[2]) and abs(ea[0] - er[0]) >= .25 * abs(er[0]) else ''
        FO[frac][a] = ea + (fl,); line.append(f'{a} {ea[0]:+.2f}{" " + fl if fl else ""}')
    pr(' | '.join(line))
TAB['falloff'] = FO
pr('\n== 2. LABEL ALIGNMENT (trained label: view a 1 on K_a & ~m_b, 0 on K_b & ~m_a & blank, 255 elsewhere)')
srow('support outside K (share)', 'sup_out_K', thr=lambda x: x > .25); srow('K with no paint (share)', 'K_no_paint', thr=lambda x: x > .05)
srow('paint mass on label 1', 'mass_lab1'); srow('paint mass on label 0', 'mass_lab0'); srow('paint mass on label 255', 'mass_lab255'); srow('paint mass outside K', 'mass_out_K')
srow('K labelled 1 (share of K)', 'K_lab1'); srow('label-1 px painted', 'lab1_painted'); srow('label-0 px painted', 'lab0_painted'); srow('K_a cut by m_b (view a)', 'K_cut_by_mb', side='a')
srow('centroid offset y (px)', 'cen_off', idx=0, thr=lambda x: abs(x) > .5); srow('centroid offset x (px)', 'cen_off', idx=1, thr=lambda x: abs(x) > .5)
srow('FED centroid off y (px)', 'fed_cen_off', idx=0, thr=lambda x: abs(x) > .5); srow('FED centroid off x (px)', 'fed_cen_off', idx=1, thr=lambda x: abs(x) > .5)
for a in ARMS:
    V = views(a); un = arr(V, 'iou_sup_K'); fl = {k: float(np.nanmean(arr(V, k) >= un)) for k in ('iou_flipLR', 'iou_flipUD', 'iou_T')}; pr(f'  {a}: share of views with flipped IoU >= unflipped: {fl}{" FLAG" if max(fl.values()) > .05 else ""}'); TAB.setdefault('flip', {})[a] = fl
ey = est(arr(R, 'cen_off', 0), rp); ex = est(arr(R, 'cen_off', 1), rp); pr(f'REAL: rise centroid (within 8 px of K) - K centroid: y {f3(ey)}, x {f3(ex)} px (FLAG if |mean| > .5: {"FLAG" if max(abs(ey[0]), abs(ex[0])) > .5 else "no"})')
sh = {k: est(np.array([o['rise_shift'][k] for o in R]), rp)[0] for k in R[0]['rise_shift']}; best = max(sh, key=sh.get); pr(f'REAL: mean s+1..s+2 rise over K shifted (dy,dx): argmax {best}; at 0,0 {sh["0,0"]:.3f}, best {sh[best]:.3f}'); TAB['real_align'] = dict(cy=ey, cx=ex, shift=sh, best=best)
pr('\n== 3. DEPTH (log mean ratio over K by offset o = z - round(s))')
for j, o in enumerate(OFFS): row(f'depth o={o:+d}', 'depth', idx=j)
DR = np.stack([np.asarray(o['depth'], float) for o in R]); pk = lambda p: OFFS[int(np.nanargmax(p))]; cen = lambda p: float(np.nansum(np.clip(p, 0, None) * np.array(OFFS)) / max(np.nansum(np.clip(p, 0, None)), 1e-9))
pr(f'  peak offset of the mean profile: REAL {boot_prof(DR, rp, pk)}; ' + '; '.join(f'{a} {boot_prof(np.stack([np.asarray(o.get("depth", [np.nan] * 12), float) for o in views(a)]), sp(a), pk)}' for a in ARMS))
pr(f'  positive-mass depth centroid: REAL {f3(boot_prof(DR, rp, cen))}; ' + '; '.join(f'{a} {f3(boot_prof(np.stack([np.asarray(o.get("depth", [np.nan] * 12), float) for o in views(a)]), sp(a), cen))}' for a in ARMS))
PL = np.stack([np.asarray(o.get('pl_depth', [np.nan] * 12), float) for o in R]); pr('  placebo N2 - N1 depth profile (place means): ' + ' '.join(f'{x:+.3f}' for x in np.nanmean(np.stack([np.nanmean(PL[rp == p], 0) for p in set(rp)]), 0)))
srow('paint mass on air side', 'mass_air', thr=lambda x: x > .05); srow('mass on window-label 1 off K', 'mass_on_box1', thr=lambda x: x > .05); srow('mass on window-label 255 off K', 'mass_on_box255', thr=lambda x: x > .05)
for a in ARMS: pk_ = [o.get('peak_off') for o in views(a) if o.get('peak_off') is not None]; pr(f'  {a}: per-view paint peak offset: median {np.median(pk_):+.1f}, IQR {np.percentile(pk_, 25):+.1f}..{np.percentile(pk_, 75):+.1f}')
pr('\n== 4. DOSE (core rise, mean of r+1, r+2 log mean ratio over CORE)')
dR = row('dose (core rise)', 'dose'); vr = arr(R, 'dose'); vr = vr[np.isfinite(vr)]; vp = arr(R, 'pl_dose'); vp = vp[np.isfinite(vp)]; sdt = float(np.sqrt(max(vr.var() - vp.var(), 0)))
pr(f'  REAL letters {len(vr)}: min {vr.min():+.3f} p1 {np.percentile(vr, 1):+.3f} p10 {np.percentile(vr, 10):+.3f} median {np.median(vr):+.3f} p90 {np.percentile(vr, 90):+.3f} p99 {np.percentile(vr, 99):+.3f} max {vr.max():+.3f}; sd {vr.std():.3f}; placebo sd {vp.std():.3f} (mean {vp.mean():+.3f}); sd net of placebo {sdt:.3f}')
TAB['dose_real'] = dict(n=len(vr), q=[float(np.percentile(vr, q)) for q in (0, 1, 10, 50, 90, 99, 100)], sd=float(vr.std()), pl_sd=float(vp.std()), sd_true=sdt)
for a in ARMS:
    v = arr(views(a), 'dose'); v = v[np.isfinite(v)]; hi = np.mean(vr) + 2.326 * sdt; lo = np.mean(vr) - 2.326 * sdt
    d = dict(n=len(v), q=[float(np.percentile(v, q)) for q in (0, 1, 10, 50, 90, 99, 100)], sd=float(v.std()), above_max=float((v > vr.max()).mean()), above_p99=float((v > np.percentile(vr, 99)).mean()), below_min=float((v < vr.min()).mean()), below_p1=float((v < np.percentile(vr, 1)).mean()), above_true99=float((v > hi).mean()), below_true1=float((v < lo).mean()))
    TAB.setdefault('dose_arm', {})[a] = d; pr(f'  {a} views {len(v)}: min {d["q"][0]:+.3f} p10 {d["q"][2]:+.3f} median {d["q"][3]:+.3f} p90 {d["q"][4]:+.3f} max {d["q"][6]:+.3f}; sd {d["sd"]:.3f}; > real max {d["above_max"]:.3f}, > real p99 {d["above_p99"]:.3f}, < real min {d["below_min"]:.3f}, < real p1 {d["below_p1"]:.3f}; outside real mean +- 2.33 sd_true: above {d["above_true99"]:.3f}, below {d["below_true1"]:.3f}')
pr('\n== 5. EDGE (log mean ratio over r+1..r+3 by sd from K; real net of the ring .013 for the flags)')
er_ring = est(arr(R, 'ring_dose'), rp); pr(f'  own ring (8-20 px) offset, real own - NEAR 1 at r+1..r+2: {f3(er_ring)} (REALISM2 pinned .013)')
REALISM2 = [.121, .103, .096, .085, .076, .067, .055, .042]
for j, b in enumerate(BN):
    d = row(f'edge {b}', 'edge', idx=j, shift=RING); raw = est(arr(R, 'edge', j), rp); plc = est(arr(R, 'pl_edge', j), rp)
    pr(f'      real raw {f3(raw)}; REALISM2 REAL - NEAR {REALISM2[j] if j < 8 else "n/a"}; placebo N2 - N1 {f3(plc)}')
pr('\n== 6. TEXTURE (dCV over CORE vs reference; GAPFILL letter - placebo beside: s+1 FINE -.071 MIDDLE -.062; s+2 -.062 / -.040)')
for i, z in enumerate(('r+1', 'r+2')):
    for b, nm in enumerate(('FINE', 'MIDDLE')):
        R2 = [dict(o, _v=np.asarray(o['dcv'], float)[i, b], _p=np.asarray(o['pl_dcv'], float)[i, b] if o.get('pl_dcv') is not None else np.nan) for o in R]; er = est(np.array([o['_v'] for o in R2]), rp); ep = est(np.array([o['_p'] for o in R2]), rp)
        line = [f'dCV {nm} {z}'.ljust(28) + f' REAL {f3(er)} (placebo {ep[0]:+.3f})']; d = {'REAL': er}
        for a in ARMS: v = np.array([np.asarray(o['dcv'], float)[i, b] if o.get('dcv') is not None else np.nan for o in views(a)]); ea = est(v, sp(a)); fl = flag_real(er, ea); d[a] = ea + (fl,); line.append(f'{a} {ea[0]:+.3f}{" " + fl if fl else ""}')
        pr(' | '.join(line)); TAB[f'dcv {nm} {z}'] = d
pr('\n== 7. INPUT SCALING (fed Mix batches, normalised units, augmentation included)')
for a in ARMS:
    F = S[a]['fed']; ln = []
    for kind in ('real_ink', 'blank', 'syn'):
        G = [f for f in F if f['kind'] == kind]; con = [f['con'] for f in G if f['con'] is not None]
        ln.append(f'{kind}: n {len(G)} mean {np.mean([f["mean"] for f in G]):+.3f} std {np.mean([f["std"] for f in G]):.3f} p01 {np.mean([f["p01"] for f in G]):+.2f} p99 {np.mean([f["p99"] for f in G]):+.2f} finite {all(f["finite"] for f in G)} lab1/0/255 px {np.mean([f["n1"] for f in G]):.0f}/{np.mean([f["n0"] for f in G]):.0f}/{np.mean([f["n255"] for f in G]):.0f} contrast {np.mean(con) if con else float("nan"):+.3f} (n {len(con)})')
    ri = [f for f in F if f['kind'] == 'real_ink']; sy = [f for f in F if f['kind'] == 'syn']; dm = abs(np.mean([f['mean'] for f in sy]) - np.mean([f['mean'] for f in ri])); ds = abs(np.mean([f['std'] for f in sy]) - np.mean([f['std'] for f in ri]))
    cr = np.mean([f['con'] for f in ri if f['con'] is not None]); cs = np.mean([f['con'] for f in sy if f['con'] is not None]); ratio = cs / cr if cr else np.nan
    fl = 'FLAG' if dm > .25 or ds > .25 or not (.5 <= ratio <= 2) or not all(f['finite'] for f in F) else ''
    nb = len(F) // 16; sh1 = np.mean([sum(F[b * 16 + q]['n1'] for q in (6, 7, 14, 15)) / max(sum(F[b * 16 + q]['n1'] for q in range(16)), 1) for b in range(nb)])
    pr(f'  {a}: ' + ' || '.join(ln)); pr(f'     |mean diff| syn - real_ink {dm:.3f}, |std diff| {ds:.3f}, contrast ratio syn / real_ink {ratio:.2f}, share of label-1 px from swap slots {sh1:.3f} {fl}')
    TAB.setdefault('fed', {})[a] = dict(dmean=dm, dstd=ds, con_ratio=ratio, con_real=cr, con_syn=cs, lab1_share_syn=sh1, flag=fl)
    cz_r = np.nanmean([f['conz'] for f in ri if f['conz'] is not None], 0); cz_s = np.nanmean([f['conz'] for f in sy if f['conz'] is not None], 0); pr('     per-layer label contrast real_ink: ' + ' '.join(f'{x:+.2f}' for x in cz_r)); pr('     per-layer label contrast syn     : ' + ' '.join(f'{x:+.2f}' for x in cz_s))
srow('clipped-at-255 share of painted voxels', 'clip255'); row('host grey at r+1 in CORE', 'grey_core_mean', log=False)
srow('FED contrast (pre-aug crop)', 'fed_contrast'); srow('FED bare contrast (same px)', 'fed_bare_contrast')
pr('\n== 8. LETTERS AND CONTEXT (synthetic view a = K_a; real K)')
for j, nm in enumerate(('K area (px)', 'K bbox h', 'K bbox w', 'K components', 'K axis angle (deg)')):
    er = est(np.array([o['shape'][j] for o in R], float), rp); line = [f'{nm:28s} REAL {f3(er)}']; d = {'REAL': er}
    for a in ARMS: v = np.array([o['shape'][j] for o in views(a, 'a')], float); ea = est(v, sp(a, 'a')); fl = flag_real(er, ea, False); d[a] = ea + (fl,); line.append(f'{a} {ea[0]:.2f}{" " + fl if fl else ""}')
    pr(' | '.join(line)); TAB[nm] = d
srow('K_a - K_b centroid dist (px)', 'dKab', side='a'); srow('K_b inside m_a (share)', 'Kb_in_ma', side='a'); er = est(arr(R, 'd_K_other_ink'), rp); pr(f'REAL: distance from K to the nearest other labelled ink {f3(er)} px (no-other-ink letters: {int(np.isnan(arr(R, "d_K_other_ink")).sum())})')
srow('d K to real ink in host (px)', 'd_K_box1'); srow('K on window label 1 (real ink)', 'K_on_box1'); srow('K on window label 0 (blank)', 'K_on_box0'); srow('tile share on label 1', 'tile_box1')
pr(f'REAL: share of K on window label 1: {f3(est(arr(R, "lab_on_K_ink"), rp))}')
for a in ARMS: eq = [o.get('ink_K_eq') for o in views(a, 'a')]; pr(f'  {a}: ink.K == lab[i] == 1 in {np.mean([bool(x) for x in eq]):.3f} of views a')
json.dump(TAB, open(f'{TO}/TABLES.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)); open(f'{TO}/TABLES.txt', 'w').write('\n'.join(OUT) + '\n')
