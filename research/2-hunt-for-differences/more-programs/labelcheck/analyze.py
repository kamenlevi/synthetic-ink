"""lab labelcheck analysis of out/LABELCHECK.json -> out/TABLES.txt, out/TABLES.json, and the word (PF0_LABELCHECK). Place-resampled 99 % intervals, 4000 draws, seed 59, tratio.est's weights (sqrt n per place).
"""
import os, sys, json
sys.path[:0] = ['LABS/tratio']
import numpy as np
import tratio as TR
HERE = 'LABS/labelcheck'; F = sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/out/LABELCHECK.json'; TO = os.path.dirname(os.path.abspath(F))
J = json.load(open(F)); S6 = [tuple(x) for x in J['S6']]; I00 = S6.index((0, 0)); PLANT = tuple(J['plant']); NB = 4000
BN = ['<=-6', '-6..-4', '-4..-2', '-2..0', '0..2', '2..4', '4..6', '6..8', '8..11']
OUT = []; TAB = {}
def pr(*a): s = ' '.join(str(x) for x in a); print(s); OUT.append(s)
def pooled(M, place, nb=NB, seed=59):
    """M (n, k) per-letter rows, nan allowed -> (full pooled k-vector, (nb, k) place-resampled pooled vectors); weights sqrt(n_p) x draw count, as tratio.est"""
    pl, g = np.unique(np.asarray(place), return_inverse=True); n = np.bincount(g, minlength=len(pl)).astype(float)
    PM = np.stack([np.nanmean(M[g == i], 0) if np.isfinite(M[g == i]).any() else np.full(M.shape[1], np.nan) for i in range(len(pl))]); fin = np.isfinite(PM); PMz = np.where(fin, PM, 0.)
    def f(c): wt = (np.sqrt(n) * c)[:, None] * fin; return (wt * PMz).sum(0) / np.where(wt.sum(0) > 0, wt.sum(0), np.nan)
    rng = np.random.default_rng(seed); B = np.stack([f(np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl)).astype(float)) for _ in range(nb)]); return f(np.ones(len(pl))), B, len(pl)
def am(v): return S6[int(np.nanargmax(v))]
def q99(x): x = np.asarray(x, float); x = x[np.isfinite(x)]; return (float(np.percentile(x, .5)), float(np.percentile(x, 99.5))) if len(x) else (np.nan, np.nan)
def read(name, M, place):
    """pooled surface -> argmax, its per-axis 99 % interval over the draws, rise at best / (0, 0), the gain (best fixed) with 99 %"""
    v, B, npl = pooled(M, place); best = am(v); jb = S6.index(best); arg = np.array([am(b) for b in B]); iy, ix = q99(arg[:, 0]), q99(arg[:, 1]); g = B[:, jb] - B[:, I00]
    d = dict(n=int(len(M)), places=npl, best=best, iy=iy, ix=ix, excl00=bool(not (iy[0] <= 0 <= iy[1]) or not (ix[0] <= 0 <= ix[1])), rise_best=float(v[jb]), rise_00=float(v[I00]), rise_00_ci=q99(B[:, I00]), gain=float(v[jb] - v[I00]), gain_ci=q99(g), share_draws_at_best=float(np.mean([tuple(a) == best for a in arg])), share_draws_at_00=float(np.mean([tuple(a) == (0, 0) for a in arg])), surface=v.tolist())
    pr(f'{name:44s} n {d["n"]:4d} / {npl:2d} pl | best (dy,dx) {best} [dy {iy[0]:+.0f}..{iy[1]:+.0f}, dx {ix[0]:+.0f}..{ix[1]:+.0f}] excl (0,0) {d["excl00"]} | rise best {v[jb]:+.3f} at (0,0) {v[I00]:+.3f} [{d["rise_00_ci"][0]:+.3f}, {d["rise_00_ci"][1]:+.3f}] | gain {d["gain"]:+.4f} [{d["gain_ci"][0]:+.4f}, {d["gain_ci"][1]:+.4f}] | draws at best {d["share_draws_at_best"]:.2f}, at (0,0) {d["share_draws_at_00"]:.2f}')
    TAB[name] = d; return d
def grid(name, v):
    pr(f'  {name}: pooled surface, rows dy -6..+6, cols dx -6..+6 (x 1000)'); A = np.asarray(v).reshape(13, 13)
    pr('        ' + ' '.join(f'{dx:+5d}' for dx in range(-6, 7)))
    for i, dy in enumerate(range(-6, 7)): pr(f'  {dy:+3d}  ' + ' '.join(f'{1000 * x:+5.0f}' if np.isfinite(x) else '  nan' for x in A[i]))
def rows(L, key): return np.array([np.asarray(o[key], float) if o.get(key) is not None else np.full(len(S6), np.nan) for o in L])
R = J['real']; Vs = J['syn']; ISO = [o for o in R if o['iso']]; NIS = [o for o in R if not o['iso']]; pp = lambda L: [o['place'] for o in L]
pr(f'lab labelcheck analysis of {os.path.basename(F)} (code {J["code"]}): real TR2 (i) {len(R)} letters / {len(set(pp(R)))} places, isolated (no other labelled ink within 24 px) {len(ISO)} / {len(set(pp(ISO)))} places; drops {J["real_drop"]}; FE synthetic {len(Vs)} views / {len(set(pp(Vs)))} windows')
pr(f'  K px kept after masking other ink (mean share): all {np.mean([o["valid_K"] for o in R]):.3f}, isolated {np.mean([o["valid_K"] for o in ISO]) if ISO else float("nan"):.3f}')
pr('\n== 1. CONTROLS')
c2 = read('C2 FE synthetic (aligned by construction)', rows(Vs, 'sf'), pp(Vs)); c2ok = c2['best'] == (0, 0)
d1a = read(f'C1a dry: FE synthetic, plant {PLANT}', rows(Vs, 'sfp'), pp(Vs)); d1a_ok = d1a['best'] == PLANT
mI = read('isolated, own - NEAR 1 (MAIN, the decider)', rows(ISO, 'sf'), pp(ISO))
d1b = read(f'C1b dry: isolated, plant {PLANT}', rows(ISO, 'sfp'), pp(ISO)); exp_b = (mI['best'][0] + PLANT[0], mI['best'][1] + PLANT[1]); d1b_ok = d1b['best'] == exp_b
pr(f'  C1a recovered {PLANT}: {d1a_ok}; C1b recovered undoctored + plant = {exp_b}: {d1b_ok}; C2 FE reads (0,0): {c2ok}')
PLI = [o for o in ISO if o.get('sf_pl') is not None]; c3 = read('C3 placebo NEAR 2 - NEAR 1, isolated', rows(PLI, 'sf_pl'), pp(PLI))
PLA = [o for o in R if o.get('sf_pl') is not None]; read('C3 placebo NEAR 2 - NEAR 1, all', rows(PLA, 'sf_pl'), pp(PLA))
pr('\n== 2. REAL')
read('all, own - NEAR 1', rows(R, 'sf'), pp(R)); read('not isolated, own - NEAR 1', rows(NIS, 'sf'), pp(NIS))
MNI = [o for o in ISO if o.get('sf_mn') is not None]; read('isolated, own - mean NEAR (beside)', rows(MNI, 'sf_mn'), pp(MNI)); MNA = [o for o in R if o.get('sf_mn') is not None]; read('all, own - mean NEAR (beside)', rows(MNA, 'sf_mn'), pp(MNA))
for nm, L in (('isolated', ISO), ('all', R)):
    ey = TR.est(np.array([o['cen_off'][0] for o in L], float)[None], np.array(pp(L))); ex = TR.est(np.array([o['cen_off'][1] for o in L], float)[None], np.array(pp(L)))
    pr(f'  rise centroid (positive rise within 12 px of K, other ink masked) - K centroid, {nm}: y {ey[0]:+.2f} [{ey[1]:+.2f}, {ey[2]:+.2f}], x {ex[0]:+.2f} [{ex[1]:+.2f}, {ex[2]:+.2f}] px (beside, no word)'); TAB[f'centroid {nm}'] = dict(y=ey, x=ex)
grid('isolated, own - NEAR 1', TAB['isolated, own - NEAR 1 (MAIN, the decider)']['surface']); grid('all, own - NEAR 1', TAB['all, own - NEAR 1']['surface']); grid('C3 placebo, isolated', c3['surface']); grid('C2 FE synthetic', c2['surface'])
pr('\n== 3. THE WORD (PF0_LABELCHECK, as ruled (189)(c))')
cond = dict(dry_recovers=bool(d1a_ok and d1b_ok), iso_interval_excludes_00=mI['excl00'], iso_gain_lower_above_0=bool(mI['gain_ci'][0] > 0)); word = 'LABELS OFFSET' if all(cond.values()) and c2ok else 'NOT SHOWN'
why = '' if word == 'LABELS OFFSET' else ('; control 2 failed: FE synthetic read ' + str(c2['best']) + ' (code fault)' if not c2ok else '')
pr(f'  conditions {cond}; FE control (0,0) {c2ok} -> WORD: {word}{why}; isolated best shift {mI["best"]}'); TAB['word'] = dict(word=word, cond=cond, c2ok=c2ok, best_iso=mI['best'])
pr('\n== 4. EDGE (basics.edge: own - NEAR 1, r+1..r+3; all letters; net of each letter\'s own ring dose 8-20 px), K at (0,0) and K moved by the isolated best shift; used for FE2 only if the word is LABELS OFFSET')
for sh in [(0, 0), tuple(mI['best'])]:
    j = S6.index(sh); E = np.array([np.asarray(o['edge6'][j], float) for o in R]); rg = np.array([o['ring6'][j] if o['ring6'][j] is not None else np.nan for o in R], float); ring = TR.est(rg[None], np.array(pp(R)))
    pr(f'  K at {sh}: ring dose {ring[0]:+.4f} [{ring[1]:+.4f}, {ring[2]:+.4f}]'); line = []; vals = []
    for b in range(len(BN)): e = TR.est((E[:, b] - ring[0])[None], np.array(pp(R))); vals.append(e); line.append(f'{BN[b]} {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}]')
    pr('    net of ring: ' + ' | '.join(line)); pr('    / deep bin (<= -6): ' + ' '.join(f'{v[0] / vals[0][0]:.3f}' for v in vals)); TAB[f'edge {sh}'] = dict(ring=ring, net=vals, ratio=[v[0] / vals[0][0] for v in vals])
pr('\n== 5. REPORT-ONLY: surface estimators vs real ink\'s own depth peak (TR2 (i) letters; peak = argmax over z of own - NEAR 1 over K)')
pl = np.array(pp(R)); zp = np.array([o['zpk'] for o in R], float); PR = np.array([o['prof'] for o in R], float)
for nm, key in (("mr_s's s_ef", 's_mr'), ('height() over K', 's_h'), ("TR2's surf", 's')):
    s_ = np.array([o[key] if o.get(key) is not None else np.nan for o in R], float); ok = np.isfinite(s_); d = s_[ok] - zp[ok]; e = TR.est(d[None], pl[ok])
    al = []          # the pooled profile aligned on this estimator: offsets o = z - round(s), -6..+6
    for o_ in range(-6, 7):
        zz = np.rint(s_).astype(int) + o_; v = np.array([PR[i, zz[i]] if ok[i] and 0 <= zz[i] < 17 else np.nan for i in range(len(R))]); al.append(TR.est(v[np.isfinite(v)][None], pl[np.isfinite(v)])[0] if np.isfinite(v).sum() >= 20 else np.nan)
    pk = int(np.nanargmax(al)) - 6
    pr(f'  {nm:18s} n {ok.sum()}: estimator - own peak: mean {e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}] sd {d.std():.2f} layers; median {np.median(d):+.1f}; the aligned pooled profile peaks at offset {pk:+d} (profile o=-6..+6: ' + ' '.join(f'{x:+.3f}' for x in al) + ')')
    TAB[f'surface {nm}'] = dict(n=int(ok.sum()), mean=e, sd=float(d.std()), median=float(np.median(d)), aligned=al, peak_off=pk)
smh = np.array([(o['s_mr'] - o['s_h']) if o.get('s_mr') is not None and o.get('s_h') is not None else np.nan for o in R], float); pr(f'  mr_s - height(): mean {np.nanmean(smh):+.2f}, sd {np.nanstd(smh):.2f} layers (n {np.isfinite(smh).sum()})')
json.dump(TAB, open(f'{TO}/TABLES.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)); open(f'{TO}/TABLES.txt', 'w').write('\n'.join(OUT) + '\n')
