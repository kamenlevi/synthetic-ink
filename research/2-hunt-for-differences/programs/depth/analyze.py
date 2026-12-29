"""lab depth analysis of out/DEPTH.json -> out/TABLES.txt, out/TABLES.json (PF0_DEPTH.md). Place-resampled 99 % intervals, 4000 draws, seed 59, labelcheck's pooled() weights (sqrt n per place x draw count).
"""
import os, sys, json
import numpy as np
HERE = 'LABS/depth'; F = sys.argv[1] if len(sys.argv) > 1 else f'{HERE}/out/DEPTH.json'; TO = os.path.dirname(os.path.abspath(F))
J = json.load(open(F)); R = J['real']; S8 = [tuple(x) for x in J['S8']]; I00 = S8.index((0, 0)); PLANTS = [tuple(p) for p in J['plants']]; NB = 4000; OFF = np.arange(-6, 7)
OUT = []; TAB = {}
def pr(*a): s = ' '.join(str(x) for x in a); print(s); OUT.append(s)
def q99(x): x = np.asarray(x, float); x = x[np.isfinite(x)]; return (float(np.percentile(x, .5)), float(np.percentile(x, 99.5))) if len(x) else (np.nan, np.nan)
def fi(e): return f'{e[0]:+.3f} [{e[1][0]:+.3f}, {e[1][1]:+.3f}]'
class Pool:
    """labelcheck.analyze.pooled with the draws made ONCE for a place list: place means, weights sqrt(n_p) x draw count"""
    def __init__(self, place, nb=NB, seed=59):
        self.pl, self.g = np.unique(np.asarray(place), return_inverse=True); self.n = np.bincount(self.g, minlength=len(self.pl)).astype(float); rng = np.random.default_rng(seed)
        self.C = np.stack([np.bincount(rng.integers(0, len(self.pl), len(self.pl)), minlength=len(self.pl)).astype(float) for _ in range(nb)])
    def __call__(self, M, sub=None):
        """M (n_letters, k), nan allowed; sub = boolean letter subset -> (full k-vector, (nb, k))"""
        M = np.asarray(M, float); M = M[:, None] if M.ndim == 1 else M
        if sub is not None: M = np.where(np.asarray(sub)[:, None], M, np.nan)
        PM = np.stack([np.nanmean(M[self.g == i], 0) if np.isfinite(M[self.g == i]).any() else np.full(M.shape[1], np.nan) for i in range(len(self.pl))]); fin = np.isfinite(PM); PMz = np.where(fin, PM, 0.)
        def f(c): wt = (np.sqrt(self.n) * c)[:, None] * fin; return (wt * PMz).sum(0) / np.where(wt.sum(0) > 0, wt.sum(0), np.nan)
        return f(np.ones(len(self.pl))), np.stack([f(c) for c in self.C])
    def median(self, x):
        """letter median (unweighted) of the full sample and of each draw's letters (drawn places' letters, repeated by count)"""
        x = np.asarray(x, float); ok = np.isfinite(x); full = float(np.median(x[ok])); B = []
        for c in self.C: w = c[self.g][ok]; B.append(float(np.median(np.repeat(x[ok], w.astype(int)))) if w.sum() else np.nan)
        return full, np.array(B)
place = np.array([o['place'] for o in R]); PO = Pool(place); iso = np.array([o['iso'] for o in R])
pr(f'lab depth analyze: {F}; code {J["code"]}; {len(R)} letters, {len(PO.pl)} places, isolated {iso.sum()}; drops {J["real_drop"]}')
def num(key, L=R): return np.array([o[key] if o.get(key) is not None else np.nan for o in L], float)
PROF = np.array([o['prof'] for o in R], float); PROFM = np.array([o['prof_mn'] if o.get('prof_mn') is not None else [np.nan] * 17 for o in R], float)
def aligned(s, P=PROF):
    """per-letter profile at offsets -6..+6 from round(s); nan where s is missing or the layer is outside 0..16"""
    A = np.full((len(R), len(OFF)), np.nan)
    for i in range(len(R)):
        if not np.isfinite(s[i]): continue
        zz = int(np.rint(s[i])) + OFF; okz = (zz >= 0) & (zz < 17); A[i, okz] = P[i, zz[okz]]
    return A
def fwhm(v):
    """width at half the peak height above 0, linear interpolation; crossings searched within -6..+6 (an edge reached counts the edge: censored)"""
    v = np.asarray(v, float)
    if not np.isfinite(v).any() or np.nanmax(v) <= 0: return np.nan
    j = int(np.nanargmax(v)); h = v[j] / 2; L_ = float(OFF[0]); Rr = float(OFF[-1])
    for i in range(j, 0, -1):
        if np.isfinite(v[i - 1]) and v[i - 1] < h: L_ = OFF[i] - (v[i] - h) / (v[i] - v[i - 1]); break
    for i in range(j, len(v) - 1):
        if np.isfinite(v[i + 1]) and v[i + 1] < h: Rr = OFF[i] + (v[i] - h) / (v[i] - v[i + 1]); break
    return float(Rr - L_)
def stats(v, B):
    pk = np.nanmax(v); po = int(OFF[np.nanargmax(v)]); w = fwhm(v); Bp = np.nanmax(B, 1); Bo = OFF[np.nanargmax(B, 1)]; Bw = np.array([fwhm(b) for b in B])
    return dict(prof=v.tolist(), prof_ci=[q99(B[:, j]) for j in range(len(OFF))], peak=(float(pk), q99(Bp)), off=(po, q99(Bo)), fwhm=(w, q99(Bw)), _Bp=Bp, _Bw=Bw)
# ================================================================ PART A
pr('\n== PART A. Real faint ink\'s depth profile (own - NEAR 1, log mean over K) aligned on each surface estimator; place means; 99 % place-resampled intervals')
EN = {'E1': "mr_s (s_ef ring 6-20)", 'E2': 'height() over K', 'E3': "TR2's surf (NEAR sites)", 'E4': 'height() ring 11-20', 'E5': 's_ef ring 11-25'}
EST = {e: num(e) for e in EN}; ST = {}
for e, nm in EN.items():
    v, B = PO(aligned(EST[e])); st = stats(v, B); ST[e] = st
    pr(f'\n  {e} {nm}: n {np.isfinite(EST[e]).sum()} | peak {fi(st["peak"])} at offset {st["off"][0]:+d} [{st["off"][1][0]:+.0f}, {st["off"][1][1]:+.0f}] | FWHM {fi(st["fwhm"])} layers')
    pr('     o: ' + ' '.join(f'{o:+6d}' for o in OFF)); pr('     v: ' + ' '.join(f'{x:+.3f}' for x in v)); pr('    lo: ' + ' '.join(f'{c[0]:+.3f}' for c in st['prof_ci'])); pr('    hi: ' + ' '.join(f'{c[1]:+.3f}' for c in st['prof_ci']))
pr('\n  paired differences (row - column): peak height [99 %] / FWHM [99 %]')
for a in EN:
    for b in EN:
        if a < b:
            dp = ST[a]['peak'][0] - ST[b]['peak'][0]; dpi = q99(ST[a]['_Bp'] - ST[b]['_Bp']); dw = ST[a]['fwhm'][0] - ST[b]['fwhm'][0]; dwi = q99(ST[a]['_Bw'] - ST[b]['_Bw'])
            pr(f'    {a} - {b}: peak {dp:+.3f} [{dpi[0]:+.3f}, {dpi[1]:+.3f}] | FWHM {dw:+.2f} [{dwi[0]:+.2f}, {dwi[1]:+.2f}]'); TAB[f'diff {a}-{b}'] = dict(peak=(dp, dpi), fwhm=(dw, dwi))
# ---------------------------------------------------------------- (2) the self-reference control
pr('\n== A(2). The self-reference control: d = E_full - E_masked, at the own site and at NEAR 1 (bare); pass iff pull 99 % inside [-.5, +.5] AND excess scatter 99 % upper < 1.0 layer')
PASS = {'E3': 'by construction (NEAR sites only)', 'E4': 'by construction (no px within 11 px)', 'E5': 'by construction (no px within 11 px)'}
for full, msk in (('E1', 'E5'), ('E2', 'E4')):
    do = num(full) - num(msk); db = num(full + 'b') - num(msk + 'b'); ok = np.isfinite(do) & np.isfinite(db)
    M = np.stack([do, db, do ** 2, db ** 2], 1); M[~ok] = np.nan; v, B = PO(M)
    pull = v[0] - v[1]; Bpull = B[:, 0] - B[:, 1]; vo = v[2] - v[0] ** 2; vb = v[3] - v[1] ** 2; ex = np.sqrt(max(0., vo - vb)); Bex = np.sqrt(np.clip((B[:, 2] - B[:, 0] ** 2) - (B[:, 3] - B[:, 1] ** 2), 0, None))
    pi, ei = q99(Bpull), q99(Bex); ps = bool(pi[0] >= -.5 and pi[1] <= .5 and ei[1] < 1.0)
    va, Ba = PO(aligned(num(full)), ok); vm, Bm = PO(aligned(num(msk)), ok); dif = va - vm; Bd = Ba - Bm
    pr(f'  {full} vs {msk} (n {ok.sum()}): mean d own {v[0]:+.3f}, bare {v[1]:+.3f}; pull {pull:+.3f} [{pi[0]:+.3f}, {pi[1]:+.3f}] layers | sd d own {np.sqrt(max(vo, 0)):.2f}, bare {np.sqrt(max(vb, 0)):.2f}; excess scatter {ex:.2f} [{ei[0]:.2f}, {ei[1]:.2f}] | {"PASSES" if ps else "FAILS"}')
    pr(f'    aligned profile on {full} minus on {msk} (same letters):'); pr('     o: ' + ' '.join(f'{o:+6d}' for o in OFF)); pr('     d: ' + ' '.join(f'{x:+.3f}' for x in dif)); pr('    lo: ' + ' '.join(f'{q99(Bd[:, j])[0]:+.3f}' for j in range(len(OFF)))); pr('    hi: ' + ' '.join(f'{q99(Bd[:, j])[1]:+.3f}' for j in range(len(OFF))))
    pr(f'    peak on {full} {np.nanmax(va):+.3f}, on {msk} {np.nanmax(vm):+.3f}; difference {np.nanmax(va) - np.nanmax(vm):+.3f} [{q99(np.nanmax(Ba, 1) - np.nanmax(Bm, 1))[0]:+.3f}, {q99(np.nanmax(Ba, 1) - np.nanmax(Bm, 1))[1]:+.3f}]')
    PASS[full] = 'PASSES' if ps else 'FAILS'; TAB[f'selfref {full}'] = dict(pull=(pull, pi), excess=(ex, ei), sd_own=float(np.sqrt(max(vo, 0))), sd_bare=float(np.sqrt(max(vb, 0))), passes=ps, n=int(ok.sum()), prof_diff=dif.tolist())
# ---------------------------------------------------------------- (3) the chosen estimator
ok_e = [e for e in EN if PASS[e] != 'FAILS']; rk = sorted(ok_e, key=lambda e: (-ST[e]['peak'][0], ST[e]['fwhm'][0])); ch, ru = rk[0], (rk[1] if len(rk) > 1 else None)
pr(f'\n== A(3). Passing estimators by aligned peak: ' + ', '.join(f'{e} {ST[e]["peak"][0]:+.3f} (FWHM {ST[e]["fwhm"][0]:.2f})' for e in rk))
if ru:
    d = ST[ch]['peak'][0] - ST[ru]['peak'][0]; di = q99(ST[ch]['_Bp'] - ST[ru]['_Bp']); lead = di[0] > 0
    pr(f'  CHOSEN: {ch} {EN[ch]}; lead over {ru}: {d:+.3f} [{di[0]:+.3f}, {di[1]:+.3f}] -> {"lead SHOWN" if lead else "sharpest by point estimate, lead not shown"}')
    TAB['chosen'] = dict(est=ch, name=EN[ch], runner_up=ru, lead=(d, di), lead_shown=bool(lead), rank=rk, passes=PASS)
# ---------------------------------------------------------------- (4) offsets for FE3 (report only)
pr(f'\n== A(4). Offsets for FE3 (report only; the judge pins): real ink relative to round({ch}), own - NEAR 1')
st = ST[ch]; v = np.array(st['prof']); sel4 = [j for j, o in enumerate(OFF) if -3 <= o <= 6]
for j in sel4: pr(f'  s{OFF[j]:+d}: {v[j]:+.4f} [{st["prof_ci"][j][0]:+.4f}, {st["prof_ci"][j][1]:+.4f}]')
jp = int(np.nanargmax(v)); a_ = jp; b_ = jp
while a_ - 1 >= 0 and v[a_ - 1] > 0: a_ -= 1
while b_ + 1 < len(v) and v[b_ + 1] > 0: b_ += 1
_, B = PO(aligned(EST[ch])); sh = v[a_:b_ + 1] / v[a_:b_ + 1].sum(); Bsh = B[:, a_:b_ + 1] / B[:, a_:b_ + 1].sum(1, keepdims=True)
pr(f'  shape over the positive run s{OFF[a_]:+d}..s{OFF[b_]:+d} (sums to 1): ' + ' '.join(f's{OFF[a_ + i]:+d} {sh[i]:.3f} [{q99(Bsh[:, i])[0]:.3f}, {q99(Bsh[:, i])[1]:.3f}]' for i in range(len(sh))))
vm, Bm = PO(aligned(EST[ch], PROFM)); pr('  beside, own - mean NEAR (2-NEAR letters): ' + ' '.join(f's{OFF[j]:+d} {vm[j]:+.4f} [{q99(Bm[:, j])[0]:+.4f}, {q99(Bm[:, j])[1]:+.4f}]' for j in sel4))
TAB['offsets'] = dict(est=ch, prof={int(OFF[j]): (float(v[j]), st['prof_ci'][j]) for j in sel4}, shape_run=(int(OFF[a_]), int(OFF[b_])), shape=sh.tolist(), shape_ci=[q99(Bsh[:, i]) for i in range(len(sh))], prof_mn={int(OFF[j]): (float(vm[j]), q99(Bm[:, j])) for j in sel4})
# ---------------------------------------------------------------- (5) mr_s's scatter
pr(f'\n== A(5). How far mr_s\'s round(s) sits from other estimators, per letter (round(E1) - round(X))')
for x in [ch] + [e for e in ('E2', 'E3') if e != ch]:
    d = np.rint(num('E1')) - np.rint(num(x)); ok = np.isfinite(d); M = np.stack([d, d ** 2, (np.abs(d) > 2).astype(float)], 1); M[~ok] = np.nan; v, B = PO(M)
    sd = np.sqrt(max(v[1] - v[0] ** 2, 0)); Bsd = np.sqrt(np.clip(B[:, 1] - B[:, 0] ** 2, 0, None)); md, Bmd = PO.median(d)
    pr(f'  E1 - {x}{" (chosen)" if x == ch else ""} (n {ok.sum()}): mean {v[0]:+.2f} [{q99(B[:, 0])[0]:+.2f}, {q99(B[:, 0])[1]:+.2f}]; sd {sd:.2f} [{q99(Bsd)[0]:.2f}, {q99(Bsd)[1]:.2f}]; median {md:+.1f} [{q99(Bmd)[0]:+.1f}, {q99(Bmd)[1]:+.1f}]; share |d| > 2 {v[2]:.3f} [{q99(B[:, 2])[0]:.3f}, {q99(B[:, 2])[1]:.3f}]')
    TAB[f'scatter E1-{x}'] = dict(n=int(ok.sum()), mean=(float(v[0]), q99(B[:, 0])), sd=(float(sd), q99(Bsd)), median=(md, q99(Bmd)), share_gt2=(float(v[2]), q99(B[:, 2])))
# ================================================================ PART B
pr('\n== PART B. Label offset, detrended (plane on the 10-24 px annulus removed); surface over (dy, dx) in [-8, +8]^2; K moved down / right for +')
def am(v): return S8[int(np.nanargmax(v))]
def rows(key, j=None): return np.array([(np.asarray(o[key][j] if j is not None else o[key], float) if o.get(key) is not None else np.full(len(S8), np.nan)) for o in R])
def quadv(v, best):
    """vertex of z = a + b y + c x + d y^2 + e x^2 + f y x over the 5 x 5 around best (inside the grid); nan if not a maximum"""
    pts = [(dy, dx) for dy in range(best[0] - 2, best[0] + 3) for dx in range(best[1] - 2, best[1] + 3) if (dy, dx) in S8]; z = np.array([v[S8.index(p)] for p in pts]); ok = np.isfinite(z)
    if ok.sum() < 8: return (np.nan, np.nan)
    y = np.array([p[0] for p in pts], float)[ok]; x = np.array([p[1] for p in pts], float)[ok]; X = np.stack([np.ones_like(y), y, x, y * y, x * x, y * x], 1); c = np.linalg.lstsq(X, z[ok], rcond=None)[0]
    Hm = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    if np.linalg.det(Hm) <= 0 or Hm[0, 0] >= 0: return (np.nan, np.nan)
    return tuple(float(t) for t in np.linalg.solve(Hm, -np.array([c[1], c[2]])))
def readB(name, M, sub):
    v, B = PO(M, sub); best = am(v); jb = S8.index(best); arg = np.array([am(b) for b in B]); iy, ix = q99(arg[:, 0]), q99(arg[:, 1]); g = B[:, jb] - B[:, I00]; gi = q99(g)
    qv = quadv(v, best); Bq = np.array([quadv(b, am(b)) for b in B]); qy, qx = q99(Bq[:, 0]), q99(Bq[:, 1])
    d = dict(n=int(np.sum(sub & np.isfinite(M).any(1))), best=best, iy=iy, ix=ix, excl00=bool(not (iy[0] <= 0 <= iy[1]) or not (ix[0] <= 0 <= ix[1])), rise_best=float(v[jb]), rise_00=float(v[I00]), gain=float(v[jb] - v[I00]), gain_ci=gi,
             share_at_best=float(np.mean([tuple(a) == best for a in arg])), share_at_00=float(np.mean([tuple(a) == (0, 0) for a in arg])), quad=qv, quad_ci=(qy, qx), halfwidth=((iy[1] - iy[0]) / 2, (ix[1] - ix[0]) / 2), surface=v.tolist())
    pr(f'  {name:40s} n {d["n"]:4d} | best {best} [dy {iy[0]:+.0f}..{iy[1]:+.0f}, dx {ix[0]:+.0f}..{ix[1]:+.0f}] excl (0,0) {d["excl00"]} | rise best {v[jb]:+.3f} at (0,0) {v[I00]:+.3f} | gain {d["gain"]:+.3f} [{gi[0]:+.3f}, {gi[1]:+.3f}] | draws at best {d["share_at_best"]:.2f}, at (0,0) {d["share_at_00"]:.2f} | quad vertex ({qv[0]:+.2f}, {qv[1]:+.2f}) [dy {qy[0]:+.2f}..{qy[1]:+.2f}; dx {qx[0]:+.2f}..{qx[1]:+.2f}]')
    TAB[f'B {name}'] = d; return d
def grid(name, v):
    pr(f'  {name}: pooled surface, rows dy -8..+8, cols dx -8..+8 (x 1000)'); A = np.asarray(v).reshape(17, 17); pr('        ' + ' '.join(f'{dx:+5d}' for dx in range(-8, 9)))
    for i, dy in enumerate(range(-8, 9)): pr(f'  {dy:+3d}  ' + ' '.join(f'{1000 * x:+5.0f}' if np.isfinite(x) else '  nan' for x in A[i]))
allL = np.ones(len(R), bool); SF = rows('sf')
dI = readB('isolated, detrended (DECIDER)', SF, iso); readB('all, detrended', SF, allL); readB('not isolated, detrended', SF, ~iso); readB('isolated, NOT detrended (beside)', rows('sf_raw'), iso); readB('placebo NEAR 2 - NEAR 1, isolated, detrended', rows('sf_pl'), iso)
pr('  real-letter plants (isolated; K moved by -P, plane fixed): target = undoctored argmax + P, must lie in [-7, +7]^2 and be the planted argmax exactly')
pp = []
for k_, P_ in enumerate(PLANTS):
    d = readB(f'plant P = {P_}', rows('sfp', k_), iso); tgt = (dI['best'][0] + P_[0], dI['best'][1] + P_[1]); inside = max(abs(tgt[0]), abs(tgt[1])) <= 7; ok = inside and tuple(d['best']) == tgt; pp.append(ok)
    pr(f'    plant {P_}: target {tgt} inside {inside}; read {tuple(d["best"])} -> {"PASS" if ok else "FAIL"}'); TAB[f'plant {P_}'] = dict(target=tgt, inside=inside, read=tuple(d['best']), passes=ok)
grid('isolated, detrended', dI['surface']); grid('placebo, isolated, detrended', TAB['B placebo NEAR 2 - NEAR 1, isolated, detrended']['surface'])
c1, c2, c3 = all(pp), dI['excl00'], dI['gain_ci'][0] > 0
word = 'LABELS OFFSET' if (c1 and c2 and c3) else ('NOT SHOWN' if c1 else 'NOT SHOWN, UNPROVEN (control failed)')
hw = dI['halfwidth']; pr(f'\n  THE WORD (Part B): {word} | plants pass {c1}; offset interval excludes (0, 0) {c2}; gain lower end > 0 {c3} | resolved half-width dy {hw[0]:.1f}, dx {hw[1]:.1f} px')
TAB['wordB'] = dict(word=word, plants=c1, excl=c2, gain=c3, halfwidth=hw)
for e in ST: ST[e].pop('_Bp'); ST[e].pop('_Bw')
TAB['partA'] = ST
json.dump(TAB, open(f'{TO}/TABLES.json', 'w'), indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (bool(x) if isinstance(x, np.bool_) else str(x))); open(f'{TO}/TABLES.txt', 'w').write('\n'.join(OUT) + '\n')
