"""the test rulesb2: is AMENDMENT A1 (lr 2e-3 for G's A-knobs) taken? Made-up dries only; reads two ink_dry JSONs (FULL arm, equal steps) and the planted truth of ink_dry.make.
(a) RECOVERY: each named knob ends closer to its planted value under A1 than as filed (2e-4); none farther by more than 10 % of the planted magnitude.
    knobs:  TABLE  G's mean brightness ratio p_l * e(d) * exp(sigma_k^2 / 2), per layer l and signed distance d in {-2, -1, 1..4} (p and the edge table q jointly)
                   vs planted  1.02 * (1 + RISE_l * exp(.4^2 / 2) * mean E at d) - 1   (the made-up letter site is +2 % brighter everywhere: G must fake it inside M too)
                   (L2 over the 10 x 6 table; d = 0 never occurs in the distance transform)
            AMP / EDGE are printed beside (layer profile at the core, edge shape), no role.
            SIGMA  sigma_k                                                               vs planted  .4
            PATCH  G's patchiness sd at s+2 (ink_stop)                                   vs planted  real's excess sd at s+2 (same file)
            gate is printed (it has no planted value; PATCH is its measure).
(b) NO HARM: per half, LOCATION_SEEKING false, MODE_COLLAPSE false (FULL is not collapsed), inner-val acc within the seed spread (printed), the gap share printed; CRIPPLED at A1 is in DRY6K_A1.
(c) STABLE: knob sd over the rows in the last quarter of steps < 10 % of the final value (< .01 when near 0); the number of rows used is printed.
"""
import sys, os, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ink_dry as D, ink_g as IG
fa, fb = sys.argv[1:3]; A, B = json.load(open(fa)), json.load(open(fb)); da = [-2, -1, 1, 2, 3, 4]
KEYS = ('places', 'per', 'steps', 'reinit', 'gseeds', 'cseeds'); assert all(A['args'][k] == B['args'][k] for k in KEYS), ('args differ', {k: (A['args'][k], B['args'][k]) for k in KEYS})      # the checker fix (2); make()'s seed 7 is in the code
let = D.make(A['args']['places'], A['args']['per'], 7); Es, ds = [], []
import cv2
for e in let: Es.append(cv2.GaussianBlur(e['K'].astype(np.float32), (0, 0), 1.5)); ds.append(IG.sdist(e['K']))
Es, ds = np.stack(Es), np.rint(np.stack(ds)); core = ds >= 1; Ecore = Es[core].mean(); Ed = np.array([Es[ds == d].mean() for d in da])
P_AMP = D.RISE * np.exp(.4 ** 2 / 2) * Ecore; P_EDGE = Ed / Ecore; P_SIG = .4; P_TAB = 1.02 * (1 + D.RISE[:, None] * np.exp(.4 ** 2 / 2) * Ed[None]) - 1
dc = np.array([(ds[core] == d).mean() for d in range(1, 9)])      # share of core px at d = 1..8, to weigh G's core e(d)
def knobs(r, ck):
    p, e, s = np.array(r['p']), np.array(r['edge']), r['sigma_k']; eo = {d: e[d - IG.DMIN] for d in range(IG.DMIN, IG.DMAX + 1)}; ecore = sum(w * eo[d] for w, d in zip(dc, range(1, 9)))
    return dict(TABLE=p[:, None] * np.array([eo[d] for d in da])[None] * np.exp(s ** 2 / 2), AMP=p * np.exp(s ** 2 / 2) * ecore, EDGE=np.array([eo[d] for d in da]) / ecore, SIGMA=s, PATCH=ck['patchiness_s+2_g_sd'], gate=r['gate'])
dist = dict(TABLE=lambda v, ck: float(np.linalg.norm(v - P_TAB)), AMP=lambda v, ck: float(np.linalg.norm(v - P_AMP)), EDGE=lambda v, ck: float(np.linalg.norm(v - P_EDGE)), SIGMA=lambda v, ck: abs(v - P_SIG), PATCH=lambda v, ck: abs(v - ck['patchiness_s+2_real_excess_sd']))
mag = dict(TABLE=lambda ck: float(np.linalg.norm(P_TAB)), AMP=lambda ck: float(np.linalg.norm(P_AMP)), EDGE=lambda ck: float(np.linalg.norm(P_EDGE)), SIGMA=lambda ck: P_SIG, PATCH=lambda ck: ck['patchiness_s+2_real_excess_sd'])
print(f'planted TABLE (rows s-1..s+8, cols d={da}):\n{np.round(P_TAB, 4)}'); print(f'filed {fa}\nA1    {fb}\nsteps {A["args"]["steps"]} / {B["args"]["steps"]}; planted AMP {np.round(P_AMP, 4).tolist()}\nplanted EDGE d={da}: {np.round(P_EDGE, 3).tolist()}; SIGMA .4')
ok_a, ok_b, ok_c = True, True, True
for h in ('G1', 'G2'):
    ra, rb = A['FULL']['halves'][h], B['FULL']['halves'][h]; assert ra['checks']['patchiness_s+2_real_excess_sd'] == rb['checks']['patchiness_s+2_real_excess_sd'], 'planted PATCH differs'; ka, kb = knobs(ra['rows'][-1], ra['checks']), knobs(rb['rows'][-1], rb['checks'])
    print(f'{h}:')
    for n in ('TABLE', 'SIGMA', 'PATCH', 'AMP', 'EDGE'):
        xa, xb, m = dist[n](ka[n], ra['checks']), dist[n](kb[n], rb['checks']), mag[n](rb['checks']); good = xb < xa; harm = xb - xa > .1 * m; ok_a &= (good and not harm) if n in ('TABLE', 'SIGMA', 'PATCH') else True
        fmt = lambda v: (np.round(v, 4).tolist() if np.ndim(v) == 1 else f'{np.shape(v)} table') if hasattr(v, '__len__') else round(float(v), 4)
        print(f'  {"(a)" if n in ("TABLE", "SIGMA", "PATCH") else "beside"} {n}: distance to planted filed {xa:.4f} -> A1 {xb:.4f} ({"closer" if good else "NOT closer"}{"; FARTHER by > 10 % of planted" if harm else ""}); filed {fmt(ka[n])}, A1 {fmt(kb[n])}')
    print(f'      gate filed {ka["gate"]:+.4f}, A1 {kb["gate"]:+.4f}')
    for tag, r in (('filed', ra), ('A1', rb)):
        ck = r['checks']; print(f'  (b) {tag}: LOCATION_SEEKING {ck["LOCATION_SEEKING"]}, MODE_COLLAPSE {ck["MODE_COLLAPSE"]}, spread ratio {ck["spread_ratio_s+1..s+4"]:.3f}, inner-val acc {r["rows"][-1]["critic_innerval_acc"]:.3f}, half word {r["half"]["word"]}, gap share {r["half"]["gap_share"][0]:.3f} [{r["half"]["gap_share"][1]:.3f}, {r["half"]["gap_share"][2]:.3f}]')
    nan = any(not np.all(np.isfinite(np.array(r[k], float))) for r in rb['rows'] for k in ('p', 'edge', 'gate', 'sigma_k')); idn = rb['half']['lines']['IDENTITY'][0] == .5 and rb['half']['identity_ok']
    ok_b &= (not rb['checks']['LOCATION_SEEKING']) and (not rb['checks']['MODE_COLLAPSE']) and idn and not nan; print(f'  (b) A1: IDENTITY {rb["half"]["lines"]["IDENTITY"][0]} (ok {idn}), NaN in knobs {nan}; byte-equal outside M is asserted inside the run')
    rows = rb['rows']; st = rows[-1]['step']; last = [r for r in rows if r['step'] >= .75 * st] or rows[-1:]
    for n, f in (('p', lambda r: np.array(r['p'])), ('edge', lambda r: np.array(r['edge'])), ('sigma_k', lambda r: np.array([r['sigma_k']])), ('gate', lambda r: np.array([r['gate']]))):
        v = np.stack([f(r) for r in last]); sd = v.std(0); fin = np.abs(v[-1]); lim = np.where(fin < .1, .01, .1 * fin); good = bool(np.all(sd < lim)) if len(last) > 1 else None; ok_c &= bool(good)
        print(f'  (c) A1 {n}: max sd over the last quarter {sd.max():.4f} ({len(last)} rows: steps {[r["step"] for r in last]}) -> {"stable" if good else ("TOO FEW ROWS" if good is None else "NOT stable")}')
print(f'(166) A1: (a) RECOVERY {"MET" if ok_a else "NOT MET"}; (b) NO HARM, the parts readable here {"MET" if ok_b else "NOT MET"}; (c) STABLE {"MET" if ok_c else "NOT MET"} -> ' + ('A1 TAKEN ONLY IF DRY6K_A1\'s CRIPPLED is caught (NOT YET) and its inner-val acc holds against DRY6K_F within the seed spread (read there; one G seed here)' if ok_a and ok_b and ok_c else 'BUILD AS FILED'))
