"""
No letter is scored, no map is looked at, nothing written outside labs/c6. Writes OUT.json (refuses to overwrite).
BUILD: train3c6.build (train3p4r2 6dacd7bb's build(..., 'T1R0') unchanged + c6dial's neighbour-aware dial + P_FE3), neighbour rule STRICT ((274b) b16b0a05 option B: a neighbour's K only on box == 0). One build per process; F and P_FE3 are switched
  at call time (the dial's F per role; X15.P_FE3), which never changes a draw: F enters only fe3's arithmetic. The world's DP (kit teacher maps) and the paint pool's window labels BEFORE (255f) strict (BASICS' labels,
  as c6s.py 356f0e80 snapshots them) are captured by pass-through hooks on mbuild.world and train3p4f.strict.
DRAWS: pair i of batch k is drawn exactly as MixB.at(k) draws it: z.paint.duo(default_rng([sm, 8686, k, i])), sm = MixB's seed (M.ts('0B', s)); train3arms15's LOG hook records the pair (B, ua, ub, Ka, Kb, s, sb, ea, eb,
  En = the neighbours' summed paint zeroed on Ka | Kb, box, w, i). The dial keeps each neighbour's K, its own paint D, F and surface. SELF-CHECK (every part): for k = 0, 1, 2 the LOG entries of z.at(k) equal the direct draws
  byte for byte (ua, ub, w, i, key) and the neighbour count; else STOP. Painted letters: view a = Ka on ua (surface s), view b = Kb on ub (sb); both on the pair's tile (ty, tx) = ink.I[i][7:9] of host window w.
MEASURES (per painted letter):
  BASICS  = (274c) d42742ae rule (2), BASICS' own definition as (a) validated: label == 1 (> 0 and != 255; = t >= 128 on these labels) of the paint pool's window label (pre-strict) outside dilate(K, 5x5) in K's bbox +- 24 px
            
  ring    = c6def.py eae2c55c's ring_ink, imported UNCHANGED (t >= 128, 5x5, +-24 px, own site). INK MAP ((274) 3 (c)): the host window's teacher map DP.T(w) with every outline PAINTED IN THAT VIEW set to 255 where
            painted: view a: Ka and every neighbour K; view b: Kb and every neighbour K (Dn is in both views; the partner's K is not painted in the other view). No soft paint deltas. Passed as the window cut to the
            tile +- 24 px (clipped to the window), which contains every canvas, so ring_ink's clipping is the window's.
  dose    = audit_p4t c64e7381 view() (basics.dose over CORE = din > 4, layers r+1, r+2, vs the bare host B), letters on their own view. NEIGHBOUR dose ((274) 3 (b2)): the same view() with R = clip(rint(B + En)):
            the neighbours' paint alone (letter paint reaches 11 px from its K and would enter a neighbour's core), on the neighbour's K at its own surface sX. G8 = audit_p4t.summary (meas_targets a041169f targets()).
PARTS AND GATES (fixed here, before any number):
 c0  P_FE3 = 0, F = T1R0's (1.6279), k = 0..999 (4 000 letters; contains the 200-step audit's k < 200). (i) |share(ring) - share(BASICS rule 2)| <= 0.03, item by item reported as (a)'s 2 x 2 table; (ii) share(ring) outside
     0.450 +- 0.03 (|share - 0.450| > 0.03): the ring left unmoved is flagged (known-bad). PASS = (i) and (ii). Beside, no word: rule (1)'s share next to (269)'s 0.283; rule (2)'s share with its 95 % host-window interval
     next to the half's [0.278, 0.334]. Asserts no neighbour is placed at P = 0.
 c1  CALIBRATION on draws k = 50 000..50 499 (2 000 letters per point) at P_FE3 in (0, .25, .5, .75, 1). If max(ring over the grid) < 0.420 (no P up to 1 reaches 0.420): 'C6 cannot be built as measured' (NOT BUILDABLE),
     no check. Else P* = 0 if ring(0) >= 0.450; else linear interpolation between the first adjacent grid pair with ring(lo) < 0.450 <= ring(hi) (the smallest P reaching 0.450), rounded to 3 dp; if no pair
     brackets 0.450 (max < 0.450), P* = the grid P of the maximum ring (the checker 03:43 FIX 2). CHECK on independent draws k = 0..999 (4 000 letters) at P*: PASS iff |ring - 0.450| <= 0.03;
     Wilson 95 % and place-bootstrap 95 % (4 000 draws, seed 59, places = host windows) beside. Writes P* into OUT.json (filed by md5). Beside ((274c)): P_typ = the P at which the calibration curve reads 0.306 (same
     interpolation rule; 0 if ring(0) >= 0.306), to be reported only if c0's rule (2) share lies below 0.278.
 b   at P* (read from the c1 OUT.json given by --c1, which must say PASS), k = 0..999. Passes on the SAME draws: A = C6 (letters and neighbours at F_T), B = M0's dial (both at 1.36), C = KNOWN-BAD (letters F_T,
     neighbours 1.36); and U = U1R0's paint (P_FE3 0, both 1.36; its own draws). R_T = F_T / 1.36 = C.G8 / M0.G8 (the (265) ratio form's target / M0.G8).
     b2  G8(neighbours, A) / G8(neighbours, B): PASS iff |ratio / R_T - 1| <= 0.05.
     b3  G8(neighbours, C) / G8(neighbours, B) must FAIL that gate: PASS iff flagged (1 of 1).
     b4  G8(letters, A) / G8(letters, U): PASS iff |ratio / R_T - 1| <= 0.05. Beside: G8(letters, A) / G8(letters, B) on the same draws. (If b4 fails: (259)'s provision is the judge's to apply; nothing is re-set here.)
     F log: every fe2x call of every pass has the F of its role (A: all F_T; B: all 1.36; C: letters F_T, neighbours 1.36); geometry identical across A / B / C (same w, i, key, Ka, Kb, neighbour K per pair).
 e   (255f) crop audit as audit_p4f 939154c2 at P*, k = 0..999, F_T: BD_w = cg5.dil((DP.T(w) >= 64) | ~DP.P(w), 8), miss = the kit's miss_0 store. Pairs: (ea | eb) & BD[tile] == 0, & miss[tile] == 0, host a kit
     window. NEIGHBOURS INCLUDED ((274b) 2): every placed neighbour's K & BD[tile] == 0 and & miss[tile] == 0. KNOWN-BAD: the same neighbour test with the FROZEN acceptance rule (Swap.neigh) on the same k range
     must flag >= 1 neighbour. BESIDE, no gate: loss px (ea | eb, labels 1 / 0) whose rendered value the neighbour paint changes (ua vs clip(rint(B + Da)), ub vs clip(rint(B + Db)), any layer), both views.
     Items: every host-table item's (lab == 1) & BD == 0 and (lab == 0) & BD == 0. Real slots: slots 0-11 of z.at(k), k = 0, 1, 2, byte-equal at P* and at P = 0. PASS = all.
SMOKE: env C6_SMOKE=1 runs every part on k >= 90 000 (4 batches) as a code test; its output says SMOKE and b / e refuse to mix it with a deciding c1.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); LB = 'LABS/'; NX = 'LABS/first_painters/code/proxy4/next'; PT = f'{LB}/p4tune/code'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{PT}/c6def.py': 'eae2c55c808dce2b99c4bf8e76adc30b', f'{PT}/audit_p4t.py': 'c64e7381051fd8bc0768ec492a720f51', f'{NX}/audit_p4f.py': '939154c279bf568c81e4PLACE_A108255101'}
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
sys.path[:0] = [HERE, NX, PT]
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3c6 as T6; sys.argv = _argv
import numpy as np, cv2
import audit_p4t as AU
import c6def as CD
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'      # c6def / basics set 4 at import; this tool keeps 1
os.environ['FE3HOST_THREADS'] = '1'; cv2.setNumThreads(1)
import mbuild
R2, X15 = T6.R2, T6.X15
TARGET, TOL_RING, LO_BUILD, TOL_DOSE, F_M0 = 0.450, 0.03, 0.420, 0.05, 1.36
K_CHECK = range(0, 1000); K_CAL = range(50000, 50500); P_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SMOKE = bool(os.environ.get('C6_SMOKE'))      # code test only: tiny ranges far from the deciding draws (k >= 90 000), output marked SMOKE, never a reading
if SMOKE: K_CHECK, K_CAL = range(90000, 90004), range(90100, 90104)
h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
class World:
    def __init__(s, a):
        s.cap = {}; _w, _st = mbuild.world, R2.F0.strict; WL = {}
        def wh(*x, **k): r = _w(*x, **k); s.cap['W'] = r; return r
        def sh(pp, DP):
            for i, w in enumerate(pp.w): WL[w] = np.array(pp.lab[i])
            return _st(pp, DP)
        mbuild.world, R2.F0.strict = wh, sh
        try:
            cg5, px, a2, run = R2.A.frozen(); R2.stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split))
            s.z, s.F, s.info, s.D = T6.build(a, px, a2, '0B', 511, sp, 0.0, 'strict', keep=True)
        finally: mbuild.world, R2.F0.strict = _w, _st
        s.WL, s.px = WL, px; s.DP, s.TUP, s.WP, s.srcP = s.cap['W']; s.pp = s.z.z.paint; s.ink = s.pp.ink_; s.sm = s.z.z.seed; s.T, s.BAD, s.MS = {}, {}, {}
        import items3; s.cg5 = items3.cg5; st = json.load(open(f'{a.kit}/STORES.json'))['stores']; s.st, s.MISS = st, np.load(f'{a.kit}/miss_0.npy', mmap_mode='r')
    def t(s, w):
        if w not in s.T: s.T[w] = np.asarray(s.DP.T(w))
        return s.T[w]
    def bad(s, w):
        if w not in s.BAD: s.BAD[w] = s.cg5.dil((s.t(w) >= 64) | ~np.asarray(s.DP.P(w)).astype(bool), 8); s.MS[w] = np.unpackbits(s.MISS[int(s.st[w][1])], axis=-1).astype(bool)
        return s.BAD[w], s.MS[w]
    def dial(s, P, Fl, Fn): R2.X15.P_FE3 = float(P); s.D.Fl, s.D.Fn = float(Fl), float(Fn)
    def rule(s, frozen):
        """the neighbour acceptance rule: (274b)'s strict copy, or the frozen Swap.neigh ((e)'s known-bad only)"""
        s.D._neigh = type(s.pp).neigh if frozen else s.D.neigh_fn
    def pair(s, k, i):
        """pair i of batch k as MixB.at(k) draws it -> (LOG entry, neighbours, F log rows)"""
        D = s.D; D.begin(k); D.pair = i - 1; n0 = len(D.rows); X15.LOG = []
        try: s.pp.duo(np.random.default_rng([s.sm, 8686, k, i])); E = X15.LOG
        finally: X15.LOG = None
        len(E) == 1 or sys.exit(f'STOP: pair ({k}, {i}) logged {len(E)} entries'); return E[0], list(D.nb), D.rows[n0:]
    def selfcheck(s):
        for k in range(3):
            X15.LOG = []; nb0 = s.D.calls['n']
            try: s.z.at(k); E = X15.LOG
            finally: X15.LOG = None
            nz = s.D.calls['n'] - nb0
            for i in range(2):
                e, nb, _ = s.pair(k, i); g = E[i]
                (h(e['ua']) == h(g['ua']) and h(e['ub']) == h(g['ub']) and str(e['w']) == str(g['w']) and int(e['i']) == int(g['i']) and tuple(e['key']) == tuple(g['key'])) or sys.exit(f'STOP: self-check differs at ({k}, {i})')
                nz -= len(nb)
            nz == 0 or sys.exit(f'STOP: self-check neighbour count differs at {k}')
        return True
def placed(K, ty, tx, H, W):
    """tile outline -> (bbox crop, own = its top-left in the window)"""
    ys, xs = np.nonzero(K); return K[ys.min():ys.max() + 1, xs.min():xs.max() + 1], (ty + int(ys.min()), tx + int(xs.min()))
def basics_ring(L, Kc, own, rule):
    """c6s 356f0e80 g6_real's lines: label > 0 (rule 1) or label == 1 (rule 2, (274c): > 0 and != 255) outside dilate(K, 5) in K's bbox +- 24 clipped to the window"""
    Hh, Ww = L.shape; y0, y1, x0, x1 = max(own[0] - 24, 0), min(own[0] + Kc.shape[0] + 24, Hh), max(own[1] - 24, 0), min(own[1] + Kc.shape[1] + 24, Ww)
    Kw = np.zeros((y1 - y0, x1 - x0), bool); Kw[own[0] - y0:own[0] - y0 + Kc.shape[0], own[1] - x0:own[1] - x0 + Kc.shape[1]] = Kc
    Lc = L[y0:y1, x0:x1]; oth = (Lc > 0) if rule == 1 else ((Lc > 0) & (Lc != 255))
    return bool((oth & ~cv2.dilate(Kw.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)).any())
def letters(W, e, nb, dose=True, ring=True):
    """the pair's two painted letters -> rows (BASICS, ring, dose row)"""
    i, w = int(e['i']), str(e['w']); ty, tx = int(W.ink.I[i][7]), int(W.ink.I[i][8]); T = W.t(w); Hh, Ww = T.shape; y0, y1, x0, x1 = max(ty - 24, 0), min(ty + 184, Hh), max(tx - 24, 0), min(tx + 184, Ww); out = []
    NK = np.zeros((160, 160), bool)
    for n in nb: NK |= np.asarray(n['K'], bool)
    for v, K, R, r in (('a', e['Ka'], e['ua'], e['s']), ('b', e['Kb'], e['ub'], e['sb'])):
        K = np.asarray(K, bool); Kc, own = placed(K, ty, tx, Hh, Ww); o = dict(k=None, view=v, place=w, item=i)
        if ring:
            sub = np.array(T[y0:y1, x0:x1]); pm = np.zeros((160, 160), bool); pm |= K | NK; sub[ty - y0:ty - y0 + 160, tx - x0:tx - x0 + 160][pm] = 255
            o['ring'] = CD.ring_ink(Kc, (own[0] - y0, own[1] - x0), sub, CD.THETA); o['basics'] = basics_ring(W.WL[w], Kc, own, 2); o['basics_rule1'] = basics_ring(W.WL[w], Kc, own, 1)
        if dose: o.update(AU.view(e['B'], R, K, int(r), e['box']))
        out.append(o)
    return out
def neighbours(e, nb):
    B = np.asarray(e['B'], np.float64); R = np.clip(np.rint(B + np.asarray(e['En'], np.float64)), 0, 255).astype(np.uint8); out = []
    for n in nb: o = AU.view(e['B'], R, n['K'], int(n['s']), e['box']); o.update(place=str(e['w']), for_view=n['for_view'], d=n['d'], F=n['F']); out.append(o)
    return out
def share(x): x = np.asarray(x, bool); return float(x.mean()) if len(x) else float('nan')
def wilson(x):
    x = np.asarray(x, bool); n = len(x); p = x.mean(); zq = 1.959963984540054; c = (p + zq * zq / (2 * n)) / (1 + zq * zq / n); d = zq * np.sqrt(p * (1 - p) / n + zq * zq / (4 * n * n)) / (1 + zq * zq / n); return [float(c - d), float(c + d)]
def place_ci(x, places, nb=4000, seed=59):
    x = np.asarray(x, float); pl = np.asarray(places); u = sorted(set(pl.tolist())); idx = [np.flatnonzero(pl == q) for q in u]; r = np.random.default_rng(seed); S = np.array([x[i].sum() for i in idx]); N = np.array([len(i) for i in idx])
    b = [(S[c].sum() / N[c].sum()) for c in (r.integers(0, len(u), len(u)) for _ in range(nb))]; return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], len(u)
def run_pass(W, ks, P, Fl, Fn, ring=True, dose=True, crop=False, keep_geo=False):
    W.dial(P, Fl, Fn); L, N, G, FL, CR = [], [], [], [], dict(pairs=0, labelled_px=0, bad_px=0, miss_px=0, foreign_host=0, neighbours=0, neigh_px=0, neigh_bad_px=0, neigh_miss_px=0, neigh_with_bad=0, loss_px_changed_by_neigh=0)
    for k in ks:
        for i in range(2):
            e, nb, fr = W.pair(k, i); FL += fr
            for o in letters(W, e, nb, dose, ring): o['k'] = k; L.append(o)
            if dose: N += neighbours(e, nb)
            if keep_geo: G.append((str(e['w']), int(e['i']), tuple(int(q) for q in e['key']), h(np.asarray(e['Ka'], bool)), h(np.asarray(e['Kb'], bool)), tuple(h(np.asarray(n['K'], bool)) for n in nb)))
            if crop:
                w, ii = str(e['w']), int(e['i']); ty, tx = int(W.ink.I[ii][7]), int(W.ink.I[ii][8]); B, Ms = W.bad(w); t_ = (slice(ty, ty + 160), slice(tx, tx + 160)); q = np.asarray(e['ea'], bool) | np.asarray(e['eb'], bool)
                CR['pairs'] += 1; CR['labelled_px'] += int(q.sum()); CR['bad_px'] += int((q & B[t_]).sum()); CR['miss_px'] += int((q & Ms[t_]).sum()); CR['foreign_host'] += int(w not in set(W.WP))
                Bf = np.asarray(e['B'], np.float64); qq = lambda D_: np.clip(np.rint(Bf + np.asarray(D_, np.float64)), 0, 255).astype(np.uint8)
                CR['loss_px_changed_by_neigh'] += int(((np.asarray(e['ua']) != qq(e['Ea'])).any(0) & q).sum() + ((np.asarray(e['ub']) != qq(e['Eb'])).any(0) & q).sum())
                for n in nb: Kn = np.asarray(n['K'], bool); nbp = int((Kn & B[t_]).sum()); CR['neighbours'] += 1; CR['neigh_px'] += int(Kn.sum()); CR['neigh_bad_px'] += nbp; CR['neigh_miss_px'] += int((Kn & Ms[t_]).sum()); CR['neigh_with_bad'] += nbp > 0
    return dict(L=L, N=N, G=G, FL=FL, CR=CR)
def ringpart(L):
    rb, ri = np.array([o['basics'] for o in L]), np.array([o['ring'] for o in L]); pl = [o['place'] for o in L]; ci, npl = place_ci(ri, pl)
    r1 = np.array([o['basics_rule1'] for o in L]); cb, _ = place_ci(rb, pl)
    return dict(n=len(L), places=npl, basics=share(rb), basics_place95=cb, half_interval=[0.278, 0.334], basics_rule1=share(r1), basics_rule1_label="(269)'s 0.283 rule, counts the 255 band", ring=share(ri), diff=share(ri) - share(rb), table=dict(both=int((rb & ri).sum()), basics_only=int((rb & ~ri).sum()), ink_only=int((~rb & ri).sum()), neither=int((~rb & ~ri).sum())),
                ring_wilson95=wilson(ri), ring_place95=ci)
def g8(rows): S = AU.summary([o for o in rows]); return dict(G8=S['G8'], G8_ci95=S['G8_ci95'], n=S['n_letters'], n_dose=S['n_dose'], places=S['n_places'], q=S['G8_quartiles'])
def flog_ok(FL, Fl, Fn): return dict(calls=len(FL), letters=sum(r['role'] != 'n' for r in FL), neighbours=sum(r['role'] == 'n' for r in FL), PASS=all(r['F'] == (Fn if r['role'] == 'n' else Fl) for r in FL))
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'part', 'out')]; p.add_argument('--cfile', required=True); p.add_argument('--r10', required=True)
    p.add_argument('--c1', default=None); a = p.parse_args(); a.todo, a.steps, a.dry, a.out_ = 'T1R0:511', 19200, False, a.out
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); a.part in ('c0', 'c1', 'b', 'e') or sys.exit('REFUSED: part')
    R2.F0.m0_check(); md5f(a.cfile) == R2.CF_MD5 or sys.exit('REFUSED: not C_PUBF_M'); md5f(a.hosts) == R2.mcell.CELLS[R2.CELL]['hosts'] or sys.exit('REFUSED: not HOSTS_P4M')
    Pstar = None
    if a.part in ('b', 'e'):
        a.c1 or sys.exit('REFUSED: --c1 needed'); C1 = json.load(open(a.c1)); SMOKE == bool(C1.get('SMOKE')) or sys.exit('REFUSED: smoke / deciding mix'); (C1.get('PASS') is True or (SMOKE and C1.get('SMOKE'))) and C1.get('neigh') == 'strict' or sys.exit('REFUSED: c1 did not PASS, or another neighbour rule'); Pstar = float(C1['P_star']) if C1.get('P_star') is not None else (0.3 if SMOKE else sys.exit('REFUSED: no P*'))
    t0 = time.time(); W = World(a); FT = W.F; print('built', a.part, 'F_T', FT, 'neigh strict', round(time.time() - t0), 's', flush=True); sc = W.selfcheck(); print('selfcheck PASS', flush=True)
    O = dict(tool='audit_c6.py', part=a.part, filed='(274) cd113b9a 3; (274a) ba03a933; (274b) b16b0a05; (274c) d42742ae', neigh='strict', F_T=FT, F_M0=F_M0, R_T=FT / F_M0, target=TARGET, selfcheck=sc,
             code={'audit_c6.py': md5f(os.path.abspath(__file__))} | T6.code() | {os.path.basename(f): m for f, m in PIN.items()}, inputs=dict(cfile=md5f(a.cfile), hosts=md5f(a.hosts), c1=md5f(a.c1) if a.c1 else None))
    if a.part == 'c0':
        r = run_pass(W, K_CHECK, 0.0, FT, FT, dose=False); sum(x['role'] == 'n' for x in r['FL']) == 0 or sys.exit('STOP: a neighbour at P_FE3 = 0'); R = ringpart(r['L'])
        R['gate_agree'] = abs(R['diff']) <= TOL_RING; R['gate_outside'] = abs(R['ring'] - TARGET) > TOL_RING; R['basics_vs_0283'] = 0.283; O |= dict(P_FE3=0.0, k=[K_CHECK.start, K_CHECK.stop], c0=R, PASS=R['gate_agree'] and R['gate_outside'])
        msg = f"C0 {'PASS' if O['PASS'] else 'FAIL'} basics {R['basics']:.4f} ring {R['ring']:.4f} diff {R['diff']:+.4f} table {R['table']} n {R['n']}"
    elif a.part == 'c1':
        cal = []
        for P in P_GRID: r = run_pass(W, K_CAL, P, FT, FT, dose=False); cal.append(dict(P=P, ring=share([o['ring'] for o in r['L']]), n=len(r['L']), neighbours=sum(x['role'] == 'n' for x in r['FL']))); print('cal', cal[-1], round(time.time() - t0), 's', flush=True)
        rs = [c['ring'] for c in cal]
        if max(rs) < LO_BUILD: O |= dict(calibration=cal, P_star=None, PASS=False, verdict='NOT BUILDABLE: no P_FE3 up to 1 reaches 0.420'); msg = 'C1 NOT BUILDABLE'
        else:
            Ps = 0.0 if rs[0] >= TARGET else P_GRID[int(np.argmax(rs))]
            for (p0, r0), (p1, r1) in zip(zip(P_GRID, rs), zip(P_GRID[1:], rs[1:])):
                if rs[0] < TARGET and r0 < TARGET <= r1: Ps = p0 + (TARGET - r0) * (p1 - p0) / (r1 - r0); break
            Pt = 1.0 if rs[-1] < 0.306 else 0.0
            for (p0, r0), (p1, r1) in zip(zip(P_GRID, rs), zip(P_GRID[1:], rs[1:])):
                if r0 < 0.306 <= r1: Pt = p0 + (0.306 - r0) * (p1 - p0) / (r1 - r0); break
            Ps = round(Ps, 3); r = run_pass(W, K_CHECK, Ps, FT, FT, dose=False); R = ringpart(r['L']); R['gate'] = abs(R['ring'] - TARGET) <= TOL_RING; R['neighbours'] = sum(x['role'] == 'n' for x in r['FL'])
            O |= dict(calibration=dict(k=[K_CAL.start, K_CAL.stop], grid=cal), P_typ=round(Pt, 3), P_typ_note='(274c): beside, reported only if c0 rule (2) share < 0.278; ring 0.306 on the calibration curve', P_star=Ps, P_rule='first adjacent grid pair with ring(lo) < 0.450 <= ring(hi) = the smallest P reaching 0.450 ((274b) 3)', check=dict(k=[K_CHECK.start, K_CHECK.stop]) | R, PASS=R['gate'])
            msg = f"C1 {'PASS' if O['PASS'] else 'FAIL'} P* {Ps} ring {R['ring']:.4f} wilson {R['ring_wilson95']} place {R['ring_place95']} n {R['n']}"
    elif a.part == 'b':
        A_ = run_pass(W, K_CHECK, Pstar, FT, FT, ring=False, keep_geo=True); print('A', round(time.time() - t0), 's', flush=True)
        B_ = run_pass(W, K_CHECK, Pstar, F_M0, F_M0, ring=False, keep_geo=True); print('B', round(time.time() - t0), 's', flush=True)
        C_ = run_pass(W, K_CHECK, Pstar, FT, F_M0, ring=False, keep_geo=True); print('C', round(time.time() - t0), 's', flush=True)
        U_ = run_pass(W, K_CHECK, 0.0, F_M0, F_M0, ring=False); print('U', round(time.time() - t0), 's', flush=True)
        same = A_['G'] == B_['G'] == C_['G']; nA, nB, nC = g8(A_['N']), g8(B_['N']), g8(C_['N']); lA, lB, lU = g8(A_['L']), g8(B_['L']), g8(U_['L']); RT = FT / F_M0
        gate = lambda x: dict(ratio=x, rel=x / RT - 1, PASS=abs(x / RT - 1) <= TOL_DOSE)
        b2 = gate(nA['G8'] / nB['G8']); b3 = gate(nC['G8'] / nB['G8']); b3['flagged'] = not b3['PASS']; b4 = gate(lA['G8'] / lU['G8']); b4['same_draws_A_over_B'] = lA['G8'] / lB['G8']
        fl = dict(A=flog_ok(A_['FL'], FT, FT), B=flog_ok(B_['FL'], F_M0, F_M0), C=flog_ok(C_['FL'], FT, F_M0), U=flog_ok(U_['FL'], F_M0, F_M0))
        O |= dict(P_FE3=Pstar, k=[K_CHECK.start, K_CHECK.stop], same_geometry_ABC=same, neighbours=dict(A=nA, B=nB, C=nC), letters=dict(A=lA, B=lB, U=lU), b2=b2, b3=b3, b4=b4, flog=fl,
                  PASS=bool(same and b2['PASS'] and b3['flagged'] and b4['PASS'] and all(v['PASS'] for v in fl.values())))
        msg = f"B {'PASS' if O['PASS'] else 'FAIL'} b2 {b2['ratio']:.4f} ({b2['rel']:+.4f}) b3 {b3['ratio']:.4f} flagged {b3['flagged']} b4 {b4['ratio']:.4f} ({b4['rel']:+.4f}) RT {RT:.4f} neigh n {nA['n']} same {same} flog {[v['PASS'] for v in fl.values()]}"
    else:
        r = run_pass(W, K_CHECK, Pstar, FT, FT, ring=False, dose=False, crop=True); CR = r['CR']; print('E strict', round(time.time() - t0), 's', flush=True)
        W.rule(True); rb_ = run_pass(W, K_CHECK, Pstar, FT, FT, ring=False, dose=False, crop=True); W.rule(False); KB = rb_['CR']; kb_flag = KB['neigh_with_bad'] + (KB['neigh_miss_px'] > 0) >= 1; print('E frozen known-bad', round(time.time() - t0), 's', flush=True)
        IT = dict(items=len(W.ink.w), ink_bad_px=0, blank_bad_px=0, items_with_blank_bad=0)
        for i, w in enumerate(W.ink.w):
            B, _ = W.bad(w); ty, tx = int(W.ink.I[i][7]), int(W.ink.I[i][8]); b = B[ty:ty + 160, tx:tx + 160]; l = W.ink.lab[i]; IT['ink_bad_px'] += int(((l == 1) & b).sum()); nb_ = int(((l == 0) & b).sum()); IT['blank_bad_px'] += nb_; IT['items_with_blank_bad'] += nb_ > 0
        sl = []
        for k in range(3):
            W.dial(Pstar, FT, FT); X1 = W.z.at(k); W.dial(0.0, FT, FT); X0 = W.z.at(k); sl.append(all(h(X1[0][j]) == h(X0[0][j]) and h(X1[1][j]) == h(X0[1][j]) for j in range(12)))
        pair_ok = CR['bad_px'] == CR['miss_px'] == CR['foreign_host'] == 0 and CR['pairs'] == 2 * len(K_CHECK); neigh_ok = CR['neigh_bad_px'] == CR['neigh_miss_px'] == 0; item_ok = IT['ink_bad_px'] == IT['blank_bad_px'] == 0
        O |= dict(P_FE3=Pstar, k=[K_CHECK.start, K_CHECK.stop], pairs=CR, items=IT, real_slots_equal_k012=sl, pair_PASS=pair_ok, neighbour_PASS=neigh_ok, item_PASS=item_ok, known_bad_frozen_rule=KB | dict(flagged=bool(kb_flag)),
                  loss_px_changed_by_neigh=CR['loss_px_changed_by_neigh'], PASS=bool(pair_ok and item_ok and all(sl) and neigh_ok and kb_flag))
        msg = f"E {'PASS' if O['PASS'] else 'FAIL'} pairs {CR['pairs']} bad {CR['bad_px']} miss {CR['miss_px']} neigh {CR['neighbours']} neigh_bad_px {CR['neigh_bad_px']} ({CR['neigh_with_bad']}) items {IT} slots {sl} known-bad flagged {kb_flag} ({KB['neigh_with_bad']} of {KB['neighbours']}) loss px changed {CR['loss_px_changed_by_neigh']}"
    O['SMOKE'] = SMOKE; O['sec'] = time.time() - t0; json.dump(O, open(a.out + '.tmp', 'w'), indent=1, default=float); os.replace(a.out + '.tmp', a.out); print(msg, a.out, md5f(a.out), flush=True)
