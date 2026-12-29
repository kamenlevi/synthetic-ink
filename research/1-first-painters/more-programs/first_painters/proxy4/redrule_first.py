"""VARIANT for the judge, not a decision: redrule.py with the redraw switched OFF, i.e. the depth check read on every letter's FIRST shift, before any redraw or drop (those crops are measured only; what A3 trains on keeps the redraw rule). Everything else, seeds included, is redrule.py's text."""
"""the judge the test rules: the depth limit T recomputed with the per-crop REDRAW in the truth and the +-3 stand-ins. dialrule.py 4175d3e1's rule (= (33)'s rule1) and its seeds (34 for model 0, 36 for model 1), reference, residuals, estimator, bootstrap, 400 looks and T grid are kept; NEW, mirroring gate_v2.py's draws(): a place holds several letters (V2's own counts of mid + strong letters per 0139 place, from ITEMS_V2's labels); all of them take the place's first shift; each has its own strength and factor from the filed law; a letter whose ink the shift pushes below the floor even at the top factor redraws its shift (<= 50 times), else is dropped; the place's profile = mean of its letters' delivered profiles.

DECLARED BEFORE THE RUN: T = smallest .25 step at which the truth passes DEPTH in >= 80 % of looks; usable only if each +-3 control passes in <= 20 %. The line 'V2 structure' DECIDES (all 0139 places with mid + strong letters in ITEMS_V2, which is what the gate reads). '22 places' ((33)'s older count) is report-only."""
import sys, json, hashlib, collections; S0 = 'LABS/first_painters/'; sys.path[:0] = [f'{S0}/code/cgen4', f'{S0}/code/proxy4']; LP, MODEL = sys.argv[1], int(sys.argv[2]); sys.argv = ['x', 'y']; import numpy as np, lawfit as LF; from dial import mv; CV = LF.C
src = open(f'{S0}/code/cgen4/shapepower.py').read(); assert hashlib.md5(src.encode()).hexdigest() == '442a65e6e549f0118523000e4387c71c'; exec(src[:src.index('\ndef looks(')].replace('__file__', f"'{S0}/code/cgen4/shapepower.py'")); md = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); f, L = MODEL, json.load(open(LP)); print('---- redrule_first.py (depth read on the first shift)', md(__file__), '| LAWS', md(LP), '| lawfit', md(LF.__file__)); SC = 'PHerc0139'
c, a = (L['depth'][f'{f} {SC}'][k] for k in 'ca'); w = L['strength'][f'{f} {SC}']; FL = L['floor'][SC]; PK = 'DISK/prizes_renders/the painter lab/cgen51_pack'; W = json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']; I = np.load(f'{PK}/ITEMS_V2.npz')['items']; CNT = np.array(sorted(collections.Counter(W[r[3]]['comp'] for r in I if r[0] > 0 and W[r[3]]['sample'] == SC).values()))
P_, g_, st_ = LF.rows(f, SC); T_ = LF.table(P_[st_ != 'faint']); AMP = (T_[:, int(np.floor(c)) + 9] + T_[:, int(np.ceil(c)) + 9]) / 2 / CV.unit(REF); AMP = AMP[AMP > 0]; print(f'model {f}: c {c}, a {a}, law lo {w["lo"]}, factor {w["f"]}, floor {FL} | letter strength relative to the reference, 10 / 50 / 90 %:', np.round(np.percentile(AMP, [10, 50, 90]), 2), f'| V2: {len(CNT)} places, {CNT.sum()} mid + strong letters'); rg = np.random.default_rng({0: 34, 1: 36}[f]); one = lambda: int(np.floor(rg.uniform(-a, a) + rg.random()))
def place(Q, nl, st):
    s = np.array([CV.unit(mv(Q, k)) for k in range(-9, 10)]); k0 = one(); o = []
    for A in rg.choice(AMP, nl):
        k = k0; n = 0
        pass
        st[0] += 1; st[1] += n > 0
        
        t = np.exp(rg.uniform(np.log(w['lo']), np.log(w['hi']))); o.append(A * np.clip(t / max(A * s[k + 9], 1e-3), *w['f']) * mv(Q, k))
    return np.mean(o, 0) if o else None
def looks(k, cnt):
    o = []; st = [0, 0, 0]
    for _ in range(NL): t = bw(len(D), 1)[0] @ D; n = len(cnt); X = (shift(t, k) if k else t) + G['pooled'][rg.integers(0, len(G['pooled']), n)]; P = np.array([p for p in (place(x_, m, st) for x_, m in zip(X, cnt)) if p is not None]); p, q = bw(len(P), NB) @ P, bw(len(D), NB) @ D; o.append((np.percentile(cc(p, q), 2.5), dist(P.mean(0), REF), np.abs(np.percentile(offset(p, q), [2.5, 97.5])).max()))
    return np.array(o), st[1] / st[0], st[2] / st[0]
for nm, cnt in ((f'V2 structure, {len(CNT)} places (DECIDES)', CNT), ('22 places, report-only', rg.choice(CNT, 22, replace=False))):
    R = {k: looks(k, cnt) for k in (0, -3, 3)}; K = {k: v[0] for k, v in R.items()}; T = next((t for t in np.arange(.25, 8.01, .25) if (K[0][:, 2] <= t).mean() >= .8), None)
    if T is None: print(f'model {f}, {nm}: no T -> NOT RESOLVABLE', flush=True); continue
    d = {k: (v[:, 2] <= T).mean() for k, v in K.items()}; al = {k: ((v[:, 0] > 0) & (v[:, 1] <= LIM) & (v[:, 2] <= T)).mean() for k, v in K.items()}; print(f"model {f}, {nm}: T {T:.2f} | DEPTH passes: truth {d[0]:.3f}, -3 {d[-3]:.3f}, +3 {d[3]:.3f} | all three bars: truth {al[0]:.3f}, -3 {al[-3]:.3f}, +3 {al[3]:.3f} | letters redrawn / dropped: truth {R[0][1]:.3f} / {R[0][2]:.3f}, -3 {R[-3][1]:.3f} / {R[-3][2]:.3f}, +3 {R[3][1]:.3f} / {R[3][2]:.3f} -> {'RESOLVABLE' if d[-3] <= .2 and d[3] <= .2 else 'NOT RESOLVABLE'}", flush=True)
