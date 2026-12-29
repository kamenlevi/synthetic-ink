"""THE ONE BINDING DEPTH RERUN of the judge the test rules cc5ad716 §4. Both painters, each letter's FIRST depth shift, V2's structure, 4,000 looks per cell, .25 grid. T = smallest grid value with truth >= .80 and each +-3 <= .20; it decides whatever it shows. No second rerun.
Base: redrule_first.py 4800b346 (reference, residuals, estimator, bootstrap, (33)'s seeds 34 / 36 as ONE stream per painter, continued past the old 400 looks). Changed, as declared: 4,000 looks; the law from LAWS_V2c; targets STRATIFIED over all of V2's 0139 letters of the painter, of which the mid + strong ones are read.
Unit and count come from gate_v2.py: shape() resamples u = np.unique(g) over the mid + strong 0139 letters, g = P.unit of the window = the manifest's comp; 35 places, 166 letters by ITEMS_V2 (the checker's recount).
"""
import sys, json, hashlib, collections; S0 = 'LABS/first_painters/'; sys.path[:0] = [f'{S0}/code/cgen4', f'{S0}/code/proxy4']; LP, MODEL = sys.argv[1], int(sys.argv[2]); sys.argv = ['x', 'y']; import numpy as np, lawfit as LF; from dial import mv; CV = LF.C
src = open(f'{S0}/code/cgen4/shapepower.py').read(); assert hashlib.md5(src.encode()).hexdigest() == '442a65e6e549f0118523000e4387c71c'; exec(src[:src.index('\ndef looks(')].replace('__file__', f"'{S0}/code/cgen4/shapepower.py'")); md = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); f, L = MODEL, json.load(open(LP)); print('---- redrule4.py (binding, first shift)', md(__file__), '| LAWS', md(LP), '| lawfit', md(LF.__file__)); SC = 'PHerc0139'
c, a = (L['depth'][f'{f} {SC}'][k] for k in 'ca'); w = L['strength'][f'{f} {SC}']; FL = L['floor'][SC]; PK = 'DISK/prizes_renders/the painter lab/cgen51_pack'; W = json.load(open(f'{PK}/MANIFEST_V5.json'))['windows']; I = np.load(f'{PK}/ITEMS_V2.npz')['items']; CNT = np.array(sorted(collections.Counter(W[r[3]]['comp'] for r in I if r[0] > 0 and W[r[3]]['sample'] == SC).values()))
P_, g_, st_ = LF.rows(f, SC); T_ = LF.table(P_[st_ != 'faint']); AMP = (T_[:, int(np.floor(c)) + 9] + T_[:, int(np.ceil(c)) + 9]) / 2 / CV.unit(REF); AMP = AMP[AMP > 0]; print(f'model {f}: c {c}, a {a}, law lo {w["lo"]}, factor {w["f"]}, floor {FL} | letter strength relative to the reference, 10 / 50 / 90 %:', np.round(np.percentile(AMP, [10, 50, 90]), 2), f'| V2: {len(CNT)} places, {CNT.sum()} mid + strong letters'); rg = np.random.default_rng({0: 34, 1: 36}[f]); NL = 4000; NB = 2000; NA = sum(W[r[3]]['sample'] == SC for r in I); assert len(CNT) == 35 and CNT.sum() == 166; import uselaw as UL; one = lambda: int(np.floor(rg.uniform(-a, a) + rg.random()))
def place(Q, nl, st, u):
    s = np.array([CV.unit(mv(Q, k)) for k in range(-9, 10)]); k0 = one(); o, r = [], []
    for A, v in zip(rg.choice(AMP, nl), u):
        t = UL.target(v, w['lo'], w['hi']); F = lambda k: A * np.clip(t / max(A * s[k + 9], 1e-3), *w['f']) * mv(Q, k); bad = lambda k: w['f'][1] * A * s[k + 9] < FL; o.append(F(k0)); k = k0; n = 0
        while bad(k) and n < 50: k = int(np.floor(rx.uniform(-a, a) + rx.random())); n += 1
        st[0] += 1; st[1] += n > 0
        if bad(k): st[2] += 1
        else: r.append(F(k))
    return np.mean(o, 0), np.mean(r, 0) if r else None
rx = np.random.default_rng([40, f])                                                                  # the redraws use a stream of their own, so the deciding numbers do not depend on them
def looks(k, cnt):
    o, e = [], []; st = [0, 0, 0]
    for _ in range(NL):
        t = bw(len(D), 1)[0] @ D; n = len(cnt); X = (shift(t, k) if k else t) + G['pooled'][rg.integers(0, len(G['pooled']), n)]; u = np.split(UL.strat(NA, rg)[:cnt.sum()], np.cumsum(cnt)[:-1]); V = [place(x_, m, st, q_) for x_, m, q_ in zip(X, cnt, u)]; P = np.array([v[0] for v in V]); b, q = bw(len(P), NB), bw(len(D), NB) @ D; p = b @ P; of = offset(p, q); o.append((np.percentile(cc(p, q), 2.5), dist(P.mean(0), REF), np.abs(np.percentile(of, [2.5, 97.5])).max(), np.median(of)))
        i = [j for j, v in enumerate(V) if v[1] is not None]; R = np.array([V[j][1] for j in i]); z = b[:, i]; z = z / z.sum(1, keepdims=True); ov = offset(z @ R, q); e.append((np.abs(np.percentile(ov, [2.5, 97.5])).max(), np.median(ov)))
    return np.array(o), np.array(e), st[1] / st[0], st[2] / st[0]
R = {k: looks(k, CNT) for k in (0, -3, 3)}; se = lambda p: (p * (1 - p) / NL) ** .5; G4 = np.arange(.25, 8.01, .25); ps = lambda c, i, T: float((R[c][i][:, 2 if i == 0 else 0] <= T).mean()); OK = [t for t in G4 if ps(0, 0, t) >= .8 and ps(-3, 0, t) <= .2 and ps(3, 0, t) <= .2]; T = OK[0] if OK else None; show = lambda i, T: ' | '.join(f"{n} {ps(c, i, T):.4f} (SE {se(ps(c, i, T)):.4f})" for n, c in (('truth', 0), ('-3', -3), ('+3', 3)))
print(f"model {f}, {len(CNT)} places, {CNT.sum()} letters, {NL} looks per cell\nDECISION: {'T ' + format(T, '.2f') + ' RESOLVABLE' if T else 'NO T QUALIFIES -> NOT RESOLVABLE'}"); T0 = T or next((t for t in G4 if ps(0, 0, t) >= .8), G4[-1])
for t in (T0 - .25, T0, T0 + .25): print(f'   first shift, DEPTH passes at T {t:.2f}: {show(0, t)}')
al = {c: float(((v[0][:, 0] > 0) & (v[0][:, 1] <= LIM) & (v[0][:, 2] <= T0)).mean()) for c, v in R.items()}; print(f'   all three SHAPE bars at T {T0:.2f}: truth {al[0]:.4f}, -3 {al[-3]:.4f}, +3 {al[3]:.4f}')
print(f'   report-only, delivered crops at T {T0:.2f}: {show(1, T0)}')
for n, c in (('truth', 0), ('-3', -3), ('+3', 3)): v = R[c]; dl = v[1][:, 1] - v[0][:, 3]; print(f'   {n}: median offset first shift {np.median(v[0][:, 3]):+.2f}, delivered {np.median(v[1][:, 1]):+.2f}; Delta median {np.median(dl):+.2f}, 5 / 95 % {np.percentile(dl, 5):+.2f} / {np.percentile(dl, 95):+.2f}, |Delta| < 1.5 in {(np.abs(dl) < 1.5).mean():.4f} | redrawn {v[2]:.3f}, dropped {v[3]:.3f}')
