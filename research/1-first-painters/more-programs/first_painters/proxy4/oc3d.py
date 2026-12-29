"""Operating characteristic of A3's step 3d and the thresholds of the judge the test rulesa64e7, computed before any 3d run is read. Opens no A3 run.
STATISTIC of each bar: the POINT ESTIMATE flags3.py computes (letters -> surface components by sqrt(letters) -> bins mixed .45 / .35 / .20 -> mean over 3 seeds x 2 halves), through flags3.reader() itself.
THRESHOLD c: smallest value on a .005 grid where a broken stand-in (true 0) passes ('estimate > c') in <= 20 % of made-up 3d runs; it counts only if an ideal one (true .05) passes there in >= 80 %; else REPORT-ONLY.
STAND-INS, from A2's opened runs only: each of 3d's surface components takes a random one of A2's 29 components; each of its letters takes a random letter of the same strength from that component (if it has none of that strength: from all letters of that strength), with that letter's real gains of 3 seeds. R = network S, R25 = network L on the SAME letter. The second half repeats the letters with the seeds in another order, so it adds no new papyrus. Then one constant shift puts the mean of all made-up runs exactly on the stated true value.
"""
import sys, json, os; A_ = sys.argv[1:]; sys.argv = ['power3d.py', 'none', A_[1]]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, power3d as P; F, an = P.F, P.an; n = int(A_[1])
DS, DL = P.a2('S', 'REAL'), P.a2('L', 'REAL'); assert all((a[1] == b[1]).all() and (a[2] == b[2]).all() for a, b in zip(DS, DL)); C = np.concatenate([d[0] for d in DS]); B = np.concatenate([d[2] for d in DS]); GS, GL = (np.concatenate([d[3] for d in D], 1) for D in (DS, DL)); GS, GL = (g - np.array([g[:, B == b].mean() for b in range(3)])[B] for g in (GS, GL)); AC = np.unique(C); IX = {(a, b): np.nonzero((C == a) & (B == b))[0] for a in AC for b in range(3)}; ALLB = {b: np.nonzero(B == b)[0] for b in range(3)}
TB = P.binof(P.TM); TC = P.cid[P.U]; CELLS = ('0B', '1B'); SD = (11, 12, 13); U0 = np.full(len(TB), .5); WN = np.array(P.W33)
def draw(rng):
    pick = AC[rng.integers(0, len(AC), TC.max() + 1)]; i = np.empty(len(TB), int)
    for k, (c, b) in enumerate(zip(TC, TB)): q = IX[pick[c], b]; q = q if len(q) else ALLB[b]; i[k] = q[rng.integers(len(q))]
    return i
def world(rng, harsh):
    i = draw(rng); R = {}; j = draw(rng) if harsh else None
    for c in CELLS:
        p, q = rng.permutation(3), rng.permutation(3)
        for s, z in enumerate(SD): a, b = GS[p[s], i], GL[q[s], i]; b = np.sqrt(.5) * b + np.sqrt(.5) * GL[q[s], j] if harsh else b; [R.__setitem__(('HS', m, c, z), dict(u_win=P.U, u_tmed=P.TM, u_auc=.5 + x, u_auc0=U0, wins=WN)) for m, x in (('R', a), ('R25', b))]
    return R
def point(E, a): return E.ci(E.gain(f'HS_{a}', 0, F.ALL))['v']
def runs(harsh):
    o = []
    for k in range(n):
        R = world(np.random.default_rng([37, int(harsh), k]), harsh); r = []
        for cells, fold in ((CELLS, None), (('0B',), 0), (('1B',), 1)): E = F.reader(R, P.J, cells, fold); v, w = point(E, 'R'), point(E, 'R25'); r += [v, v - w]; L2 = w if fold is None else L2
        o.append(r + [L2])
    o = np.array(o); return o - o.mean(0)                                                   # exact shift to true value 0
an.NB = int(os.environ.get('OC_NB', 4)); grid = np.arange(0, .0501, .005); out = dict(nsim=n, bars={}); names = ['level, pooled', 'R - R25, pooled', 'level, fold 0', 'R - R25, fold 0', 'level, fold 1', 'R - R25, fold 1', 'level, pooled, noise of network L']
for harsh in (False, True):
    Q = runs(harsh); tag = 'R25 half alike (harsh)' if harsh else 'variance as in A2 (test rules)'; print('==', tag)
    for k, nm in enumerate(names):
        if harsh and nm.startswith('level'): continue
        x = Q[:, k]; b, g = [(x > c).mean() for c in grid], [(x + .05 > c).mean() for c in grid]; c = next((i for i, v in enumerate(b) if v <= .20), None); ok = c is not None and g[c] >= .80; out['bars'][f'{nm} | {tag}'] = dict(scatter=float(x.std()), c=None if c is None else round(float(grid[c]), 3), broken=float(b[c]) if c is not None else None, ideal=float(g[c]) if c is not None else None, counts=bool(ok), oc={f'{q:.3f}': [round(float(u), 3), round(float(v), 3)] for q, u, v in zip(grid, b, g)}); print(f'   {nm:16s} scatter {x.std():.4f} | c = {grid[c]:.3f}: broken passes {b[c]:.1%}, ideal (.05) passes {g[c]:.1%} -> {"COUNTS" if ok else "REPORT-ONLY"}')
    if not harsh: base = Q
    WHO = {'broken in both': (0, 0), 'reads .05, uses 0': (.05, 0), 'reads 0, uses .05': (0, .05), 'A2-like .04 / .01': (.04, .01), 'ideal .05 / .05': (.05, .05), 'good .10 / .04': (.10, .04)}
    for gt, (m, f) in {'pooled only, R - R25 > .010': (.010, None), 'pooled only, R - R25 > .020': (.020, None), 'pooled R - R25 > .010 and both folds > .015': (.010, .015)}.items(): out[f'joint | {gt} | {tag}'] = {kn: round(float(((Q[:, 0] + u > .025) & (Q[:, 1] + w > m) & (np.ones(n, bool) if f is None else (Q[:, 3] + w > f) & (Q[:, 5] + w > f))).mean()), 3) for kn, (u, w) in WHO.items()}
print('ALL GATING BARS TOGETHER (level > .025 in each):'); [print('  ', k[8:], v) for k, v in out.items() if k.startswith('joint')]
out.update(a2_files={f: P.real3.A.md5f(f'{P.S}/data/proxy/cgen4/runs/a2{f}') for f in [f'{q}_A/REAL__{c}__n100__s{s}.npz' for q in 'SL' for c in P.CELLS for s in (1, 2, 3)]}, code={f: P.real3.A.md5f(f'{P.S}/code/proxy4/{f}') for f in ('oc3d.py', 'power3d.py', 'read3a.py')}, sel=P.real3.SEL_MD5, mc_se_at_20pct=float(np.sqrt(.16 / n)), tag="variance from A2's 2D readers, not from the 3D stem"); json.dump(out, open(A_[0], 'w'), indent=1); print('Monte Carlo error at 20 %:', round(out['mc_se_at_20pct'], 4))
