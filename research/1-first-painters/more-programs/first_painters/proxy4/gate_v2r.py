"""

       gate_v2.py read OUT LAWS.json INPUTS.json    the one look: needs the checker's line 'V2 LOOK OK: gate <md5> + LAWS <md5> + INPUTS <md5>', then creates INPUTS' 'once' file. INPUTS with rehearsal = true: the same path on a spent pack; it refuses V2's files
       (rows | dcopy: the read's own worker processes; they refuse to run without the 'once' file of exactly this gate, these laws and these inputs)
ONCE: the marker holds the three md5s. A second read is refused, with one exception: if the machine stopped the run BEFORE any flag was printed (no V2_FLAGS.json), the same three md5s may resume; finished worker files are kept, nothing can have been seen or changed.
Settings. MATCHED: base w, factor 1, depth shift from the filed law. RANDOMIZED: strength factor and depth shift from the filed laws. Both are the use-time procedure of (35) 3(d): X = clip(B + f * shift_k(D)). Out of range: LAWS' redraw rule (lawfit.py).
Units: V2's places (surface components). 'pooled' = both painters' crops of the same letters; a place is always left out and redrawn WHOLE, for both painters together. In the power runs each painter had its own places, so there this was the same thing.
Reused by md5, not rewritten: delta5 597da3d4 (measure, deliver), detector5 (controls, AUC), powerastar2 69414334 fit() = the A* scorer of the power runs, relbase rel() = its |AUC - .5| difference and P95 bound over places, dial (mv, ref, bs), shapepower's reference, check5 (boot, patch_at, nn_dist = D)."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '4')
import sys, json, hashlib, types, time, re, zipfile, zlib, textwrap, subprocess; import numpy as np
S = 'LABS/first_painters/'; H = f'{S}/code/cgen4'; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, H]; m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); MODE, OUT = sys.argv[1:3]; ARG = sys.argv[3:]; assert MODE in ('test', 'read', 'rows', 'dcopy'); import uselaw as E_U
T9 = 'DISK/prizes_renders/the painter lab'; N9 = f'{S}/data/night'; EX = 'LABS/checks/work/out/BOARD'; CODE = {'delta5.py': '597da3d4', 'dial.py': 'e3a87175', 'relbase.py': '9d997e85ae95ba29a8e8f9240a61f80c', 'powerastar2.py': '69414334', 'detector5.py': '33fa522d83a7576f6cf6867beb8a5a73', 'check5.py': 'c1dbf2d5907269ce741e7b0fcd78c948', 'shapepower.py': '442a65e6'}
for n, h in CODE.items(): assert m5(f'{H}/{n}').startswith(h), n
CKPT = {0: '8321921d450ff9275407e2dca16fb3a2', 1: '4f52a6c3cd9e84e19363570fa2869e83'}; BASE = {0: 1.0, 1: 2.5}; SC39, SC14 = 'PHerc0139', 'PHerc0814'
BAND = {SC39: dict(top=3.20, bottom=.485, floor=.2425), SC14: dict(top=2.44, bottom=.375, floor=.1875)}                       # (28) 2; TOP only bounds MASS and is printed, it does not gate: (38) 2
ASTAR = {('0', 'all'): .050, ('0', 'ms'): .064, ('pooled', 'all'): .077}                              # POWERASTAR2; every other A* cell is uninformative: report-only
def slicef(p, a, b, ns): t = open(p).read(); i = t.index(a); t = t[i:t.index(b, i)]; ls = t.split('\n'); exec(textwrap.dedent('\n'.join([' ' * (len(open(p).read()[:i].split('\n')[-1])) + ls[0]] + ls[1:])), ns); return ns
def load():
    import dial, uselaw; argv = sys.argv; sys.argv = ['delta5.py', f'{OUT}/d5']; t = open(f'{H}/delta5.py').read(); d = types.ModuleType('delta5'); d.__file__ = f'{H}/delta5.py'
    try: exec(compile(t[:t.index('\nfor f in (0, 1):')], d.__file__, 'exec'), d.__dict__)
    finally: sys.argv = argv
    c5, m0 = d.check5, d.check5.measure; c5.measure = lambda x, M, K, F: m0(x, M, K, F) if M.any() else (np.full(17, np.nan), [np.nan] * 17)                       # (43): delta5's report-only second ring (rg2, not used here) can have no pixel when other ink fills the halo: no value instead of a crash
    ns = dict(np=np, det=d.det, auc=d.check5.auc, NB=2000); slicef(f'{H}/powerastar2.py', 'def fit(', 'def look(', ns); slicef(f'{H}/relbase.py', 'def rel(x, y, g):', "    say(f'relbase.py", ns); R = np.load(f'{S}/data/cgen51/power/REF51.npz'); assert m5(f'{S}/data/cgen51/power/REF51.npz').startswith('3a93c780'); r = R['kind'] == 'real'; q = R['prof'][r].astype(float).mean(0); ink = q - R['prof'][~r].astype(float).mean(0)
    return types.SimpleNamespace(d=d, dial=dial, U=uselaw, sp=dial.ref(), fit=ns['fit'], rel=ns['rel'], unit=lambda P: np.asarray(P) @ q / (ink @ q))
# ---------------------------------------------------------------- the laws at use
def crops(E, chunk, ks, fs, first=None):
    """one setting of a chunk of letters -> measured rows. Integrity (24) 0 and (32) 3(c) is asserted on every crop"""
    d, mv = E.d, E.dial.mv; I = []
    for n, (q, k, f) in enumerate(zip(chunk, ks, fs)):
        B, M, D = q['b']['x'], q['M'], q['D']; e = f * mv(D, k); z = np.zeros_like(e); X = d.deliver(B, M, e, z); assert np.isfinite(D).all() and np.array_equal(X[:, ~M], B[:, ~M]), 'outside M'; assert np.array_equal(d.deliver(B, M, z, z), B), 'strength 0'; assert np.array_equal(mv(D, 0), D), 'zero shift'; v = np.ones(17, bool); v[max(k, 0):17 + min(k, 0)] = False; assert np.array_equal(X[v], B[v]), 'vacated layers'
        if first is not None: k0, f0, red = first[n]; X0 = d.deliver(B, M, f0 * mv(D, k0), z); assert red or np.array_equal(X0, X), 'the first-shift crop differs although nothing was redrawn'                       # (40) 1
        I.append(dict(q, X=X, ink_b=e, zero_b=z))
    R, _ = d.measure(I); return {k: R[k] for k in ('st', 'g', 'sc', 'rg', 'clip', 'dp')}
def quant(L, m, scrolls):
    """stratified strength quantiles, one per letter of the whole read set: per painter and scroll (40) 6e"""
    u = np.zeros(len(scrolls)); scrolls = np.asarray(scrolls)
    for n, sc in enumerate(BAND): j = np.flatnonzero(scrolls == sc); u[j] = E_U.strat(len(j), np.random.default_rng([L['seed'], 40, m, n]))
    return u
def rows(E, get, a0, a1, m, L, u, size=128):
    """get(a, b) -> letters a..b of painter m with their base-w delta D; u = quant() of ALL letters. First shift per place, redraws per letter, seed [LAWS seed, model, letter index]: any split of the letters gives the same draws.
    -> [matched, randomized] rows of the painted letters a0..a1, and one row per letter (painted or not) with its first shift"""
    ot = [[], []]; X = []
    for a in range(a0, a1, size):
        ch = get(a, min(a + size, a1)); V = []
        for j, q in enumerate(ch):
            p = q['D'][:, q['K'][q['M']]].mean(1); t = np.array([E.unit(E.dial.mv(p, k)) for k in range(-9, 10)]); k0, f0, k, f, n = v = E.U.place(L, m, q['scroll'], t, E.U.first(L, m, q['scroll'], q['g']), u[a + j], [L['seed'], m, a + j]); V.append(v); w = L['strength'][f"{m} {q['scroll']}"]['f']; assert w[0] <= f0 <= w[1] and w[0] <= f <= w[1]
            X.append(dict(i=a + j, g=str(q['g']), scroll=q['scroll'], st=str(q['st']), redrawn=n > 0, dropped=k is None, s=f0 * t[k0 + 9], dp=f0 * E.dial.mv(p, k0)))
        j = [x for x, v in enumerate(V) if v[2] is not None]
        if not j: continue
        ch, ks, fs = [ch[x] for x in j], [V[x][2] for x in j], [V[x][3] for x in j]
        for o, f, fi in zip(ot, ([1.] * len(j), fs), (None, [(V[x][0], V[x][1], V[x][4] > 0) for x in j])): R = crops(E, ch, ks, f, fi); R.update(k=np.array(ks), f=np.array(f), scroll=np.array([q['scroll'] for q in ch]), s=E.unit(R['dp']), m=np.full(len(j), m), i=np.array([a + x for x in j])); o.append(R)
    return [cat(*o) if o else None for o in ot], {k: np.array([x[k] for x in X]) for k in X[0]}
# ---------------------------------------------------------------- the checks; each returns (PASS | FAIL | None, values)
def cat(*R): return {k: np.concatenate([r[k] for r in R]) for k in R[0]}
def sel(R, b): return np.arange(len(R['st'])) if b == 'all' else np.flatnonzero(R['st'] != 'faint')
def astar(E, R, b, margin):
    d, vi = E.d, E.d.vi; j = sel(R, b); s, g = R['sc'][j], R['g'][j]; c = lambda v: s[:, vi[v]]; base = E.fit(c('base'), c('real'), g); o = {}
    for v in ('X', 'paste', 'ptaper'): o[v] = E.rel(E.fit(c(v), c('real'), g), base, g)                                      # AUC, AUC of the untouched base, difference, its one-sided 95 % upper bound
    ctl = {v: d.det.detect(c(v), c('real'), g, 1000) for v in ('paste', 'ptaper')}; power = all(ctl[v][1] > d.det.BAR[v] and o[v][3] > margin for v in ctl); return ('UNINFORMATIVE' if not power else 'PASS' if o['X'][3] <= margin else 'FAIL'), dict(rel=o, controls=ctl, margin=margin, letters=len(j), places=len(set(g)))
def shape(E, R, T):
    """(40) 1: decides on every letter's FIRST shift, before any redraw; the same reading of the delivered crops is report-only"""
    j = np.flatnonzero((R['scroll'] == SC39) & (R['st'] != 'faint')); g = R['g'][j]; u = np.unique(g)
    if len(u) < 10: return 'UNINFORMATIVE', dict(components=len(u))
    P = np.array([R['dp'][j][g == q].mean(0) for q in u])
    if np.linalg.norm(P.mean(0)) < 1e-6: return 'FAIL', dict(components=len(u), note='no ink')
    sp = E.sp; p, q, o = E.dial.bs(sp, P, sp.D, 2000, np.random.default_rng(1610)); lo, hi = np.percentile(o[1:], [2.5, 97.5]); cl = float(np.nanpercentile(sp.cc(p[1:], q[1:]), 2.5)); dist = float(sp.dist(p[0], sp.REF)); ok = dict(corr=cl > 0, distance=dist <= sp.LIM, depth=max(abs(lo), abs(hi)) <= T); return 'PASS' if all(ok.values()) else 'FAIL', dict(ok=ok, corr_lo=cl, distance=dist, limit=sp.LIM, offset=[float(o[0]), float(lo), float(hi)], T=T, components=len(u))
CL = {'faint': 0, 'mid': 1, 'strong': 2}
def coverage(R, sc, B, mix=None):
    """(40) 6c: letters weighted by class to the mix A3 trains on; mix None = V2's own mix, report-only"""
    j = R['scroll'] == sc; s = R['s'][j]
    if len(s) < 20: return 'UNINFORMATIVE', dict(n=len(s))
    w = np.full(len(s), 1 / len(s)) if mix is None else E_U.weights(np.array([CL[str(x)] for x in R['st'][j]]), np.array(mix)); fl, bo, ms, p5, p10, p50, p90, sh = E_U.bars(s, w, (B['bottom'], B['floor'], B['top'])); return 'PASS' if fl and bo and ms else 'FAIL', dict(ok=dict(floor=fl, bottom=bo, mass=ms), old_top_met=bool(p90 >= B['top']), p5=p5, p10=p10, p50=p50, p90=p90, mass=sh, n=len(s), band=B)
def delta(E, first, R, lim, sc=SC39):
    """(40) 2: median depth offset of the delivered crops minus that of the first shifts, over the same 2,000 redraws of the places that still have painted letters; 0139, mid + strong"""
    jr, jf = (np.flatnonzero((x['scroll'] == sc) & (x['st'] != 'faint')) for x in (R, first)); u = np.unique(R['g'][jr])
    if len(u) < 10: return 'UNINFORMATIVE', dict(places=len(u))
    o = [E.dial.bs(E.sp, np.array([x['dp'][j][x['g'][j] == q].mean(0) for q in u]), E.sp.D, 2000, np.random.default_rng(1640))[2] for x, j in ((first, jf), (R, jr))]; m = [float(np.median(x[1:])) for x in o]; return 'PASS' if abs(m[1] - m[0]) < lim else 'FAIL', dict(first=m[0], delivered=m[1], delta=m[1] - m[0], limit=lim, places=len(u))
def ring(E, R, j=None):
    """(24)(d): delta5's ring statistics, its interval, bars .95-1.05, all letters"""
    d = E.d; j = np.arange(len(R['st'])) if j is None else j; g = R['g'][j]; s = R['sc'][j]; c = lambda v: s[:, d.vi[v]]; b = lambda x, y: d.check5.boot(g, lambda i: float(np.exp(np.mean(np.log(x[i] + 1e-6) - np.log(y[i] + 1e-6)))), 1000); o = {n: b(R['rg'][j][:, 0, d.ix[n]], R['rg'][j][:, 1, d.ix[n]]) for n in ['sd'] + d.BR[:4]} | {n: b(c('X')[:, d.ix[n]], c('base')[:, d.ix[n]]) for n in d.BR[4:]}; return 'PASS' if all(v[0] is not None and v[1] >= .95 and v[2] <= 1.05 for v in o.values()) else 'FAIL', o
def copying(E, Z):
    """check5's D on the raw in-place patches: nearest training patch of the painted letter against that of the real one; bar CI low of the ratio >= .95 on 'all' = PASS; point >= .95 but a wider interval = OPEN, which A3's gate allows ('D not FAIL', (24)(f), (27) C); control: a near copy must be found"""
    g, st = Z['g'], Z['st']; o = {}; ctl = float(np.median(Z['mem_ctl'])) < float(np.percentile(Z['mem_real'], 5))
    for n in ('matched', 'top'):
        for b in ('faint', 'mid', 'strong', 'all'):
            j = np.flatnonzero(st == b) if b != 'all' else np.arange(len(st)); x, y = Z[f'mem_{n}'][j], Z['mem_real'][j]; o[f'{n} {b}'] = E.d.check5.boot(g[j], lambda i: float(np.median(x[i]) / np.median(y[i])), 1000) if len(set(g[j])) > 2 else [None] * 3
    A_ = [o[f'{n} all'] for n in ('matched', 'top')]; miss = any(v[0] is None or v[0] < .95 for v in A_) or any(v[0] is not None and v[2] < .95 for v in o.values())          # read_v5.state: miss = the point value misses; a single bin only fails if its whole interval lies below (25)(2)
    return 'UNINFORMATIVE' if not ctl else 'FAIL' if miss else 'PASS' if all(v[1] >= .95 for v in A_) else 'OPEN', dict(ratios=o, near_copy_found=ctl)
DROP = .10
def kept(n, nd): return 'PASS' if nd <= DROP * n else 'FAIL', dict(letters=n, dropped=nd, bar=DROP)                              # comes with the redraw rule: a painter that paints almost nothing must not pass by having its letters dropped (spent letters: 0 dropped)
def verdict(E, A, L, N, D=None):
    """A = {painter: (matched, randomized) or None}, N = {painter: one row per letter} -> per painter: check -> (flag, values)"""
    V = {}; full = all(a is not None for a in A.values()); pa = astar(E, cat(A[0][0], A[1][0]), 'all', ASTAR['pooled', 'all']) if full else ('UNINFORMATIVE', {})
    for m, a in A.items():
        v = {'letters kept': kept(len(N[m]['i']), int(N[m]['dropped'].sum()))}; V[m] = v
        if a is None: continue
        Ma, Ra = a; v |= {'integrity': ('PASS', 'asserted on every crop'), 'A* pooled all': pa}
        for b in ('all', 'ms'):
            if (str(m), b) in ASTAR: v[f'A* own {b}'] = astar(E, Ma, b, ASTAR[str(m), b])
        v['SHAPE 0139, first shift'] = shape(E, N[m], L['T'][str(m)]); v['REDRAW DELTA 0139'] = delta(E, N[m], Ra, L['delta_max']); v |= {f'COVERAGE {s[-4:]}': coverage(Ra, s, BAND[s], L['mix'][f'{m} {s}']) for s in BAND}; v['ring matched'] = ring(E, Ma); v['ring randomized'] = ring(E, Ra); v['D copying'] = copying(E, D[m]) if D else ('NOT READ', {})
    return V
def flag(v): return 'PASS' if all(x[0] == 'PASS' or k == 'D copying' and x[0] == 'OPEN' for k, x in v.items()) else 'FAIL'
# ---------------------------------------------------------------- V2 (read) and spent rows (test)
def seal(name, V, extra):
    """"""
    cl = lambda o: {str(k): cl(v) for k, v in o.items()} if isinstance(o, dict) else [cl(v) for v in o] if isinstance(o, (list, tuple)) else o.item() if isinstance(o, np.generic) else o; p = f'{OUT}/{name}LIST_80b.zip'
    with zipfile.ZipFile(p, 'x') as z: z.writestr('values.json', json.dumps(cl(dict(values=V, **extra)), indent=1))
    J = dict(flags={str(m): {k: x[0] for k, x in v.items()} | {'PAINTER': flag(v)} for m, v in V.items()}, sealed_values_md5=m5(p), gate_md5=m5(os.path.abspath(__file__)), **{k: x for k, x in extra.items() if k.endswith('md5')}); json.dump(J, open(f'{OUT}/{name}_FLAGS.json', 'w'), indent=1); return J
def lawcheck(L):
    for m in (0, 1):
        for sc in (SC39, SC14): d, s = L['depth'][f'{m} {sc}'], L['strength'][f'{m} {sc}']; assert set(d) == {'c', 'a'} and 0 < s['f'][0] < s['f'][1] and 0 < s['lo'] < s['hi']
def v2letters(E, I, P, m, dz):
    """"""
    import items3; cg5 = E.d.cg5; c = {}
    def get(a, b):
        assert a % 128 == 0 and b - a <= 128; fp = f'{dz}/D_V2_m{m}_{a:05d}.npz'; z = np.load(fp); D, of = z['d'].astype(np.float64) / 128, z['off']; assert int(z['first']) == a and str(z['tag']) == f'V2_m{m}'; o = []
        for i, r in enumerate(I[a:b]):
            K, M, T = items3.outline(P, r); assert K.sum() == r[9] and M.sum() == r[10]; x = {}
            for n, (w, y, xx) in (('d', r[3:6]), ('b', r[6:9])): sl = (slice(y, y + 160), slice(xx, xx + 160)); x[n] = dict(x=np.array(P.sv[w][(slice(None),) + sl]), T=cg5.clean_t(P.t[w][sl]), pap=P.pap[w][sl], win=P.names[w])
            o.append(dict(st=cg5.BINS[r[0]], g=P.unit[r[3]], scroll=P.w[r[3]]['sample'], K=K, M=M, T=T, D=D[:, of[i]:of[i + 1]], **x))
        return o
    return get
MU = {SC39: 1.29, SC14: .33}; OLDTOP = {SC39: 3.20, SC14: 2.44}; TAG = "TOP bar made report-only by the judge (38), after the painters' coverage was seen; design grounds only; no new number set"
PKV = f'{T9}/cgen51_pack'; NP = 1; DEV_D = 'mps'                      # check5's own nn_dist on the Mac's GPU, 40 patches at a time (about 1 GB)
def opened(first=False):
    """checks every input by md5 and the one-look marker; returns laws, inputs"""
    lp, ip = ARG[:2]; L, J = json.load(open(lp)), json.load(open(ip)); me = [m5(os.path.abspath(__file__)), m5(lp), m5(ip)]; line = ' '.join(me)
    if not first: assert open(J['once']).read().split()[:3] == me, 'REFUSED: not the filed look'; return L, J, me
    lawcheck(L); assert set(L['shape_on'].values()) == {'first'} and L['stratified'] is True and L['delta_max'] == 1.5 and all(L['met'][k]['met'] for k in L['strength'] if k[2:] in BAND) and set(L['T']) == {'0', '1'} and L['redraw']['tries'] == 50 and m5(f'{HERE}/uselaw.py') == L['redraw']['code']; reh = J.get('rehearsal') is True
    if reh: assert not any('cgen51_pack' in str(p) or 'a3_deltas' in str(p) for p in [J['pack'], *J['files']]), 'a rehearsal never opens V2'
    else:
        assert J['pack'] == PKV; pat = re.compile(r'^\d\d:\d\d \[the judge\] -> [^:]*: the checker \(routine verifier\): V2 LOOK OK: gate ' + me[0] + r' \+ LAWS ' + me[1] + r' \+ INPUTS ' + me[2] + r'(?![0-9a-f])'); assert any(pat.match(l) for l in open(EX, errors='replace')), "REFUSED: no V2 LOOK OK line of the checker for this gate, these laws and these inputs"
        assert json.load(open(f'{N9}/read_d_S/FLAGS_d.json'))['result']['pooled']['flag'] == 'PASS', '3d has not passed'
    for p, h in J['files'].items(): assert m5(p) == h, f'REFUSED: {p} changed'
    for m in (0, 1):
        q = J['painter'][str(m)]; a = json.load(open(q['paint'])); v = json.load(open(q['venue'])); d = json.load(open(q['dpaint'])); need = [f"{q['dir']}/{n}" for n in a['files']] + [q['paint'], q['venue'], q['dpaint'], q['dfile'], f"{J['pack']}/ITEMS_V2.npz", f"{J['pack']}/sv_v.npy", f"{J['pack']}/t_v.npy", f"{J['pack']}/pap_v.npy", f"{J['pack']}/MANIFEST_V5.json", J['items_d']]; assert set(need) <= set(J['files']), 'an input without md5'
        assert a['complete'] and not a['dry'] and a['w'] == BASE[m] == d['w'] and a['model'] == m == d['model'] and d['complete'] and not d['dry'] and a['ckpt_md5'] == q['ckpt'] == v['ckpt'] == d['ckpt_md5'] and CKPT[m] == q['ckpt'] and v['verdict'] == 'PASS' and a['items_md5'] == J['files'][f"{J['pack']}/ITEMS_V2.npz"] and d['items_md5'] == J['files'][J['items_d']] and a['code']['paintlib.py'] == d['code']['paintlib.py'] == J['paintlib'] and all(J['files'][f"{q['dir']}/{n}"] == h for n, h in a['files'].items()) and d['files'][os.path.basename(q['dfile'])] == J['files'][q['dfile']], f'painter {m}: not the filed painting'
        if not reh: assert all('4090' in x['device'] for x in (a, v, d)), 'not painted on the filed GPU type'
    if os.path.exists(J['once']): assert open(J['once']).read().split()[:3] == me and not os.path.exists(f'{OUT}/V2_FLAGS.json'), 'REFUSED: V2 has been read'; print('RESUMED after a stop; no flag had been printed', flush=True)
    else:
        h = os.open(J['once'], os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(h, f'{line} {time.strftime("%F %T")}\n'.encode()); os.close(h)
    return L, J, me
def pack(E, J): P = E.d.cg5.Pack(J['pack'], 0, 'train'); return P, np.load(f"{J['pack']}/ITEMS_V2.npz")['items']
def w_rows():
    L, J, _ = opened(); m, a0, a1 = map(int, ARG[2:5]); fp = f'{OUT}/LIST_b7c{m}_{a0:05d}.npz'
    if os.path.exists(fp): return
    E = load(); P, I = pack(E, J); a1 = min(a1, len(I)); u = quant(L, m, [P.w[i]['sample'] for i in I[:, 3]]); O, X = rows(E, v2letters(E, I, P, m, J['painter'][str(m)]['dir']), a0, a1, m, L, u); np.savez(fp[:-4] + '.tmp.npz', **{f'x_{k}': v for k, v in X.items()}, **{f'{t}_{k}': v for t, R in zip('ab', O) if R is not None for k, v in R.items()}); os.replace(fp[:-4] + '.tmp.npz', fp)
def drows(E, P, z, dfile, m, ftop, Tn, part=0, parts=1, dev='cpu'):
    """check5's D. matched = the raw painting; top = zero + ftop x (ink - zero), as a top crop is made ((38) 4); both floored and clipped like the painter's own output"""
    d, c5 = E.d, E.d.check5; q = np.load(dfile); j = np.flatnonzero(z['model'] == m); assert np.array_equal(z['item'][j], q['item']); r = np.random.default_rng(5); ctl = []; V = dict(mem_matched=[], mem_top=[], mem_real=[]); u8 = lambda v: np.clip(np.floor(v), 0, 255).astype(np.uint8)
    for c in r.choice(len(Tn.comps), 10, replace=False):
        t = Tn.pos(np.random.default_rng([13, int(c)]), comp=int(c), r=8, mode='own')
        if t is not None: a = c5.patch_at(t['x'], t['K']); ctl.append(a + r.standard_normal(a.shape).astype(np.float32) * .3 * a.std())
    for n, i in enumerate(j):
        K, M = (np.unpackbits(z[k][i], axis=-1).astype(bool) for k in 'KM'); w = P.names.index(str(z['win'][i])); x = np.array(P.sv[w][:, z['y0'][i]:z['y0'][i] + 160, z['x0'][i]:z['x0'][i] + 160]); s = slice(q['off'][n], q['off'][n + 1]); ink, zero = (q[k][:, s].astype(float) / 64 for k in ('ink', 'zero')); assert ink.shape[1] == M.sum()
        for k, y in (('mem_matched', d.put(x, M, u8(ink))), ('mem_top', d.put(x, M, u8(zero + ftop * (ink - zero)))), ('mem_real', x)): V[k].append(c5.patch_at(y, K))
    sub = types.SimpleNamespace(sv=Tn.sv[part::parts], N=len(Tn.sv[part::parts])); Q = sum(V.values(), []) + ctl; D = np.concatenate([c5.nn_dist(Q[i:i + 40], sub, dev) for i in range(0, len(Q), 40)]); n = len(j); return dict(g=z['place'][j].astype(str), st=np.array(d.cg5.BINS)[z['bin'][j]], **{k: D[a * n:(a + 1) * n] for a, k in enumerate(V)}, mem_ctl=D[3 * n:])
def w_dcopy():
    L, J, _ = opened(); m, part = int(ARG[2]), int(ARG[3]); fp = f'{OUT}/LIST_e87{m}_{part}.npz'
    if os.path.exists(fp): return
    E = load(); P, _ = pack(E, J); Tn = E.d.cg5.Pack(E.d.PACK, m, 'train', verify=True); assert not set(Tn.names) & set(P.names); o = drows(E, P, np.load(J['items_d']), J['painter'][str(m)]['dfile'], m, L['strength'][f'{m} {SC39}']['f'][1], Tn, part, NP, DEV_D); np.savez(fp[:-4] + '.tmp.npz', **o); os.replace(fp[:-4] + '.tmp.npz', fp)
def read():
    L, J, me = opened(True); print('THE ONE LOOK' if not J.get('rehearsal') else 'REHEARSAL on a spent pack, not a result', '| gate, laws, inputs:', *me, flush=True); n = len(np.load(f"{J['pack']}/ITEMS_V2.npz")['items']); st = 128 * max(1, -(-n // 128 // 4)); jobs = [['rows', m, a, a + st] for a in range(0, n, st) for m in (0, 1)] + [['dcopy', m, p] for m in (0, 1) for p in range(NP)]; run = []; t0 = time.time()
    while jobs or run:
        while (nx := next((x for x in jobs if sum(y[0][0] == x[0] for y in run) < {'rows': 5, 'dcopy': 1}[x[0]]), None)): j = nx; jobs.remove(j); h = open(f'{OUT}/LIST_22d{"_".join(map(str, j))}.txt', 'w'); run.append((j, subprocess.Popen([sys.executable, '-B', os.path.abspath(__file__), j[0], OUT, *ARG[:2], *map(str, j[1:])], stdout=h, stderr=h, stdin=subprocess.DEVNULL)))
        for x in list(run):
            if x[1].poll() is not None: run.remove(x); print(f'{time.time() - t0:5.0f}s', *x[0], 'rc', x[1].returncode, flush=True); assert x[1].returncode == 0, 'A WORKER STOPPED; nothing has been printed from V2. Its text is in the sealed log'
        time.sleep(1)
    A, N = {}, {}; pick = lambda Z, t: cat(*[{k[2:]: q[k] for k in q.files if k[:2] == t} for q in Z])
    for m in (0, 1): z = [np.load(f'{OUT}/LIST_b7c{m}_{a:05d}.npz') for a in range(0, n, st)]; u = [q for q in z if 'a_st' in q.files]; N[m] = pick(z, 'x_'); A[m] = (pick(u, 'a_'), pick(u, 'b_')) if u else None; assert sorted(N[m]['i']) == list(range(n)) and (not u or sorted(A[m][1]['i']) == np.flatnonzero(~N[m]['dropped'][np.argsort(N[m]['i'])]).tolist())
    assert all(np.isfinite(R['rg']).all() for a in A.values() if a for R in a), 'a gating ring value is missing'
    E = load(); D = {}
    for m in (0, 1): z = [dict(np.load(f'{OUT}/LIST_e87{m}_{p}.npz')) for p in range(NP)]; D[m] = {k: np.min([q[k] for q in z], 0) if k[:4] == 'mem_' else z[0][k] for k in z[0]}                                          # nearest of all training windows = the smallest of the parts
    V = verdict(E, A, L, N, D); F = seal('V2', V, dict(gate_laws_inputs_md5=' '.join(me), letters=n)); print(json.dumps(F['flags'], indent=1), flush=True); after(E, A, N, L)
def after(E, A, N, L):
    """printed only after the flags: (38) 2 and (39) 1"""
    for m in (m for m in (0, 1) if A[m]):
        for sc in BAND:
            Ra, x = A[m][1], N[m]['scroll'] == sc; nx = max(x.sum(), 1); c, c0, cv = coverage(Ra, sc, BAND[sc], L['mix'][f'{m} {sc}']), coverage(N[m], sc, BAND[sc], L['mix'][f'{m} {sc}']), coverage(Ra, sc, BAND[sc])
            if 'p5' not in c[1] or 'p5' not in c0[1]: print(f'painter {m} {sc}: too few crops'); continue
            q, dr = c[1], N[m]['dropped'][x].sum() / nx; print(f"painter {m} {sc}, A3's training mix: painted P50 {q['p50']:.2f}, P90 {q['p90']:.2f} | real mean ink {MU[sc]}, old TOP bar {OLDTOP[sc]} | {q['n']} crops | redrawn {N[m]['redrawn'][x].sum() / nx:.3f}, dropped {dr:.3f}{' = COVERAGE CAVEAT (> 5 %)' if dr > .05 else ''} | FLOOR with the redraw rule P5 {q['p5']:.2f}, without it {c0[1]['p5']:.2f} ({'met' if c0[1]['ok']['floor'] else 'NOT met'}; bar {BAND[sc]['floor']}) | on V2's own mix, report-only: {cv[0]}, P5 {cv[1]['p5']:.2f}, P10 {cv[1]['p10']:.2f}, P90 {cv[1]['p90']:.2f}")
        f, dl, dd = shape(E, N[m], L['T'][str(m)]), shape(E, A[m][1], L['T'][str(m)]), delta(E, N[m], A[m][1], L['delta_max'])[1]; print(f"painter {m} PHerc0139: SHAPE on the first shift {f[0]} (offset {f[1].get('offset')}); on the delivered crops, report-only: {dl[0]} (offset {dl[1].get('offset')}); redraw Delta {dd.get('delta')}")
    if A[0]:                                                                                              # report-only: painter 0's delivered 0814 crops below x.50 (the part of its range added by (40) 6a)
        try: R = A[0][1]; j = R['scroll'] == SC14; w = np.flatnonzero(j & (R['f'] < .5)); a = astar(E, {k: v[w] for k, v in R.items()}, 'all', ASTAR['0', 'all']); x = a[1]['rel']['X']; print(f"REPORT-ONLY, painter 0 {SC14}: factor below x.50 in {len(w) / max(j.sum(), 1):.3f} of {j.sum()} crops; A* on those crops alone, against the same letters' real crops (caveat of (26): a crop painted at another strength than its letter can be told apart by strength alone): {a[0]} at margin {a[1]['margin']}, AUC {x[0]:.3f}, untouched base {x[1]:.3f}, difference {x[2]:+.3f}, upper bound {x[3]:+.3f}, {a[1]['letters']} letters in {a[1]['places']} places; its power controls: " + ', '.join(f"{v} AUC {np.round(np.array(a[1]['controls'][v][:3], float), 3).tolist()} (bar > {E.d.det.BAR[v]}), upper bound {a[1]['rel'][v][3]:+.3f}" for v in ('paste', 'ptaper')) + " | strength-mismatched by design; low power; cannot veto or rescue")
        except Exception as e: print('REPORT-ONLY, painter 0 below x.50: not readable,', type(e).__name__, e)
    for m in (m for m in (0, 1) if A[m]): q = delta(E, N[m], A[m][1], L['delta_max'], SC14)[1]; print(f"REPORT-ONLY, painter {m} {SC14}: redraw Delta {q.get('delta')} layers (first shift {q.get('first')}, delivered {q.get('delivered')}, {q['places']} places with mid + strong letters)")        # (40) 2
    for t in L.get('prints', []): print(t)
    for t in L['tags']: print('TAG:', t)
    for t in L['redraw']['tags']: print('TAG:', t)
    print(TAG)
def spent(E):
    """the w sweep's own letters and saved deltas (own and inner windows, spent): w 1 of model 0, w 2.5 of model 1"""
    t = open(f'{H}/deltaw.py').read(); assert hashlib.md5(t.encode()).hexdigest().startswith('74641522'); a = '    # ------------------------------------------------------------ run\n'; t = t[:t.index(a)] + '    return locals()\n'; w = types.ModuleType('dw'); w.__file__ = f'{H}/deltaw.py'; argv = sys.argv; sys.argv = [w.__file__, E.dial.RUN, E.dial.D5D, '--report', 'inner']
    try: exec(compile(t, w.__file__, 'exec'), w.__dict__); L = w.main()
    finally: sys.argv = argv
    o = {}
    for m, nm in ((0, 'w 1'), (1, 'w 2.5')):
        o[m] = []
        for part in ('train', 'inner'):
            I = L['letters'](m, part); L['paint'](I, nm); o[m] += [dict(st=q['st'], g=f"{part}_{q['g']}", scroll=L['SCROLL'][q['d']['win']], K=q['K'], M=q['M'], T=q['T'], d=q['d'], b=q['b'], D=q['ink'][nm].astype(float) - q['zero']['final']) for q in I]
    return o
def test():
    """Made-up painters whose answers are known, on spent letters. The letters of both models stand for one read set painted by both painters"""
    E = load(); d = E.d; Q = spent(E); Q = Q[0] + Q[1]; Q = [q for q in Q if q['scroll'] in (SC39, SC14)]; n = int(ARG[0]) if ARG else len(Q); Q = [Q[i] for i in np.random.default_rng(0).permutation(len(Q))[:n]]; print(n, 'spent letters,', len({q['g'] for q in Q}), 'places', flush=True)
    ref = E.sp.REF / float(E.unit(E.sp.REF)); sf = lambda q: q['K'][q['M']].astype(float); dep = {f'{m} {s}': dict(c=0., a=a) for m, a in ((0, 2.), (1, 3.75)) for s in (SC39, SC14)}; st = {f'{m} {s}': dict(lo=lo, hi=5., f=[.05, 50.]) for m in (0, 1) for s, lo in ((SC39, .27), (SC14, .22))}; L = dict(depth=dep, strength=st, seed=1612, floor={s: b['floor'] for s, b in BAND.items()}, redraw=dict(tries=50, tags=[]), T={'0': 3.25, '1': 3.5}, delta_max=1.5, mix={f'{m} {s}': [.4, .4, .2] for m in (0, 1) for s in BAND}, tags=[]); lawcheck(L)
    def made(kind):
        o = []
        for i, q in enumerate(Q):
            r = np.random.default_rng([77, i]); K = sf(q); p = {'ideal': ref, 'noink': ref * 0, 'faintonly': ref * .003, 'deep': E.dial.mv(ref, 6), 'shallow': E.dial.mv(ref, -5)}.get(kind, ref); D = p[:, None] * K[None]
            if kind == 'ringleak': D = D + 4 * r.standard_normal(D.shape) * (1 - K)
            if kind == 'paste': D = q['d']['x'][:, q['M']].astype(float) - q['b']['x'][:, q['M']]
            o.append(dict(q, D=D))
        return o
    r = np.random.default_rng(5); z = lambda a, b, c: dict(g=np.repeat(np.arange(40).astype(str), 3), st=np.tile(['faint', 'mid', 'strong'], 40), mem_real=r.normal(1., .05, 120), mem_matched=r.normal(a, .05, 120), mem_top=r.normal(b, .05, 120), mem_ctl=r.normal(c, .02, 10)); c4 = [copying(E, z(*q))[0] for q in ((1.02, 1.02, .3), (.6, 1.02, .3), (1.02, .6, .3), (1.02, 1.02, 1.))]; assert c4 == ['PASS', 'FAIL', 'FAIL', 'UNINFORMATIVE'], c4; x = z(1., 1., .3); x['mem_top'] = np.where(np.arange(120) % 2, .80, 1.2); print('copying: 4 made-up cases OK; a very wide one reads', copying(E, x)[0], flush=True)
    W = {}; want = {'ideal': {'SHAPE 0139, first shift': 'PASS', 'COVERAGE 0139': 'PASS', 'COVERAGE 0814': 'PASS', 'ring matched': 'PASS', 'ring randomized': 'PASS', 'A* pooled all': 'PASS'}, 'noink': {'letters kept': 'FAIL'}, 'faintonly': {'letters kept': 'FAIL'}, 'deep': {'SHAPE 0139, first shift': 'FAIL'}, 'shallow': {'SHAPE 0139, first shift': 'FAIL'}, 'ringleak': {'ring matched': 'FAIL', 'ring randomized': 'FAIL'}, 'paste': {'A* pooled all': 'FAIL'}, 'narrow': {'COVERAGE 0139': 'FAIL', 'COVERAGE 0814': 'FAIL'}}
    for kind, w in want.items():
        t = time.time(); X = made(kind); l = json.loads(json.dumps(L))
        if kind == 'narrow': [v.update(lo=.999, hi=1.001) for v in l['strength'].values()]
        Z = {m: rows(E, lambda a, b: X[a:b], 0, n, m, l, quant(l, m, [q['scroll'] for q in X])) for m in (0, 1)}; V = verdict(E, {m: None if z[0][0] is None else z[0] for m, z in Z.items()}, l, {m: z[1] for m, z in Z.items()}); W[kind] = {m: {k: x[0] for k, x in v.items()} for m, v in V.items()}; bad = [(m, k) for m in (0, 1) for k, f in w.items() if W[kind][m].get(k) != f]; seal(f'TEST_{kind}', V, {}); print(f'{kind:9s} {time.time() - t:4.0f}s', 'AS EXPECTED' if not bad else f'NOT AS EXPECTED {bad}', '|', W[kind], flush=True)
    json.dump(W, open(f'{OUT}/TEST.json', 'w'), indent=1); print('gate', m5(os.path.abspath(__file__)))
if __name__ == '__main__': assert MODE != 'test' or not os.path.exists(OUT), 'OUT exists'; os.makedirs(OUT, exist_ok=True); dict(test=test, read=read, rows=w_rows, dcopy=w_dcopy)[MODE]()
