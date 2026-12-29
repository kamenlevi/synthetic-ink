"""PLAN 1, GATE PART A (code/proxy4/next/GATE_XS.md; the judge (53)): does a letter of PHerc0814, painted on PHerc0139 papyrus, pass V2's flags? Bars, laws, crops and flag code are gate_v2r.py's (f71e3fee), imported, not rewritten. New here: which crops, which real letters they are compared with, and controls per flag on these very places. Version 2 (the checker, 11:57): painter 1's own A* cell, and three report-only controls.

       gate_xs.py test OUT [N]                    made-up ink with known answers on these items; no painted file is opened
       gate_xs.py calib OUT [LOOKS]               the controls: share of made-up looks in which good / bad ink passes each flag -> CALIB_XS.json; no painted file is opened. Saves its work in OUT/pieces: after a stop, the same command goes on where it was
       gate_xs.py read OUT LAWS.json INPUTS.json  the one look at the painted crops; needs the checker's line 'XS LOOK OK: gate <md5> + LAWS <md5> + INPUTS <md5>' and writes INPUTS' 'once' file
Units: host places (surface components of the spot that is painted on). One host place is always left out, and redrawn, whole.
Resolvable = made-up good ink passes in >= 80 % of looks AND every made-up bad ink passes in <= 20 %. Anything else reads NOT RESOLVABLE and the painted value of that flag is not computed."""
import os; os.environ.setdefault('OMP_NUM_THREADS', '2'); os.environ.setdefault('VECLIB_MAXIMUM_THREADS', '2')
import sys, json, re, time, types, zipfile; import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); MODE, OUT, ARG = sys.argv[1], sys.argv[2], sys.argv[3:]; assert MODE in ('count', 'test', 'calib', 'read'); sys.path.insert(0, HERE); V2F = f'{HERE}/gate_v2r.py'
_a = sys.argv; sys.argv = [V2F, 'test', OUT]; G = types.ModuleType('gate_v2r'); G.__file__ = V2F; exec(compile(open(V2F).read(), V2F, 'exec'), G.__dict__); sys.argv = _a; assert G.m5(V2F) == 'f71e3fee21ab79f08a7553374e6677e1', 'not the gate V2 was read with'
import a3data as A, items3; cg5 = items3.cg5; SC39, SC14, m5 = G.SC39, G.SC14, G.m5; GR = f'{A.GROUND}/full255'; LAWS, LAWS5 = f'{G.N9}/LAWS_V2d.json', 'fe30d6a4ce5b68ffb905a63b9f6b32ef'
ITEMS = dict(zip(A.CELLS, ('dea44a676ec185a32a084c3e6a4a12fd', '0ba304fc326be85cbde6624a0d8836ba', '15f6723e935fd88PLACE_Aa38ba38e2f7bad', '06bbe18376abc39b6e77500d1049da46'))); SPLIT5 = '9a50c243ad3e181ed336c78768dbcb63'
MIX, CAP, SEED = (.45, .35, .20), (18, 14, 8), 20261220                                           # class shares planned for 0211; at most 18 / 14 / 8 letters per host place: some places hold 200 crops, V2's held ~24
GOOD, BAD, NR = .80, .20, 'NOT RESOLVABLE'; ASTAR = [('0', 'all'), ('0', 'ms'), ('pooled', 'all')]        # V2's own gating cells and margins: they decide the joint outcome
ALONE = ('1', 'all'); MARGIN = {k: G.ASTAR[k] for k in ASTAR} | {ALONE: G.ASTAR['pooled', 'all']}              # painter 1 alone: V2's pooled margin .077, the only A* bar its crops took part in, taken over unchanged; decides only whether painter 1 may go on alone
SUBTLE = 2.                                                                                          # sd in grey levels of the subtler fault, half of the 'edge' fault; fixed before any number
nmA = lambda m, b: f'A*, {"both painters" if m == "pooled" else "painter " + m}, {"all letters" if b == "all" else "mid + strong"}'; RO = 'REPORT-ONLY '; CV = 'coverage with V2 training shares, '
CELLS = {0: ('1A', '1B'), 1: ('0A', '0B')}                                                           # painter m learned from fold m and is judged on the other fold only
OUTCOME = dict(a='PART A PASSES: Part B decides between PASS and CROSS-SCROLL PASS ON PUBLIC PAPYRUS; REALISM ON 0211 NOT RESOLVABLE', n='CROSS-SCROLL REALISM NOT RESOLVABLE', f='FAIL'); OUTCOME1 = dict(a='PAINTER 1 ALONE: PART A PASSED', n='PAINTER 1 ALONE: NOT RESOLVABLE', f='PAINTER 1 ALONE: FAILED')
# ---------------------------------------------------------------- which crops, and the real letters they are compared with
class Ground:
    def __init__(s):
        assert m5(f'{GR}/SPLIT3.json') == SPLIT5; s.SP = json.load(open(f'{GR}/SPLIT3.json')); s.P = {f: cg5.Pack(f'{GR}/pack', f, 'train') for f in (0, 1)}; s.c = {}
    def cell(s, c):
        """-> items of 0814 letters on 0139 papyrus: all (index in the painted list) and the capped set the flags read"""
        if c in s.c: return s.c[c]
        f = int(c[0]); P = s.P[f]; fp = f'{GR}/v5-plain/ITEMS3_{c}.npz'; assert m5(fp) == ITEMS[c], 'not the painted list'; I = np.load(fp)['items']; sc = np.array([w['sample'] for w in P.w]); u = np.array([f'{f}_{x}' for x in P.unit]); tr = np.isin(P.names, s.SP['cells'][c]['train'])
        al = np.flatnonzero((sc[I[:, 3]] == SC14) & (sc[I[:, 6]] == SC39)); assert tr[I[al][:, [3, 6]]].all(); cnt = {}; rf = {}; cap = []; ref = {}
        for j in range(len(P.comps)):
            w = int(P.comps[j, 0])
            if sc[w] == SC39 and tr[w]: rf.setdefault((u[w], cg5.BINS.index(str(P.st[j]))), []).append((j, int((P.lab[w] == P.comps[j, 1]).sum())))
        for i in np.random.default_rng([SEED, A.CELLS.index(c)]).permutation(al):                                           # seeded order, positions only
            k = (u[I[i, 6]], int(I[i, 0]))
            if cnt.get(k, 0) < CAP[k[1]]: cnt[k] = cnt.get(k, 0) + 1; cap.append(int(i))
        use = {}
        for i in sorted(cap):
            k = (u[I[i, 6]], int(I[i, 0])); L = sorted(rf.get(k, []), key=lambda x: abs(np.log(x[1] / I[i, 9])))[:5]                   # a real 0139 letter of the same place and class, near in size; the least used of the five nearest
            if L: j = min(L, key=lambda x: use.get(x[0], 0))[0]; use[j] = use.get(j, 0) + 1; ref[i] = j
        s.c[c] = types.SimpleNamespace(c=c, f=f, m=1 - f, I=I, u=u, all=al, cap=np.array(sorted(cap)), ref=ref, tr=tr); return s.c[c]
    def crop(s, f, w, y, x): P = s.P[f]; sl = (slice(y, y + 160), slice(x, x + 160)); return dict(x=np.array(P.sv[w][(slice(None),) + sl]), T=cg5.clean_t(P.t[w][sl]), pap=P.pap[w][sl], win=P.names[w])
    def letter(s, C, i, D=None):
        """one item as gate_v2r's rows() wants it: b = the 0139 spot, d = the 0814 letter in its own place (source of the paste controls)"""
        r = C.I[i]; K, M, T = items3.outline(s.P[C.f], r); assert K.sum() == r[9] and M.sum() == r[10]; return dict(st=cg5.BINS[r[0]], g=C.u[r[6]], scroll=SC14, K=K, M=M, T=T, D=D, i=int(i), c=C.c, d=s.crop(C.f, *r[3:6]), b=s.crop(C.f, *r[6:9]))
    def real(s, E, C, js):
        """17 statistics of real 0139 letters, each with its own outline and halo -> {comp: row}"""
        o = {}; P = s.P[C.f]
        for j in sorted(set(js)):
            q = next((q for q in (P.pos(np.random.default_rng([SEED, j, t]), comp=j, r=cg5.R_APPLY, mode='own') for t in range(5)) if q), None)
            if q is None: continue
            x = s.crop(C.f, int(P.comps[j, 0]), q['y0'], q['x0']); R, _ = E.d.measure([dict(st=str(P.st[j]), g='x', K=q['K'], M=q['M'], T=np.where(q['M'], x['T'], 0), d=x, b=x)]); o[j] = R['sc'][0, E.d.vi['real']]
        return o
def painted(g, m, J=None):
    """the capped items of painter m, both cells; with J (read only) also their painted deltas"""
    Q = []; z = {}
    for c in CELLS[m]:
        C = g.cell(c)
        for i in C.cap:
            D = None
            if J:
                a = i // 128 * 128; fp = f"{J['cells'][c]}/D_A3_{c}_{a:05d}.npz"
                if z.get('p') != fp: n = np.load(fp); assert int(n['first']) == a and str(n['tag']) == f'A3_{c}'; z = dict(p=fp, d=n['d'], o=n['off'])
                D = z['d'][:, z['o'][i - a]:z['o'][i - a + 1]].astype(np.float64) / 128
            Q.append(g.letter(C, i, D))
    return Q
REALS = {}
def swap(E, g, m, R, Q, a0=0):
    """the 'real' column becomes the matched 0139 letter; the 0814 letter's own row is kept aside, report-only. ref = there is one"""
    for c in CELLS[m]:
        C = g.cell(c); o = REALS.setdefault(c, {}); new = [j for j in C.ref.values() if j not in o]; o.update(g.real(E, C, [j for j in new if j in {C.ref.get(q['i']) for q in Q if q['c'] == c}]))
    vi = E.d.vi['real']; R['sc14'] = R['sc'][:, vi].copy(); ok = np.zeros(len(R['i']), bool)
    for n, i in enumerate(R['i']):
        q = Q[i - a0]; v = REALS[q['c']].get(g.cell(q['c']).ref.get(q['i']))
        if v is not None: R['sc'][n, vi] = v; ok[n] = True
    R['ref'] = ok; return R
def table(E, g, m, Q, L, size=64):
    n = len(Q); u = G.quant(L, m, [q['scroll'] for q in Q]); O, N = G.rows(E, lambda a, b: Q[a:b], 0, n, m, L, u, size); return [None if o is None else swap(E, g, m, o, Q) for o in O], N
def strengths(E, Q, m, L):
    """coverage only: strength of every delivered crop, as rows() draws it, without making the crop"""
    u = G.quant(L, m, [q['scroll'] for q in Q]); o = []
    for a, q in enumerate(Q): t = np.array([E.unit(E.dial.mv(q['D'][:, q['K'][q['M']]].mean(1), k)) for k in range(-9, 10)]); _, _, k, f, _ = E.U.place(L, m, q['scroll'], t, E.U.first(L, m, q['scroll'], q['g']), u[a], [L['seed'], m, a]); o.append((np.nan if k is None else f * t[k + 9], k is None))
    o = np.array(o, float); return dict(s=o[:, 0], drop=o[:, 1] > 0, st=np.array([q['st'] for q in Q]), g=np.array([q['g'] for q in Q]), scroll=np.array([q['scroll'] for q in Q]))
# ---------------------------------------------------------------- flags
take = lambda R, j: {k: v[j] for k, v in R.items()}
def rel(E, R, b, v):
    """V2's number: |AUC - .5| of v against real minus that of the untouched spot against real, and its one-sided 95 % upper bound over places"""
    R = take(R, np.flatnonzero(R['ref'])); j = G.sel(R, b); s, g = R['sc'][j], R['g'][j]; c = lambda x: s[:, E.d.vi[x]]; return E.rel(E.fit(c(v), c('real'), g), E.fit(c('base'), c('real'), g), g) + (len(j), len(set(g)))
def cover(S, mix=MIX): k = ~S['drop']; n = len(k); f, v = G.coverage(take(S, np.flatnonzero(k)), SC14, G.BAND[SC14], mix); return 'PASS' if f == 'PASS' and (~k).sum() <= G.DROP * n else 'FAIL', dict(v, dropped=int((~k).sum()), letters=n)
def lk(R, g, r):
    """one made-up look: host places drawn with replacement; a place drawn twice keeps one name, so it is always left out whole"""
    u = np.unique(g); return np.concatenate([np.flatnonzero(g == q) for q in r.choice(u, len(u))])
def flags(E, A_, S, cal, L):
    """A_ = {painter: (matched, delivered)}, S = {painter: strengths}. Only resolvable flags are computed"""
    o = {'integrity': ('PASS', 'asserted on every crop')}; t = lambda k, f: (f() if cal[k]['resolvable'] else (NR, {}))
    for m in (0, 1): o[f'ring, painter {m}'] = t(f'ring, painter {m}', lambda: (lambda x: ('PASS' if x[0][0] == x[1][0] == 'PASS' else 'FAIL', dict(matched=x[0][1], delivered=x[1][1])))([G.ring(E, R) for R in A_[m]])); o[f'coverage, painter {m}'] = t(f'coverage, painter {m}', lambda: cover(S[m]))
    for m, b in ASTAR + [ALONE]: k = nmA(m, b); o[k] = t(k, lambda: (lambda x: ('PASS' if x[3] <= MARGIN[m, b] else 'FAIL', dict(rel=x, margin=MARGIN[m, b])))(rel(E, G.cat(A_[0][0], A_[1][0]) if m == 'pooled' else A_[int(m)][0], b, 'X')))
    o["depth against the letter's scroll (0814)"] = (NR, dict(why='DEPTH14_CALIB f54cda3b: no painter, good or bad, can be told apart against 0814 own profile'))
    for m in (0, 1): k = f'{CV}painter {m}'; o[RO + k] = t(k, lambda: cover(S[m], L['mix'][f'{m} {SC14}']))
    return o
def outcome(o):
    """the joint Part A outcome, as filed: painter 1's own A* cell and everything report-only are left out"""
    o = {k: v[0] for k, v in o.items() if not k.startswith(RO) and k != nmA(*ALONE)}; core = [v for k, v in o.items() if not k.startswith('depth')]; return OUTCOME['f'] if 'FAIL' in o.values() else OUTCOME['n'] if NR in core else OUTCOME['a']
def outcome1(o): v = [o[k][0] for k in ('integrity', 'ring, painter 1', 'coverage, painter 1', nmA(*ALONE))]; return OUTCOME1['f'] if 'FAIL' in v else OUTCOME1['a'] if v == ['PASS'] * 4 else OUTCOME1['n']
# ---------------------------------------------------------------- made-up ink on these items
def made(E, Q, kind):
    """good, edge, too faint = 0139's average ink profile. subtle = good plus white noise of SUBTLE grey levels in the whole halo. own 0814 = 0814's average profile from the same opened rows by the same rule (REF51 3a93c780), in grey levels divided by the SAME number as 0139's: in V2's strength unit it is about 0, so it has no unit of its own"""
    ref = (E.dial.refof(E.sp, SC14).mean(0) if kind == 'own 0814' else E.sp.REF) / float(E.unit(E.sp.REF)); o = []
    for n, q in enumerate(Q):
        r = np.random.default_rng([77, n]); K = q['K'][q['M']].astype(float); D = ref[:, None] * K[None] * (.003 if kind == 'too faint' else 1.)
        if kind == 'edge': D = D + 4 * r.standard_normal(D.shape) * (1 - K)
        if kind == 'subtle': D = D + SUBTLE * r.standard_normal(D.shape)
        o.append(dict(q, D=D))
    return o
def matched(E, g, m, Q, L, a0, a1):
    """report-only inks: the place's first shift from the filed depth law, factor 1, no strength law (on 0814's own profile it would refuse every letter of painter 1 and redraw the depth of painter 0's) -> the matched rows, as rows() makes them"""
    q = Q[a0:a1]; ks = [E.U.first(L, m, SC14, x['g']) for x in q]; R = G.crops(E, q, ks, [1.] * len(q)); R.update(k=np.array(ks), f=np.ones(len(q)), scroll=np.array([SC14] * len(q)), s=E.unit(R['dp']), m=np.full(len(q), m), i=np.arange(a0, a1)); return swap(E, g, m, R, q, a0)
def laws(E): assert m5(LAWS) == LAWS5; L = json.load(open(LAWS)); G.lawcheck(L); return L
def narrow(L): L = json.loads(json.dumps(L)); [v.update(lo=.999, hi=1.001) for v in L['strength'].values()]; return L
def sub(Q, n): return Q if n is None else [Q[i] for i in sorted(np.random.default_rng(3).permutation(len(Q))[:n])]
def count():
    g = Ground(); o = {}
    for c in A.CELLS:
        C = g.cell(c); b = lambda j: np.bincount(C.I[j, 0], minlength=3).tolist(); r = np.array(sorted(C.ref)); pl = lambda j: len(set(C.u[C.I[j, 6]])); o[c] = dict(painter=C.m, crops=len(C.all), classes=b(C.all), host_places=pl(C.all), letter_places=len(set(C.u[C.I[C.all, 3]])), different_letters=len(set(C.I[C.all, 2])), read=len(C.cap), read_classes=b(C.cap), with_real_0139_letter=len(r), with_classes=b(r), with_places=pl(r), real_letters_used=len(set(C.ref.values())), mid_strong_places=pl(r[C.I[r, 0] > 0]))
    json.dump(o, open(f'{OUT}/COUNT_XS.json', 'w'), indent=1); [print(c, json.dumps(v)) for c, v in o.items()]
class Pieces:
    """finished work of calib on disk; a piece of another gate, law set, letter set or number of looks is refused, never overwritten"""
    def __init__(s, tag): s.d = f'{OUT}/pieces'; s.tag = tag; s.old = s.new = 0; os.makedirs(s.d, exist_ok=True)
    def get(s, name, make):
        p = f'{s.d}/{name}.json'
        if os.path.exists(p): j = json.load(open(p)); assert j['tag'] == s.tag, f'{p} belongs to other code or settings: use a new OUT'; s.old += 1; return dearr(j['v'])
        v = make(); s.new += 1; t = f'{p}.part'; json.dump(dict(tag=s.tag, v=arr(v)), open(t, 'w')); os.replace(t, p); return v
def arr(v): return {k: arr(x) for k, x in v.items()} if isinstance(v, dict) else [arr(x) for x in v] if isinstance(v, (list, tuple)) else dict(_a=v.tolist(), _t=v.dtype.str, _s=v.shape) if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else v
def dearr(v): return (np.array(v['_a'], dtype=v['_t']).reshape(v['_s']) if '_a' in v else {k: dearr(x) for k, x in v.items()}) if isinstance(v, dict) else [dearr(x) for x in v] if isinstance(v, list) else v
def calib(looks, n=None, size=64):
    E = G.load(); g = Ground(); L = laws(E); t0 = time.time(); T, S, NS = {}, {}, {}; res = {}; pc = Pieces([m5(os.path.abspath(__file__)), LAWS5, looks, n])
    for m in (0, 1):
        Q = sub(painted(g, m), n); NS[m] = len(Q); u = G.quant(L, m, [q['scroll'] for q in Q])
        for k in ('good', 'edge', 'subtle', 'own 0814'):
            t = time.time(); I = made(E, Q, k); old = pc.old
            def two(a): O, _ = G.rows(E, lambda x, y: I[x:y], a, min(a + size, len(I)), m, L, u, size); return [None if o is None else swap(E, g, m, o, I) for o in O]
            P = [pc.get(f'rows_{m}_{k.replace(" ", "_")}_{a:04d}', (lambda: two(a)) if k in ('good', 'edge') else (lambda: [matched(E, g, m, I, L, a, min(a + size, len(I)))])) for a in range(0, len(I), size)]; T[m, k] = [G.cat(*[p[z] for p in P if p[z] is not None]) for z in range(len(P[0]))]; print(f'painter {m} {k}: {len(Q)} letters, {time.time() - t:.0f} s, {pc.old - old} of {len(P)} pieces were there', flush=True)
        S[m, 'good'] = strengths(E, made(E, Q, 'good'), m, L); S[m, 'too faint'] = strengths(E, made(E, Q, 'too faint'), m, L); S[m, 'one strength'] = strengths(E, made(E, Q, 'good'), m, narrow(L)); S[m, 'own 0814'] = strengths(E, made(E, Q, 'own 0814'), m, L)
    def share(nm, f, kinds, extra=()):
        """f(kind, rng) -> passes? in one look. The first of kinds is the good ink, the rest are bad; extra = report-only, decides nothing"""
        t = time.time(); p = {k: pc.get(re.sub(r'[^a-z0-9]+', '_', f'share {nm} {k}'.lower()), lambda: float(np.mean([f(k, np.random.default_rng([11, i])) for i in range(looks)]))) for k in (*kinds, *extra)}; x = {k: p.pop(k) for k in extra}; ok = p[kinds[0]] >= GOOD and all(p[k] <= BAD for k in kinds[1:]); res[nm] = dict(passes=p, report_only=x, resolvable=bool(ok), looks=looks); print(f"{nm}: {p} -> {'resolvable' if ok else NR}{' | report-only ' + str(x) if x else ''} ({time.time() - t:.0f} s)", flush=True); return p, x
    def own(nm, like, v, why=''): print(f"   REPORT-ONLY, 0814's own average ink profile: passes {nm} in {v:.0%} of looks, 0139-like ink in {like:.0%}" + ((f': the flag reacts to the cross-scroll step itself{why}' if v < GOOD else ': no reaction to the cross-scroll step seen') if like >= GOOD else ': no comparison, 0139-like ink fails too'), flush=True)
    one = lambda R, r: G.ring(E, take(R, lk(R, R['g'], np.random.default_rng(r.integers(1 << 30)))))[0] == 'PASS'
    for m in (0, 1):
        nm = f'ring, painter {m}'; _, x = share(nm, lambda k, r: one(T[m, k.split(',')[0]][0], r) if 'matched' in k else all(one(R, r) for R in T[m, k]), ['good', 'edge'], ['good, matched', 'subtle, matched', 'own 0814, matched']); own(nm + ' (matched crops)', x['good, matched'], x['own 0814, matched'])
        for nm, mix in ((f'coverage, painter {m}', MIX), (f'{CV}painter {m}', L['mix'][f'{m} {SC14}'])): p, x = share(nm, lambda k, r: cover(take(S[m, k], lk(None, S[m, k]['g'], r)), mix)[0] == 'PASS', ['good', 'too faint', 'one strength'], ['own 0814']); own(nm, p['good'], x['own 0814'], f" (expected: V2's strength unit is 0139's profile, on which 0814's average is about 0; the law leaves out {S[m, 'own 0814']['drop'].mean():.0%} of these letters)")
    for m, b in ASTAR + [ALONE]:
        pick = lambda k: (lambda R: take(R, np.flatnonzero(R['ref'])))(G.cat(T[0, k][0], T[1, k][0]) if m == 'pooled' else T[int(m), k][0]); RR = {k: pick(k) for k in ('good', 'subtle', 'own 0814')}; R = RR['good']; nm = nmA(m, b); mg = MARGIN[m, b]
        p, w = share(nm, lambda k, r: (lambda R: rel(E, take(R, lk(R, R['g'], r)), b, k if k in ('paste', 'ptaper') else 'X')[3] <= mg)(RR.get(k, R)), ['good', 'paste', 'ptaper'], ['subtle', 'own 0814']); x = rel(E, R, b, 'X'); R4 = dict(R, sc=R['sc'].copy()); R4['sc'][:, E.d.vi['real']] = R['sc14']; y = rel(E, R4, b, 'X')
        res[nm].update(margin=mg, good_once=x[3], base_auc_vs_0139=x[1], base_auc_vs_0814=y[1], letters=x[4], places=x[5]); print(f'   untouched 0139 spot against real letters: AUC {x[1]:.3f} with 0139 letters, {y[1]:.3f} with 0814 letters; good ink read once: upper bound {x[3]:+.3f} (margin {mg}), {x[4]} letters, {x[5]} places', flush=True)
        q = RR['subtle']; sz = {z: float(np.median(q['sc'][:, E.d.vi['X'], E.d.ix[z]] / (q['sc'][:, E.d.vi['base'], E.d.ix[z]] + 1e-6))) for z in ('sd', 'band0.5-1')}; res[nm]['subtle_size'] = sz; print(f"   REPORT-ONLY, subtler fault (noise of sd {SUBTLE} grey levels in the halo; median spread x{sz['sd']:.3f}, finest texture x{sz['band0.5-1']:.2f} of the bare spot's): {'caught' if w['subtle'] <= BAD else 'NOT reliably caught'} by this cell, passes {w['subtle']:.0%}", flush=True); own(nm, p['good'], w['own 0814'])
    json.dump(dict(flags=res, letters=NS, quick=n is not None or looks < 100, code=m5(os.path.abspath(__file__)), v2=m5(V2F), laws=LAWS5, sec_this_run=time.time() - t0, pieces=dict(found=pc.old, made=pc.new)), open(f'{OUT}/CALIB_XS.json', 'x'), indent=1); return pc
def seal(o, res, extra):
    cl = lambda v: {str(k): cl(x) for k, x in v.items()} if isinstance(v, dict) else [cl(x) for x in v] if isinstance(v, (list, tuple)) else v.item() if isinstance(v, np.generic) else v; p = f'{OUT}/LIST_808.zip'
    with zipfile.ZipFile(p, 'x') as z: z.writestr('values.json', json.dumps(cl(o), indent=1))
    json.dump(dict(flags={k: v[0] for k, v in o.items()}, outcome=res[0], outcome_painter_1_alone=res[1], sealed_values_md5=m5(p), **extra), open(f'{OUT}/XS_FLAGS.json', 'x'), indent=1)
TAGS = ["Part A uses windows that are another cell's test windows in A; nothing trains on them here and no A result is used (the judge (46))", 'painted 0814 letters on 0139 papyrus only; nothing here counts for 0211 (the judge (44) 6)', "painted 0814 depth not certified; letter-scroll laws used (the judge (48), (53)c)", "painter 1's letters come from only 10 places; the ranges redraw spots, not these places, so they are too narrow by an unknown amount"]
def opened():
    lp, ip = ARG[:2]; L, J = json.load(open(lp)), json.load(open(ip)); me = [m5(os.path.abspath(__file__)), m5(lp), m5(ip)]; assert me[1] == LAWS5; G.lawcheck(L)
    pat = re.compile(r'^\d\d:\d\d \[the judge\] -> [^:]*: the checker \(routine verifier\): XS LOOK OK: gate ' + me[0] + r' \+ LAWS ' + me[1] + r' \+ INPUTS ' + me[2] + r'(?![0-9a-f])'); assert any(pat.match(l) for l in open(G.EX, errors='replace')), 'REFUSED: no XS LOOK OK line of the checker for this gate, these laws and these inputs'
    for p, h in J['files'].items(): assert m5(p) == h, f'REFUSED: {p} changed'
    cal = json.load(open(J['calib'])); assert J['calib'] in J['files'] and cal['code'] == me[0] and cal['laws'] == me[1] and not cal['quick'], 'REFUSED: controls of another gate, or a short test run'
    for c in A.CELLS:
        m = 1 - int(c[0]); d = J['cells'][c]; p = f'{d}/PAINT_A3_{c}.json'; a = json.load(open(p)); assert p in J['files'] and a['complete'] and not a['dry'] and (a['tag'], a['model'], a['w'], a['ckpt_md5'], a['items_md5']) == (f'A3_{c}', m, G.BASE[m], G.CKPT[m], ITEMS[c]) and all(J['files'][f'{d}/{n}'] == h for n, h in a['files'].items()), f'REFUSED: {c} is not the filed painting'
    h = os.open(J['once'], os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(h, f'{" ".join(me)} {time.strftime("%F %T")}\n'.encode()); os.close(h); return L, J, me, cal['flags']
def read():
    L, J, me, cal = opened(); print('PART A, THE ONE LOOK | gate, laws, inputs:', *me, flush=True); E = G.load(); g = Ground(); A_, S, N = {}, {}, {}
    for m in (0, 1): Q = painted(g, m, J); A_[m], N[m] = table(E, g, m, Q, L); S[m] = strengths(E, Q, m, L); assert all(a is not None for a in A_[m]), 'nothing could be painted'
    o = flags(E, A_, S, cal, L); res = (outcome(o), outcome1(o)); o['REPORT-ONLY depth against 0139'] = ('REPORT-ONLY', {f'painter {m}': G.shape(E, dict(N[m], scroll=np.full(len(N[m]['i']), SC39)), L['T'][str(m)]) for m in (0, 1)}); seal(o, res, dict(gate_laws_inputs_md5=' '.join(me))); [print(f'{k}: {v[0]}') for k, v in o.items()]; print('PART A:', res[0]); print(res[1])
    for m, v in o['REPORT-ONLY depth against 0139'][1].items(): print(f"REPORT-ONLY, depth against the papyrus's scroll (0139), {m}: offset and 95 % range {v[1].get('offset')} layers, limit {v[1].get('T')}, {v[1].get('components')} host places with mid + strong letters")
    [print('TAG:', t) for t in TAGS + L['tags']]
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if MODE == 'count': count()
    elif MODE == 'calib': calib(int(ARG[0]) if ARG else 100)
    elif MODE == 'read': read()
    else: import test_gate_xs; test_gate_xs.run(sys.modules['__main__'], int(ARG[0]) if ARG else 120)
