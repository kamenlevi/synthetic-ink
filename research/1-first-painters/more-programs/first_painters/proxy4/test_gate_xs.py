""""""
import json, os, subprocess, sys, time, numpy as np
def run(X, n):
    k = [0]
    def ok(t, x): k[0] += 1; print(f'{k[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
    real_load = np.load
    def guarded(p, *a, **q): assert 'a3_deltas' not in str(p) and 'a3main' not in str(p) and 'cgen51_pack' not in str(p), f'a painted or V2 file was opened: {p}'; return real_load(p, *a, **q)
    np.load = guarded; G, E, g = X.G, X.G.load(), X.Ground(); L = X.laws(E); C = {c: g.cell(c) for c in X.A.CELLS}; ok('4,974 letters of 0814 on 0139 papyrus: 554 / 181 / 1,782 / 2,457', [len(C[c].all) for c in C] == [554, 181, 1782, 2457]); ok('each painter only on the fold it never learned from', all(C[c].m == 1 - int(c[0]) and C[c].m == {v: m for m, w in X.CELLS.items() for v in w}[c] for c in C)); ok('at most 18 / 14 / 8 letters per host place, class by class', all(np.unique([C[c].u[C[c].I[i, 6]] for i in C[c].cap if C[c].I[i, 0] == b], return_counts=True)[1].max(initial=0) <= X.CAP[b] for c in C for b in range(3)))
    good = True
    for c in C:
        P = g.P[C[c].f]; sc = [w['sample'] for w in P.w]
        for i, j in C[c].ref.items(): w = int(P.comps[j, 0]); good &= sc[w] == X.SC39 and C[c].u[w] == C[c].u[C[c].I[i, 6]] and X.cg5.BINS.index(str(P.st[j])) == C[c].I[i, 0] and bool(C[c].tr[w])
    ok('every real letter: 0139, same place and class as the spot, same half', good)
    wn = {f: set(g.P[f].names) for f in (0, 1)}; ov = json.load(open(f'{X.GR}/OVERLAP3.json')); far = max(v for c in C for k, v in ov['shares'][c].items() if 'painter_training' in k); print('   windows per fold', {f: len(v) for f, v in wn.items()}, '| shared names', len(wn[0] & wn[1]), '| largest share of a window within 4 voxels of the other side', far)
    ok('no painter saw this ground: no shared window, and by position under 1 % of any window (OVERLAP3.json)', ov['split_md5'] == X.SPLIT5 and not wn[0] & wn[1] and far < .01)
    t0 = time.time(); Q = {m: X.sub(X.painted(g, m), n) for m in (0, 1)}; T, S = {}, {}
    for kind in ('good', 'edge', 'too faint'):
        for m in (0, 1): D = X.made(E, Q[m], kind); S[kind, m] = X.strengths(E, D, m, L); T[kind, m] = X.table(E, g, m, D, L) if kind != 'too faint' else None
    sec = time.time() - t0; print(f'   {4 * n} letters measured twice in {sec:.0f} s = {sec / (8 * n):.2f} s a crop', flush=True); A_, N = T['good', 0][0], T['good', 0][1]; R = A_[1]
    ok('strengths() = the strengths of the delivered crops', np.allclose(S['good', 0]['s'][~S['good', 0]['drop']], R['s'][np.argsort(R['i'])]))
    v = E.d.vi; a = G.rows(E, lambda x, y: X.made(E, Q[0], 'good')[x:y], 0, min(n, 20), 0, L, G.quant(L, 0, [q['scroll'] for q in Q[0]]), 64)[0][0]; b = {w: X.take(A_[0], np.isin(A_[0]['i'], a['i'])) for w in 'x'}['x']; ok("spot, painted and paste columns are V2's; only 'real' is replaced", all(np.allclose(a['sc'][:, v[q]], b['sc'][:, v[q]], equal_nan=True) for q in ('base', 'X', 'paste', 'ptaper')) and np.allclose(a['sc'][:, v['real']], b['sc14']) and not np.allclose(b['sc'][b['ref']][:, v['real']], b['sc14'][b['ref']]))
    cal = {f'{q}, painter {m}': dict(resolvable=True) for q in ('ring', 'coverage') for m in (0, 1)} | {q: dict(resolvable=True) for q in ('A*, painter 0, all letters', 'A*, painter 0, mid + strong', 'A*, both painters, all letters', X.nmA(*X.ALONE))} | {f'{X.CV}painter {m}': dict(resolvable=True) for m in (0, 1)}; get = lambda kind, sk=None, c=cal: X.flags(E, {m: T[kind, m][0] for m in (0, 1)}, {m: S[sk or kind, m] for m in (0, 1)}, c, L)
    e = get('edge'); ok('a visible edge fails the ring flag, both painters', e['ring, painter 0'][0] == e['ring, painter 1'][0] == 'FAIL'); ok('outcome of a fail: FAIL', X.outcome(e) == 'FAIL'); f = get('good', 'too faint'); ok('ink that is too faint fails coverage, both painters', f['coverage, painter 0'][0] == f['coverage, painter 1'][0] == 'FAIL'); o = get('good'); print('   good ink read once on this small draw:', {q: w[0] for q, w in o.items()}); ok('good ink passes coverage, both painters', o['coverage, painter 0'][0] == o['coverage, painter 1'][0] == 'PASS')
    h = get('good', None, cal | {'A*, painter 0, all letters': dict(resolvable=False)}); ok('a flag whose controls failed is not computed', h['A*, painter 0, all letters'] == (X.NR, {})); P_ = {q: ('PASS', {}) for q in ['integrity', *cal]} | {"depth against the letter's scroll (0814)": (X.NR, {})}; ok('outcomes: all pass; one core flag not resolvable; a fail beats both; depth alone never blocks', (X.outcome(P_), X.outcome(P_ | {'ring, painter 0': (X.NR, {})}), X.outcome(P_ | {'ring, painter 0': (X.NR, {}), 'coverage, painter 1': ('FAIL', {})})) == (X.OUTCOME['a'], 'CROSS-SCROLL REALISM NOT RESOLVABLE', 'FAIL'))
    a1, p1 = X.nmA(*X.ALONE), {'PASS': ('PASS', {}), 'FAIL': ('FAIL', {}), 'NR': (X.NR, {})}; ok("painter 1's own cell: V2's pooled margin .077, the filed cells unchanged", X.MARGIN == {('0', 'all'): .050, ('0', 'ms'): .064, ('pooled', 'all'): .077, ('1', 'all'): .077} and len(X.ASTAR) == 3 and a1 in o)
    ok("painter 1's own cell and the report-only rows never change the joint outcome", all(X.outcome(P_ | {a1: p1[v], f'{X.RO}{X.CV}painter 1': p1[w]}) == X.OUTCOME['a'] for v in p1 for w in p1)); ok("the three strings of painter 1 alone; painter 0's flags do not enter", [X.outcome1(P_ | {a1: p1[v], 'ring, painter 0': p1['FAIL']}) for v in p1] == ['PAINTER 1 ALONE: PART A PASSED', 'PAINTER 1 ALONE: FAILED', 'PAINTER 1 ALONE: NOT RESOLVABLE'] and X.outcome1(P_ | {a1: p1['NR'], 'ring, painter 1': p1['FAIL']}) == 'PAINTER 1 ALONE: FAILED' and X.outcome1(P_ | {a1: p1['PASS'], 'coverage, painter 1': p1['NR']}) == 'PAINTER 1 ALONE: NOT RESOLVABLE')
    few = Q[0][:12]; w = {q: X.made(E, few, q) for q in ('good', 'subtle', 'own 0814')}; e2 = np.concatenate([(x['D'] - y['D']).ravel() for x, y in zip(w['subtle'], w['good'])]); pr = E.dial.refof(E.sp, X.SC14).mean(0) / float(E.unit(E.sp.REF)); ok("subtler fault = good ink + noise of sd 2 grey levels; own 0814 = 0814's mean profile in the letter, nothing beside it", abs(e2.std() - 2) < .02 and all(np.allclose(x['D'][:, x['K'][x['M']]], pr[:, None]) and not x['D'][:, ~x['K'][x['M']]].any() for x in w['own 0814']))
    mt = X.matched(E, g, 0, X.made(E, Q[0], 'good'), L, 4, 16); rw = X.take(A_[0], np.isin(A_[0]['i'], mt['i'])); same = [(x, y) for x, i in enumerate(mt['i']) for y in np.flatnonzero(rw['i'] == i) if rw['k'][y] == mt['k'][x]]; print('   report-only crops with the same shift as the gate:', len(same), 'of 12'); ok('report-only crops are the matched crops of the gate, letter by letter', len(same) >= 6 and all(np.allclose(mt['sc'][x], rw['sc'][y], equal_nan=True) and np.allclose(mt['rg'][x], rw['rg'][y], equal_nan=True) and mt['ref'][x] == rw['ref'][y] for x, y in same))
    r = G.shape(E, dict(N, scroll=np.full(len(N['i']), X.SC39)), L['T']['0']); ok('depth against 0139 can be printed', r[0] in ('PASS', 'FAIL', 'UNINFORMATIVE')); json.dump({}, open(f'{X.OUT}/i.json', 'w')); q = subprocess.run([sys.executable, '-B', X.__file__, 'read', f'{X.OUT}/r', X.LAWS, f'{X.OUT}/i.json'], capture_output=True, text=True); ok("read refused without the checker's line", q.returncode != 0 and 'REFUSED: no XS LOOK OK line' in q.stderr)
    rehearse(X, E, L, ok, cal)
    g1 = X.rel(E, G.cat(T['good', 0][0][0], T['good', 1][0][0]), 'all', 'paste'); print(f'   A*, pooled, cut-and-paste ink: upper bound {g1[3]:+.3f}, untouched spot against real {g1[1]:.3f}, {g1[4]} letters, {g1[5]} places'); print('ALL', k[0], 'TESTS PASSED | gate_xs', X.m5(os.path.abspath(X.__file__)), '| test', X.m5(os.path.abspath(__file__)))
def rehearse(X, E, L, ok, cal):
    """calib and read from first to last line, on a few letters; the 'painted' files are made here from made-up ink, in the filed format"""
    print('   --- controls, 3 looks on 30 letters per painter: shows that the code runs, says nothing about power', flush=True); top = X.OUT; pg = X.Pieces.get; X.OUT = f'{top}/whole'; X.calib(3, 30, 16); X.OUT = f'{top}/stopped'
    def stop(s, name, make):
        if s.new == 9: raise KeyboardInterrupt
        return pg(s, name, make)
    X.Pieces.get = stop
    try: X.calib(3, 30, 16); hit = False
    except KeyboardInterrupt: hit = True
    X.Pieces.get = pg; print('   --- stopped on purpose after 9 pieces, started again', flush=True); pc = X.calib(3, 30, 16); j, j2 = (json.load(open(f'{top}/{d}/CALIB_XS.json')) for d in ('whole', 'stopped')); ok('the controls run to the end and a short run is marked quick', len(j['flags']) == 10 and j['quick']); ok('stopped and resumed = run in one go, value for value', hit and pc.old == 9 and j['flags'] == j2['flags'])
    try: X.Pieces(['other code']).get('rows_0_good_0000', lambda: 1); bad = True
    except AssertionError: bad = False
    X.OUT = top; ok('pieces of other code or settings are refused', not bad)
    full = X.Ground.cell
    def few(s, c):
        C = full(s, c)
        if not hasattr(C, 'few'): C.few = 1; C.cap = C.cap[:20]
        return C
    X.Ground.cell = few; g = X.Ground(); J = dict(cells={})
    for c in X.A.CELLS:
        C = g.cell(c); d = J['cells'][c] = f'{X.OUT}/fake_{c}'; os.makedirs(d); D = {q['i']: q['D'] for q in X.made(E, [g.letter(C, i) for i in C.cap], 'good')}
        for a in sorted({int(i) // 128 * 128 for i in C.cap}):
            off = np.r_[0, np.cumsum(C.I[a:a + 128, 10])].astype(np.int64); v = np.zeros((17, off[-1]), np.int16)
            for i in D:
                if a <= i < a + 128: v[:, off[i - a]:off[i - a + 1]] = np.round(D[i] * 128)
            np.savez_compressed(f'{d}/D_A3_{c}_{a:05d}.npz', d=v, off=off, first=a, tag=f'A3_{c}')
    X.opened = lambda: (L, J, ['rehearsal'] * 3, cal); print('   --- read, rehearsed on made-up files', flush=True); X.read(); X.Ground.cell = full; f = json.load(open(f'{X.OUT}/XS_FLAGS.json')); ok('read runs to the end, writes flags and the closed values', f['outcome'] in X.OUTCOME.values() and f['outcome_painter_1_alone'] in X.OUTCOME1.values() and os.path.exists(f'{X.OUT}/LIST_808.zip') and 'rel' not in json.dumps(f['flags']))
