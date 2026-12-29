"""score_real1s.py (lab scale128): the test page, from the maps to the words. Processor only. Built on score_big1.py (the checker's PASS, d994c042) and read_big1.py (4dd51096), both imported unchanged; what is new: the readers' names, 0814's labels moved or not, its letters by strength, the words.
  check / here         as score_big1.py, for RALLP_S, RALLP, RALL and RBARE (OUT = the one machine's folder), with little memory: lab firstink's lean3d.py and 2 crops a pass, so the answers agree to rounding
  tables HOME LOOK GO OUT     opens the labels, once. GO = a file with one unchanged line of the judge's holding 'REAL1S MAY BE READ' and this file's md5 -> HOME/<SET>.npz
  read HOME            the three words and the prints beside them
  test                 self-checks on made-up maps
SETS: SCROLL, FAINT (pieces of ink whose median label is below 226, the painter lab's faint and middle), STRONG (the others), each with 0814's labels moved 8 px up and left (_MOVED, carries the word, the judge 05:32:33) and as they lie (_LIE, a print), for every reader alike; PARIS4 (372 clear letters of half P4B, labels as they lie)."""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re, json, numpy as np, score_big1 as S, read_big1 as RB
stop, md5, X = S.stop, S.md5, S.X; H = os.path.dirname(os.path.abspath(__file__)); STARTS = (511, 512, 513); REAL = S.B0 + '/first_painters/data/pod_out/c1222-real-{0}/out/out/T3__{1}__0B__s{0}.json'; S.ARMS.update(RALLP_S='S', RALL='S', RBARE='S')
PINS = {f'{H}/score_big1.py': 'd994c042e64d3d1a8274a5ac5625ff4a', f'{H}/read_big1.py': '4dd51096c235dbc26441c7cdf081a337', f'{H}/lean3d.py': '36b05867ad54726ea1ccb730df5aa625'}; TRAINER = md5(f'{H}/real1s.py')
WORDS = dict(SCROLL='STRAIGHT LABELS MAKE A BETTER READER OF ANOTHER SCROLL', FAINT='STRAIGHT LABELS MAKE A BETTER READER OF FAINT LETTERS', PARIS4='STRAIGHT LABELS MAKE A BETTER READER OF A FOREIGN SCROLL'); LEAST = dict(SCROLL=(30, 6), FAINT=(30, 6), PARIS4=(60, 8))
def lean():
    [md5(p) == m or stop(f'{p} changed') for p, m in PINS.items()]; S.pins(); import bigmap as M, lean3d; f = M.answers; M.answers = lambda *a, bs=2: f(*a, bs=bs); lean3d.on()
def cmd_check(*a): lean(); S.cmd_check(*a)
def cmd_here(*a): lean(); S.cmd_here(*a)
def moved(T, P, d=8):
    """as real1s.moved: px (y, x) gets the label written d px further down and right; 100 (neither ink nor bare) where that place is not visible papyrus"""
    o = np.full_like(T, 100); h, w = T.shape; o[:h - d, :w - d] = np.where(P[d:, d:], T[d:, d:], 100); return o
def truths(K, load=None):
    """opens the labels -> set -> (ink, bare, place, piece), each by window number"""
    o = {f'{q}_{v}': ({}, {}, {}, {}) for q in ('SCROLL', 'FAINT', 'STRONG') for v in ('LIE', 'MOVED')}
    if load is None:
        import run as R; E = R.env(); L, _ = R.listed(); D = R.data(E, [n for n in K.values() if not n.startswith('P4_')], 1); load = lambda n: (np.array(D.T(n)), np.asarray(D.P(n), bool), str(L[n]['place']), L[n]['seg']); o['PARIS4'] = S.truths({k: n for k, n in K.items() if n.startswith('P4_')})['PARIS4'] if any(n.startswith('P4_') for n in K.values()) else ({}, {}, {}, {})
    for k, n in K.items():
        if n.startswith('P4_'): continue
        T, P, pl, sg = load(n); i = int(k)
        for v, t in (('LIE', T), ('MOVED', moved(T, P))):
            ink, bare = X.truth(t, P); st = X.clear(t, ink, 226)
            for q, a in (('SCROLL', ink), ('FAINT', ink & ~st), ('STRONG', st)): A, B, C, G = o[f'{q}_{v}']; A[i], B[i], C[i], G[i] = a, bare, pl, sg
    return o
def allowed(go, me):
    """the judge's one line"""
    l = [q for q in open(go) if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', q) and 'REAL1S MAY BE READ' in q and me in q]; len(l) == 1 or stop("not exactly one line of the judge's with REAL1S MAY BE READ and this file's md5")
def same_windows(f, h, f0, h0):
    """f, f0: the lists of windows two machines fetched, h, h0: the md5s their readers' records name. Equal in everything but the md5 of the program that wrote them"""
    md5(f) == h and md5(f0) == h0 or stop('a list of windows is not the one the reader learned from'); a, b = ({k: v for k, v in json.load(open(x)).items() if k != 'code'} for x in (f, f0)); a == b or stop('the two machines fetched different windows')
def record(j, r, s):
    """j: the new reader's record, r: RALLP's -> stops unless it is this rule's reader"""
    j['arm'] == 'RALLP_S' and j['seed'] == s and j['steps'] == 19200 and j['code'] == TRAINER or stop(f'start {s}: not the reader of FILED_REAL1S'); r['arm'] == 'RALLP' and r['seed'] == s and r['steps'] == 19200 or stop(f"start {s}: not REAL1's RALLP"); return j['weights']
def cmd_tables(home, lk, go, out):
    allowed(go, md5(os.path.abspath(__file__))); [md5(p) == m or stop(f'{p} changed') for p, m in PINS.items()]; S.pins(); os.path.exists(f'{home}/PARIS4.npz') and stop('scored already'); K = json.load(open(f'{lk}/KEY.json')); J = lambda a, s: json.load(open(REAL.format(s, a))); W = {('RALLP_S', s): record(json.load(open(f'{out}/T3__RALLP_S__0B__s{s}.json')), J('RALLP', s), s) for s in STARTS}; W.update({(a, s): J(a, s)['weights'] for a in ('RALLP', 'RALL', 'RBARE') for s in STARTS}); swap = set(); V = {}
    for s in STARTS: same_windows(f'{out}/FETCHED.json', json.load(open(f'{out}/T3__RALLP_S__0B__s{s}.json'))['fetched'], os.path.dirname(REAL.format(s, 'RALLP')) + '/FETCHED.json', J('RALLP', s)['fetched'])
    for a, s in W: f = f'{home}/CHECK__{a}__s{s}.json'; swap |= {int(x) for x in json.load(open(f))['not_equal']} if os.path.exists(f) else set()
    for a, s in W:
        f = S.source(home, out, a, s, W[a, s], swap)
        if f: V[f'{a}__s{s}'] = f
    all(f'{a}__s{s}' in V for a in ('RALLP_S', 'RALLP') for s in STARTS) or stop('a start of RALLP_S or RALLP has no checked map'); print(len(V), 'readers;', len(swap), 'windows from this processor for every reader'); T = truths(K)
    for q, (a, b, p, g) in T.items(): r = S.table(V, a, b, p, g); np.savez(f'{home}/{q}.npz', **r); print(q, r['windows'], 'windows,', len(r['place']), 'places,', len(set(r['seg'])), 'pieces |', md5(f'{home}/{q}.npz'))
def one(f, key, name=None, say=print):
    """one table: every reader's value; the word if the set carries one"""
    Z = np.load(f); R = Z['reader'].astype(str).tolist(); A, seg, pl = Z['auc'], Z['seg'].astype(str), Z['place'].astype(str); np.isfinite(A).all() and len(set(pl)) == len(pl) or stop('a value is missing, or a place comes twice'); V = {a: np.array([A[R.index(f'{a}|{s}')] for s in STARTS]) for a in ('RBARE', 'RALL', 'RALLP', 'RALLP_S') if all(f'{a}|{s}' in R for s in STARTS)}
    say(f'\n{key}: {len(pl)} places on {len(set(seg))} pieces; how often ink beats bare papyrus (.5 = guessing). SECOND LOOK'); [say(f'   {a:7s} {v.mean():.4f}   starts {np.round(v.mean(1), 4).tolist()}') for a, v in V.items()]; arms = [V['RALLP'], V['RALLP_S']]; q = RB.gap(V['RALLP_S'], V['RALLP'], seg, arms, 3); left = {str(k): round(float((V['RALLP_S'] - V['RALLP']).mean(0)[seg != k].mean()), 4) for k in sorted(set(seg))}; w = None
    say(f'straight minus crooked labels: {q[0]:+.4f} [{q[0] - q[1]:+.4f}, {q[0] + q[1]:+.4f}] (98.33 %); with one piece left out {left}')
    if name:
        m = LEAST[name]; w = 'TOO FEW PLACES FOR A WORD' if len(pl) < m[0] or len(set(seg)) < m[1] else RB.word(q, left, WORDS[name]).replace('THE BIGGER READER READS WORSE', 'STRAIGHT LABELS MAKE IT WORSE').replace('NO GAIN FROM SIZE ALONE', 'NO GAIN'); say('WORD:', w)
    for a, b, t in (('RALL', 'RBARE', 'three times the letters, same papyrus (238 to 789)'), ('RALLP', 'RALL', "Paris 4's letters on top (789 to 2,216)")):
        if a in V and b in V: h, k = RB.gap(V[a], V[b], seg, list(V.values()), 1); say(f'   beside, no word: {t} {h:+.4f} [{h - k:+.4f}, {h + k:+.4f}] (95 %)')
    return q, left, w
def cmd_read(home):
    o = {q: one(f'{home}/{q}{"" if q == "PARIS4" else "_MOVED"}.npz', q + ('' if q == 'PARIS4' else ' (0814, labels moved 8 px for every reader)'), q) for q in WORDS}; print('\nBESIDE, WITHOUT A WORD:'); [one(f'{home}/{q}.npz', q) for q in ('STRONG_MOVED', 'SCROLL_LIE', 'FAINT_LIE', 'STRONG_LIE')]; w = [x[2] for x in o.values()]; print("\nTHE RULE SAYS: RALLP_S " + ("does not take RALLP's place on the fresh letters: it reads worse on a judge" if any('WORSE' in x for x in w) else "takes RALLP's place on the fresh letters")); return o
def cmd_test():
    import tempfile; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t, flush=True)); g = np.random.default_rng(5); Hh = 300; N = 72; K = {f'{i:03d}': f'PHerc_0814_{i}' for i in range(N)}
    def halt(f):
        try: f(); return ''
        except SystemExit as e: return str(e)
    TT = {}
    for i in range(N): t = np.zeros((Hh, Hh), np.uint8); t[108:148, 98:138] = 200; t[190:220, 98:138] = 240; TT[f'PHerc_0814_{i}'] = t          # a faint and a strong letter; the ink itself lies 8 px up and left of them
    P = np.ones((Hh, Hh), bool); ld = lambda n: (TT[n].copy(), P, f'p{int(n.split("_")[-1]) // 2}', f's{int(n.split("_")[-1]) % 16 // 2}'); T = truths(K, ld); a, b = T['SCROLL_MOVED'][0][0], T['SCROLL_LIE'][0][0]; say('moved labels: every letter 8 px up and left, whole', np.array_equal(a[:-8, :-8], b[8:, 8:]) and a.sum() == b.sum()); say('faint and strong letters are told apart and make up the whole', all((T[f'FAINT_{v}'][0][3] | T[f'STRONG_{v}'][0][3] == T[f'SCROLL_{v}'][0][3]).all() and T[f'FAINT_{v}'][0][3].sum() == 1600 and T[f'STRONG_{v}'][0][3].sum() == 1200 for v in ('LIE', 'MOVED'))); Q = P.copy(); Q[150:170, 200:220] = False; m0 = moved(np.zeros((Hh, Hh), np.uint8), Q); i0, b0 = X.truth(m0, Q); say('where a moved label is unknown there is neither ink nor bare papyrus, elsewhere there is', not b0[142:162, 192:212].any() and not i0.any() and b0[100:130, 100:190].all() and (m0[-8:] == 100).all() and (m0[:, -8:] == 100).all())
    base = {i: g.normal(0, 1, (Hh, Hh)).astype(np.float32) for i in range(N)}; V = {f'{r}__s{s}': (lambda c: (lambda i: (base[i] + c * a).astype(np.float16)))(c + .01 * (s - 512)) for r, c in dict(RBARE=.3, RALL=.4, RALLP=.5, RALLP_S=.8).items() for s in STARTS}
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        for q, t in T.items(): np.savez(f'{d}/{q}.npz', **S.table(V, *t))
        np.savez(f'{d}/PARIS4.npz', **{**dict(np.load(f'{d}/SCROLL_LIE.npz')), 'auc': np.repeat(np.load(f'{d}/SCROLL_LIE.npz')['auc'], 2, 1), 'place': np.array([f'q{i}' for i in range(N)]), 'seg': np.array([f't{i % 8}' for i in range(N)])}); o = cmd_read(d); m = {v: np.load(f'{d}/SCROLL_{v}.npz')['auc'].mean() for v in ('LIE', 'MOVED')}; from scipy.stats import norm; r = np.load(f'{d}/SCROLL_MOVED.npz'); x = r['auc'][r['reader'].astype(str).tolist().index('RALLP_S|512')].mean(); say(f'the planted strength comes back on the ink itself ({x:.3f} against {norm.cdf(.8 / 2 ** .5):.3f}), less on labels that lie beside it', abs(x - norm.cdf(.8 / 2 ** .5)) < .01 and m['LIE'] < m['MOVED'] - .01); say('a planted gain is found and named on all three', all(o[q][2] == WORDS[q] for q in WORDS))
        me = md5(os.path.abspath(__file__)); L = f'2026-12-22 07:00:00 [the judge] -> lab scale128: REAL1S MAY BE READ {me}\n'; p = lambda t: (open(f'{d}/GO', 'w').write(t), halt(lambda: allowed(f'{d}/GO', me)))[1]; say("the judge's line opens it; another file's md5, another sender, no line or two lines: stop", p(L) == '' and all(p(t) for t in (L.replace(me, '0' * 32), L.replace('[the judge]', '[the lead]'), '', L + L)))
        w = np.load(f'{d}/SCROLL_MOVED.npz'); A = w['auc'].copy(); R = w['reader'].astype(str).tolist(); [A.__setitem__(R.index(f'RALLP_S|{s}'), A[R.index(f'RALLP|{s}')] - .1) for s in STARTS]; np.savez(f'{d}/SCROLL_MOVED.npz', **{**dict(w), 'auc': A}); o = cmd_read(d); say('a planted loss on one judge is called worse, and the candidate stays', o['SCROLL'][2] == 'STRAIGHT LABELS MAKE IT WORSE')
    j = dict(arm='RALLP_S', seed=511, steps=19200, code=TRAINER, weights='w'); r = dict(arm='RALLP', seed=511, steps=19200); say('the right records pass; another arm, start, code or length stops', record(j, r, 511) == 'w' and all(halt(lambda q=q: record({**j, **q}, r, 511)) for q in (dict(arm='RALLP'), dict(seed=512), dict(code='0'), dict(steps=6))))
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d: q = [dict(windows=[1, 2], code='a'), dict(windows=[1, 2], code='b'), dict(windows=[1, 3], code='b')]; f = [f'{d}/{i}.json' for i in range(3)]; [json.dump(x, open(y, 'w')) for x, y in zip(q, f)]; h = [md5(x) for x in f]; say('the same windows fetched by another program pass; other windows, or a list the record does not name, stop', halt(lambda: same_windows(f[1], h[1], f[0], h[0])) == '' and halt(lambda: same_windows(f[2], h[2], f[0], h[0])) and halt(lambda: same_windows(f[1], h[2], f[0], h[0])))
    z = np.random.default_rng(11); c = 0
    for _ in range(600): w = [RB.word(RB.gap(A[1], A[0], seg, A, 3), {k: (A[1] - A[0]).mean(0)[seg != k].mean() for k in set(seg)}, 'BETTER') for seg, A in (RB.fake(z, 0., *q) for q in ((39, 9, .06, .02, .008), (39, 9, .07, .02, .008), (85, 8, .05, .015, .008)))]; c += 'BETTER' in w
    say(f'no true gain: any of the three says better in at most 5 % of tries ({c / 600:.1%})', c / 600 <= .05); [md5(p) == m or stop(f'{p} changed') for p, m in PINS.items()]; S.pins(); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(check=cmd_check, here=cmd_here, tables=cmd_tables, read=cmd_read, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
