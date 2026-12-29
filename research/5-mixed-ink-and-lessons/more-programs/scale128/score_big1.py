"""score_big1.py (lab scale128): the test page + A1, the judge's the test rules section 6: from BIG1's maps to the two tables read_big1.py reads. Processor only. Three steps; the letters are opened only in the last.
  check OUT LOOK HOME READER START WEIGHTS     one reader's maps, made twice on the card: the windows that are not bit for bit equal are listed; two windows, one a set, drawn by seed 893997, are mapped again here: every px within .001 as a chance of ink -> HOME/CHECK__<READER>__s<START>.json
  here LOOK HOME READER START WEIGHTS W..      windows (numbers) made on this Mac's processor: those that were unequal for ANY reader, for EVERY reader; or all of them if a reader has no map from the card
  tables HOME LOOK GO OUT511 OUT512 OUT513     needs nine PASS files, the replaced windows, and one unchanged line of the judge's -> HOME/SCROLL.npz, HOME/PARIS4.npz: how often an ink px scores above a bare px of the same window, windows averaged within a place, places in rows
  test                                         self-checks on made-up maps
OUT = a machine's folder with LOOK__<READER>__s<START>.npy; READER = RALLP_H (107 M), RALLP (REAL1's), HALF_H (107 M at step 9,600). LOOK = mkkit_big1.py's folder, look.zip unpacked beside KEY.json.
Ink and bare px: lab reader0211's fixes.truth (label 128 or more; bare = label under 64, 8 px or more from it; outer 72 px left out). PARIS4's ink = only the px of CLEAR2_P4B.json's letters."""
import sys, os; os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ['DEV'] = 'cpu'; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), 'LABS/reader0211']
import re, csv, json, hashlib, numpy as np, fixes as X
B0 = 'LABS/'; S = (511, 512, 513); ARMS = dict(RALLP_H='H', RALLP='S', HALF_H='H'); SEED = 893997; stop = lambda m: sys.exit(f'REFUSED: {m}'); sig = lambda a: 1 / (1 + np.exp(-np.clip(np.asarray(a, np.float64), -60, 60))); CLEAR = f'{B0}/first_painters/loop/ft/clear/CLEAR2_P4B.json'; P4 = f'{B0}/first_painters/data/teach/paris4/kits'
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
PINS = {f'{os.path.dirname(os.path.abspath(__file__))}/bigmap.py': 'c94ffe6c01896c7498ab19456aad4d5e', f'{B0}/labs/reader0211/fixes.py': '5926e632edb95e44f69493ca4bed20c7', f'{B0}/labs/reader0211/run.py': 'e30fe08f1e2cbba592c264ea0e201610'}; BIG1 = '5b00b19cee6e0f33ff8b5194cbc0e092'; REAL = B0 + '/first_painters/data/pod_out/c1222-real-{0}/out/out/T3__RALLP__0B__s{0}.json'
FIRST = {511: ('e298b162', 'eb51078a'), 512: ('3178f469', '84eaffea'), 513: ('04378bb5', '9deb78be')}          # REAL1's records: the first 200 batches, the weights of RALLP
def pins(): [md5(p) == m or stop(f'{p} changed') for p, m in PINS.items()]
def record(b, r, s):
    """b: BIG1's record of start s, r: REAL1's record of the same start -> the md5 that each reader's weights must have. Stops unless both learned from the very same batches"""
    r['seed'] == s and r['steps'] == 19200 and (r['first_200'][:8], r['weights'][:8]) == FIRST[s] or stop(f"start {s}: not REAL1's record"); b['seed'] == s and b['arm'] == 'RALLP_H' and b['code'] == BIG1 and b['steps'] == 19200 and b['size'] > 100e6 and b['half']['step'] == 9600 or stop(f"start {s}: another reader than FILED_BIG1's"); b['first_200'] == r['first_200'] or stop(f'start {s}: other batches than REAL1'); return dict(RALLP_H=b['weights'], HALF_H=b['half']['weights'], RALLP=r['weights'])
def source(home, out, a, s, want, swap):
    """answers of reader a, start s: the card's map, with the windows in `swap` from this processor; None if there is no map at all. Stops on other weights and on a window that was not made again"""
    t = f'{a}__s{s}'; c, h, j = f'{home}/CHECK__{t}.json', f'{home}/here/LOOK__{t}.npy', f'{home}/here/LOOK__{t}__pass1.json'; H = None
    if os.path.exists(h): J = json.load(open(j)); J['weights'] == want and J['device'] == 'cpu' or stop(f'{t}: the maps made here are of other weights'); H = np.load(h, mmap_mode='r')
    if not os.path.exists(c):
        if H is None: print('no map of', t); return None
        all(np.isfinite(H[i]).any() for i in range(len(H))) or stop(f'{t}: a window is missing'); return lambda i: np.asarray(H[i])
    J = json.load(open(c)); J['ok'] or stop(f'{t}: the check failed'); J['weights'] == want or stop(f'{t}: the checked map is of other weights'); f = f'{out}/LOOK__{t}.npy'; md5(f) == J['map'] or stop(f'{t}: another map than the checked one'); O = np.load(f, mmap_mode='r'); [H is not None and np.isfinite(H[i]).any() or stop(f'{t}: window {i} must be made here and was not') for i in sorted(swap)]; return lambda i: np.asarray(H[i] if i in swap else O[i])
def pick(key):
    """one window of each set, drawn by the filed seed: 0814 first, half P4B second"""
    a = [sorted(k for k, n in key.items() if n.startswith('P4_') == f) for f in (False, True)]; r = np.random.default_rng(SEED); return [int(q[int(r.integers(len(q)))]) for q in a]
def near(a, b):
    """largest difference of the chance of ink where both looked; the two must have looked at the same px"""
    f = np.isfinite(a); np.array_equal(f, np.isfinite(b)) or stop('other px were looked at'); return float(np.abs(sig(a[f]) - sig(b[f])).max())
def cmd_check(out, lk, home, reader, start, weights):
    import bigmap as M; tag = f'{reader}__s{start}'; J = [json.load(open(f'{out}/LOOK__{tag}__pass{p}.json')) for p in '12']; w = md5(weights); all(j['weights'] == w and j['kind'] == ARMS[reader] for j in J) or stop('the maps are of other weights'); K = json.load(open(f'{lk}/KEY.json')); N = [f'{i:03d}' for i in range(len(K))]; all(sorted(j['windows']) == N for j in J) or stop('a window is missing'); off = [n for n in N if J[0]['windows'][n] != J[1]['windows'][n]]; O = np.load(f'{out}/LOOK__{tag}.npy', mmap_mode='r'); two = pick(K); os.makedirs(f'{home}/two', exist_ok=True); M.cmd_map(lk, f'{home}/two', tag, weights, ARMS[reader], '1', only=set(two)); H = np.load(f'{home}/two/LOOK__{tag}.npy', mmap_mode='r'); d = {f'{i:03d}': near(np.asarray(O[i]), np.asarray(H[i])) for i in two if f'{i:03d}' not in off}; ok = len(d) == 2 and max(d.values()) <= 1e-3; json.dump(dict(reader=reader, start=int(start), weights=w, not_equal=off, two=d, ok=ok, map=md5(f'{out}/LOOK__{tag}.npy')), open(f'{home}/CHECK__{tag}.json', 'w')); print('PASS' if ok else 'FAIL', tag, len(N) - len(off), 'of', len(N), 'windows equal in both passes; this processor against the card, largest difference of a chance of ink', {k: f'{v:.1e}' for k, v in d.items()})
def cmd_here(lk, home, reader, start, weights, *w):
    import bigmap as M; os.makedirs(f'{home}/here', exist_ok=True); M.cmd_map(lk, f'{home}/here', f'{reader}__s{start}', weights, ARMS[reader], '1', only=None if w == ('all',) else {int(x) for x in w})
def table(V, ink, bare, place, seg):
    """V: reader -> number -> answers; ink, bare: number -> px; place, seg: number -> name -> what read_big1.py reads"""
    R = sorted(V); W = sorted(ink); A = np.full((len(R), len(W)), np.nan)
    for j, i in enumerate(W):
        f = np.isfinite(V[R[0]](i)); all(np.array_equal(f, np.isfinite(V[r](i))) for r in R) or stop(f'window {i}: the readers looked at other px'); a, b = ink[i] & f, bare[i] & f
        if a.sum() >= 50 and b.sum() >= 1000: A[:, j] = [X.auc(np.asarray(V[r](i), np.float32), a, b) for r in R]
    ok = np.isfinite(A).all(0); p = np.array([place[i] for i in W])[ok]; g = np.array([seg[i] for i in W])[ok]; P = sorted(set(p)); return dict(reader=np.array([r.replace('__s', '|') for r in R]), place=np.array(P), seg=np.array([g[p == q][0] for q in P]), auc=np.array([[a[ok][p == q].mean() for q in P] for a in A]), windows=int(ok.sum()), lost=np.array([i for i, k in zip(W, ok) if not k], int))
def truths(K):
    """opens the labels: number -> ink, bare, place, piece, for each set"""
    import run as R; E = R.env(); L, _ = R.listed(); mine = [n for n in K.values() if not n.startswith('P4_')]; D = R.data(E, mine, 1); C = json.load(open(CLEAR)); md5(CLEAR) == 'd962f46328213ed1ad4d424136d4476b' or stop('CLEAR2_P4B.json'); st = json.load(open(f'{P4}/kit_P4A/STORES.json'))['stores']; T, Pb = (np.load(f'{P4}/kit_P4A/{x}_0.npy', mmap_mode='r') for x in ('t', 'pap')); o = dict(SCROLL=({}, {}, {}, {}), PARIS4=({}, {}, {}, {}))
    for k, n in K.items():
        i = int(k); a, b, p, g = o['PARIS4' if n.startswith('P4_') else 'SCROLL']
        if n.startswith('P4_'):
            q = [e for e in C['letters'] if e['n'] == n]; ink, b[i] = X.truth(np.array(T[st[n][1]]), np.unpackbits(np.asarray(Pb[st[n][1]]), axis=-1).astype(bool)); m = np.zeros((1024, 1024), bool)
            for e in q: (y, x), (h, w) = e['own'], e['shape']; m[y:y + h, x:x + w] |= np.unpackbits(np.frombuffer(bytes.fromhex(e['k']), np.uint8))[:h * w].reshape(h, w).astype(bool)
            a[i] = ink & m; p[i] = q[0]['place']; g[i] = n.split('_')[1]
        else: a[i], b[i] = X.truth(np.array(D.T(n)), np.asarray(D.P(n), bool)); p[i] = str(L[n]['place']); g[i] = L[n]['seg']
    return o
def cmd_tables(home, lk, go, *outs):
    me = md5(os.path.abspath(__file__)); need = ['BIG1 MAY BE READ', me, md5(f'{os.path.dirname(os.path.abspath(__file__))}/read_big1.py')]; any(re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d \[the judge\] ->', l) and all(x in l for x in need) for l in open(go)) or stop(f"no single line of the judge's holds {need}"); any(os.path.exists(f'{home}/{x}.npz') for x in ('SCROLL', 'PARIS4')) and stop('scored already'); K = json.load(open(f'{lk}/KEY.json')); pins(); V = {}; swap = set(); W = {s: record(json.load(open(f'{o}/T3__RALLP_H__0B__s{s}.json')), json.load(open(REAL.format(s))), s) for s, o in zip(S, outs)}
    for a in ARMS:
        for s in S: f = f'{home}/CHECK__{a}__s{s}.json'; swap |= {int(x) for x in json.load(open(f))['not_equal']} if os.path.exists(f) else set()
    for a in ARMS:
        for s, o in zip(S, outs):
            f = source(home, o, a, s, W[s][a], swap)
            if f: V[f'{a}__s{s}'] = f
    print(len(V), 'readers;', len(swap), 'windows from this processor for every reader because the card gave two answers'); T = truths(K)
    for q, (a, b, p, g) in T.items(): r = table(V, a, b, p, g); np.savez(f'{home}/{q}.npz', **r); print(q, r['windows'], 'windows,', len(r['place']), 'places,', len(set(r['seg'])), 'pieces; without enough ink or bare px:', len(r['lost']), '|', md5(f'{home}/{q}.npz'))
def cmd_test():
    import tempfile, read_big1 as RB; ok = []; say = lambda t, c: (ok.append(bool(c)), print('PASS' if c else 'FAIL', t)); g = np.random.default_rng(3); N = 24; key = {f'{i:03d}': (f'P4_seg{i % 4}_{i}' if i % 2 else f'PHerc_0814_s{i % 4}_{i}') for i in range(N)}; t = pick(key); say('two windows are drawn, one from each set, the same every time', t == pick(key) and key[f'{t[0]:03d}'][:3] == 'PHe' and key[f'{t[1]:03d}'][:3] == 'P4_')
    Hh = 300; ink, bare, place, seg = {}, {}, {}, {}
    for i in range(N): m = np.zeros((Hh, Hh), bool); m[100:140, 90:130] = True; ink[i] = m; bare[i] = ~np.pad(np.ones((56, 56), bool), ((92, 152), (82, 162))); place[i] = f'p{i // 2}'; seg[i] = f's{i % 4 // 2}'
    base = {i: g.normal(0, 1, (Hh, Hh)).astype(np.float32) for i in range(N)}; hole = np.zeros((Hh, Hh), bool); hole[:32] = True; mk = lambda gain: (lambda i: np.where(hole, np.nan, base[i] + gain * ink[i]).astype(np.float16)); V = {f'{a}__s{s}': mk(v) for a, v in dict(RALLP=.5, RALLP_H=1., HALF_H=.8).items() for s in S}; T = table(V, ink, bare, place, seg); m = {r: T['auc'][k].mean() for k, r in enumerate(T['reader'])}; from scipy.stats import norm; say(f"a planted strength gives the ranking it must ({m['RALLP|511']:.3f} and {m['RALLP_H|511']:.3f} against {norm.cdf(.5 / 2 ** .5):.3f} and {norm.cdf(1 / 2 ** .5):.3f})", abs(m['RALLP|511'] - norm.cdf(.5 / 2 ** .5)) < .01 and abs(m['RALLP_H|511'] - norm.cdf(1 / 2 ** .5)) < .01); say('windows of one place are averaged, places come once', len(T['place']) == N // 2 and T['windows'] == N)
    q = dict(V); q['RALLP__s512'] = lambda i: np.where(np.roll(hole, 9, 0), np.nan, base[i]).astype(np.float16)
    try: table(q, ink, bare, place, seg); hit = ''
    except SystemExit as e: hit = str(e)
    say('readers that looked at other px: stop', 'other px' in hit); a = base[0].astype(np.float16); b = a.copy(); b[5, 5] += .01; say(f'the processor check sees one px that is off by {near(a, b):.4f}', near(a, a) == 0 and near(a, b) > 1e-3)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d: np.savez(f'{d}/x.npz', **T); RB.LEAST['SCROLL'] = (5, 2); r = RB.one(f'{d}/x.npz', 'SCROLL', lambda *x: None); say('read_big1.py takes the table', r is not None and r[0][0] > .1)
    e = dict(own=[3, 4], shape=[13, 9]); k = g.random((13, 9)) < .5; h = np.packbits(k).tobytes().hex(); say('a letter\'s px come back from the list', (np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:117].reshape(13, 9).astype(bool) == k).all())
    def halt(f):
        try: f(); return ''
        except SystemExit as e: return str(e)
    r = dict(seed=512, steps=19200, first_200='3178f469' + 'a' * 24, weights='84eaffea' + 'b' * 24); b = dict(seed=512, arm='RALLP_H', code=BIG1, steps=19200, size=107478535, first_200=r['first_200'], weights='1' * 32, half=dict(step=9600, weights='2' * 32)); say('fix 1: the right records pass and name the three weights', record(b, r, 512) == dict(RALLP_H='1' * 32, HALF_H='2' * 32, RALLP=r['weights'])); bad = [halt(lambda q=q: record({**b, **q}, r, 512)) for q in (dict(first_200='3178f469' + 'c' * 24), dict(steps=6), dict(size=576947), dict(seed=511), dict(code='0' * 32))]; say('fix 1: other batches, fewer steps, a small reader, another start, other code: each stops', all(bad) and 'batches' in bad[0]); say("fix 1: a record that isn't REAL1's stops", 'REAL1' in halt(lambda: record(b, {**r, 'weights': 'f' * 32}, 512)))
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPD')) as d:
        os.makedirs(f'{d}/here'); O = g.normal(0, 1, (4, 60, 60)).astype(np.float16); H = np.full_like(O, np.nan); H[2] = 7; np.save(f'{d}/LOOK__RALLP_H__s511.npy', O); np.save(f'{d}/here/LOOK__RALLP_H__s511.npy', H); J = dict(ok=True, weights='1' * 32, not_equal=['002'], map=md5(f'{d}/LOOK__RALLP_H__s511.npy')); put = lambda n, q: json.dump(q, open(f'{d}/{n}.json', 'w')); put('CHECK__RALLP_H__s511', J); put('here/LOOK__RALLP_H__s511__pass1', dict(weights='1' * 32, device='cpu')); go = lambda w='1' * 32, sw={2}: source(d, d, 'RALLP_H', 511, w, sw); f = go(); say('an unequal window comes from this processor, the others from the card', (f(2) == 7).all() and np.array_equal(f(1), O[1])); say('fix 2: maps of other weights stop', 'other weights' in halt(lambda: go('2' * 32))); put('here/LOOK__RALLP_H__s511__pass1', dict(weights='2' * 32, device='cpu')); x = halt(go); put('here/LOOK__RALLP_H__s511__pass1', dict(weights='1' * 32, device='cpu')); say('fix 2: maps made here with other weights stop', 'made here' in x); say('fix 3: a window that had to be made here and was not: stop', 'window 3 must' in halt(lambda: go(sw={2, 3}))); os.remove(f'{d}/here/LOOK__RALLP_H__s511.npy'); say('fix 3: nothing made here at all: stop', 'window 2 must' in halt(go)); say('no map at all: the reader is left out', source(d, d, 'HALF_H', 511, '', {2}) is None)
    pins(); print(f'{sum(ok)} of {len(ok)} PASS'); sys.exit(0 if all(ok) else 1)
if __name__ == '__main__': dict(check=cmd_check, here=cmd_here, tables=cmd_tables, test=cmd_test)[sys.argv[1]](*sys.argv[2:])
