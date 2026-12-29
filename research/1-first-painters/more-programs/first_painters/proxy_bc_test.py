""""""
import sys, os, io, json, pickle, shutil, contextlib; sc = sys.argv[1]; assert 'scratchpad' in sc; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import proxy_bc as m; import numpy as np
an, px, pc = m.an, m.px, m.pc; px.guards(); ok = lambda s: print('OK  ', s, flush=True); TU = pickle.load(open(f'{px.OUT}/units.pkl', 'rb')); P = dict(pc.P, dir=sc); cells = list(P['cells']); K = max(m.COMP.values()) + 1; T = m.make_tags(); AM = (80, 160, 320); _l = an.np.load
def guard_load(p, *a, **k): assert '/cgen4/runs/' not in str(p), 'TOUCHED REAL RECORDS'; return _l(p, *a, **k)
an.np.load = guard_load
def write(name, rd, arms, amounts, noise={}, only=None, skip0=False, bad=None):
    """arms = {arm: f(amount) -> change from step 0 per bin}. Each component has a large offset shared by all arms (cancels only if paired) and an own offset per arm with the given spread"""
    d = f'{sc}/runs/{name}_{rd}'; shutil.rmtree(d, ignore_errors=True); os.makedirs(d); g = np.random.default_rng(3); sh = g.normal(0, .08, K); own = {a: (lambda z: (z - z.mean()) * noise.get(a, .01))(g.normal(0, 1, K)) for a in arms}
    for c in cells:
        W = [n for n in m.WIN if m.WIN[n]['seg'] in P['split']['cells'][c]['test_segs'] and TU[n]]; te = sorted({px.GROUP[m.WIN[n]['seg']] for n in W}); tm = np.concatenate([TU[n]['tmed'] for n in W]); ui = np.concatenate([np.full(TU[n]['n'], i) for i, n in enumerate(W)]); gi = np.array([te.index(px.GROUP[m.WIN[n]['seg']]) for n in W]); co = np.array([m.COMP[n] for n in W])[ui]; b = (tm >= px.CUTS[0]).astype(int) + (tm >= px.CUTS[1]); base = .8 + sh[co] + g.normal(0, .1, len(tm)); ins = np.array([T[n][0] == m.IN for n in W])[ui]
        def rec(x, k): return dict(groups=np.array(te), wins=np.array(W), u_win=ui, u_g=gi[ui], u_tmed=tm, u_auc=x, u_auc0=np.full(len(tm), .5), u_r05=x / 2, u_r0=x * 0 + .07, u_rx=x / 2, w_g=gi, w_nb=np.arange(len(W)) + 1000., w_fx=np.full(len(W), .05), w_blob=np.ones(len(W)), **{f'e_{f}_{q}': v for f in fams for q, v in (('g', np.arange(9) % len(te)), ('s', np.arange(9) % 3), ('after', np.full(9, .9)), ('before', np.full(9, .5)))})
        fams = {a.split('_', 1)[1] for a in arms if '_' in a}; todo = [('STEP0', 0, 0)] * (not skip0) + [(a, n, s) for a in arms for n in amounts for s in (1, 2, 3)]
        for a, n, s in todo:
            x = base if a == 'STEP0' else base + (np.asarray(arms[a](n), float) * np.ones(3))[b] * (ins if only == a else 1) + own[a][co] + (s - 2) * .002; r = rec(x, None); code = dict(x=1)
            if bad and (a, n, s, c) == ('REAL', amounts[-1], 2, cells[1]): r, code = ((r | dict(u_tmed=tm[::-1]), code) if bad == 'letters' else (r, dict(x=2)))
            np.savez_compressed(f'{d}/{a}__{c}__n{n}__s{s}.npz', meta=json.dumps(dict(filed='FAKE', plan=P['md5'], code=code, arm=a, cell=c, amount=n, seed=s)), **r)
def call(f, *a):
    b = io.StringIO()
    with contextlib.redirect_stdout(b): r = f(P, *a)
    return r, b.getvalue()
rise = lambda n: .1 * (1 + np.log2(n / 320) / 3); zero = lambda n: 0.; R = lambda **k: dict(REAL=rise, NULL_tp=zero) | k
CASES = dict(passes=(R(), {}, 'a b b2 c', 0), only_a_fails=(R(), dict(REAL=.4), 'b b2 c', 0), only_b_fails=(R(NULL_tp=lambda n: .05), {}, 'a b2 c', 1), only_b2_fails=(R(NULL_tp=lambda n: -.05), {}, 'a b c', 0), only_c_fails=(R(REAL=lambda n: .1), {}, 'a b b2', 0), passes_with_flag=(R(NULL_tp=lambda n: .015), {}, 'a b b2 c', 1), noise_fails=(R(), dict(NULL_tp=.3), 'a c', 0))
json.dump(dict(s1=80), open((os.makedirs(f'{sc}/runs', exist_ok=True), f'{sc}/runs/PILOT_B.json')[1], 'w')); json.dump(dict(s1=80), open(f'{sc}/runs/PILOT_C.json', 'w'))
for nm, (arms, noise, want, flag) in CASES.items():
    want = set(want.split()); write('ladder', 'B', arms, AM, noise); r, t = call(m.batch, 'ladder', 'B'); got = {b: {k for k in ('a', 'b', 'b2', 'c') if r['tp'][b][k]} for b in px.BINS}; assert all(v == want for v in got.values()), (nm, got); assert all(bool(r['tp'][b]['flag']) == bool(flag) and r['tp'][b]['counts'] == (len(want) == 4) for b in px.BINS), nm
    write('ladder', 'B', arms, (320,), noise); r, t1 = call(m.stage1, 'B'); go = want >= {'a', 'b', 'b2'}; J = json.load(open(f'{sc}/runs/STAGE1_B.json')); assert all(r[b]['go'] == go and r[b]['flag'] == bool(flag) for b in px.BINS) and J['pass'] == (list(px.BINS) if go else []) and t1.count('goes on') == 3 * go and t1.count('-> failed') == 3 * (not go), nm
    assert ('can be noise' in t1) == (nm == 'noise_fails'), nm; assert 'test windows 227, G = ' in t1; ok(f"{nm}: rules met {sorted(want)}, stage 1 {'goes on' if go else 'failed'}, batch {'COUNTS' if len(want) == 4 else 'does not count'}, flag {bool(flag)}, all 3 bins")
write('ladder', 'C', R(REAL=lambda n: (.0, .1, .0)), (320,)); r, t = call(m.stage1, 'C'); assert json.load(open(f'{sc}/runs/STAGE1_C.json'))['pass'] == ['mid']; ok('bins are judged separately: only mid goes on')
write('ladder', 'B', R(), (320,), only='REAL', noise=dict(REAL=.0)); recs = m.records(P, 'ladder', 'B', (320,)); buf = io.StringIO()
with contextlib.redirect_stdout(buf): E, Es = m.looks(P, recs)
for e, keep in ((E, None), (Es[m.IN], m.IN), (Es[m.OUT_], m.OUT_)):                        # independent plain-Python recomputation, and the subsets
    for b in range(3):
        D = {}
        for c in cells:
            z = recs['STEP0', c, 0, 0]
            for i, (w, tm) in enumerate(zip(z['u_win'], z['u_tmed'])):
                n = str(z['wins'][w])
                if n in m.DROP[c] or int(tm >= 208) + int(tm >= 226) != b or (keep and T[n][0] != keep): continue
                D.setdefault(m.COMP[n], []).append(np.mean([recs['REAL', c, 320, s]['u_auc'][i] for s in (1, 2, 3)]) - z['u_auc'][i])
        v = sum(len(x) ** .5 * np.mean(x) for x in D.values()) / sum(len(x) ** .5 for x in D.values()); g = e.ci(e.ch('REAL', 320, (b,))); assert abs(v - g['v']) < 1e-9 and e.size(b) == (sum(map(len, D.values())), len(D)); assert keep is None or abs(v - (.1 if keep == m.IN else 0)) < 1e-9
        assert e.ci(e.ch('NULL_tp', 320, (b,)))['se'] < .006 < e.ci(e('REAL', 'u_auc', 320, (b,)))['se']
ok('gain, n letters and G = a plain recomputation, whole ground and both tags (gain planted only in-sample: .1 there, 0 outside); pairing removes the shared spread')
pc.patch(m.COMP, m.DROP); ref = an.Read(P, recs); assert np.array_equal(ref.gain('REAL', 320, (1,)), E.gain('REAL', 320, (1,))); ok('against chance: identical to proxy_clean.py + analyze.py, all 4000 draws')
for s in (.01, .03): assert abs(m.power(3 * s * (1.645 + .842), s)[0] - .8) < .001 and abs(m.power(3 * s * (1.645 + 1.282), s)[1] - .8) < .001
x = np.random.default_rng(0).normal(0, .02, 400000); q = x + 1.645 * .02 < .05; q2 = q & (x - 1.645 * .02 > -.05); assert np.allclose(m.power(.15, .02), (q.mean(), q2.mean()), atol=.004) and m.power(-.1, .02)[1] == 0; ok("power line = the checker's 80 % reference and a simulation")
write('fam', 'B', R(NULL_x=zero, SYN_x=lambda n: .06 * rise(n) / .1), AM); del_ = [os.remove(f'{sc}/runs/fam_B/{f}') for f in os.listdir(f'{sc}/runs/fam_B') if f.startswith('NULL_tp')]; r, t = call(m.batch, 'fam', 'B'); assert list(r) == ['x'] and all(r['x'][b]['counts'] and abs(r['x'][b]['own']['v'] - .06) < .02 for b in px.BINS) and m.ground(P) in t and 'REAL level' in t and 'SCORE' in t and 'NOTE the test rules' in t; SAMPLE = t
write('fam', 'B', dict(REAL=rise, NULL_x=lambda n: -.05, SYN_x=zero), AM); r, t = call(m.batch, 'fam', 'B'); assert not any(r['x'][b]['counts'] for b in px.BINS) and 'SCORE' not in t; ok("family batch: judged with its own null, own gain over step 0, ground md5, REAL level, G; no score when its null only damages the reader")
def refused(w, f, *a):
    try: call(f, *a)
    except AssertionError as e: assert w in str(e), e; return
    raise SystemExit('NOT REFUSED: ' + w)
write('ladder', 'B', R(), (320,), skip0=True); refused('no STEP0', m.stage1, 'B'); write('ladder', 'B', R(), (320,), bad='letters'); refused('differ in windows', m.stage1, 'B'); write('ladder', 'B', R(), (320,), bad='code'); refused('other recipe', m.stage1, 'B'); refused('B and C only', m.stage1, 'A'); write('ladder', 'B', dict(REAL=rise), (320,)); refused('stage 1 =', m.stage1, 'B'); ok('refused: no STEP0, other letters, mixed code, reader A, missing NULL')
import collections; z = _l(f'{m.F}/data/WINHITS_0814.npz'); C = [(str(z['segs'][a]), int(y), int(x)) for a, y, x in z['cells']]; own, rev = collections.defaultdict(set), collections.defaultdict(set); H = z['hits'].tolist(); L = m.winleak.Leak('0814')       # plain sets on the raw file
for i, p, j, *_ in H: own[i, C[j][0]].add(p); rev[j, i].add(p)
chk = [C.index((w['seg'], w['y0'], w['x0'])) for w in m.WIN.values() if w['sample'].endswith('0814') and w['seg'] not in m.MEM] + [C.index(('PLACE', 2048, 39936))]
for j in chk: a = max([len(v) / z['npt'][j] for (i, s), v in own.items() if i == j and s in m.MEM] or [0]); b = max([len(v) / z['npt'][i] for (k, i), v in rev.items() if k == j and C[i][0] in m.MEM] or [0]); assert np.allclose(m.both(L, C[j]), (a, b)), C[j]
o, r = m.both(L, ('PLACE', 2048, 39936)); assert o < .01 <= r; ok(f"tags: both directions = plain recount on {len(chk)} windows of 0814; the checker's one-direction window is caught (own {o:.4f}, member's {r:.4f})")
os.makedirs(sc, exist_ok=True); open(sc + '_sample.txt', 'w').write(SAMPLE); shutil.rmtree(sc); print(f'ALL OK, made-up records only, footprint {px.footprint_gb():.1f} GB')
