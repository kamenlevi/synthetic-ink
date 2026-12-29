""""""
import sys, os, json, pickle, time; d, sc = sys.argv[1:3]; sys.argv = ['read_a2.py']; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import a2, px, read_a2 as rd2, run; import numpy as np, torch
torch.set_num_threads(4); px.guards(); P = px.load_plan(d); D = px.Data(); TU = pickle.load(open(f'{px.OUT}/units.pkl', 'rb')); ok = lambda s: print('OK  ', s, flush=True); cs = list(P['cells'])
for c in cs:
    q = P['split']['cells'][c]
    for s in (1, 2, 3, 90): o = a2.order(D, TU, q['plant_segs'], s); A = [a2.part(o, k) for k in a2.AMOUNTS]; assert A[0] == A[1][:len(A[0])] and A[1] == A[2][:len(A[1])] and set(A[2]) == {n for n in D.names if D.seg[n] in q['plant_segs']} and not {D.seg[w] for w in o} & set(q['test_segs'])
    print('  cell', c, 'windows at 25 / 50 / 100 %:', [len(a) for a in A])
ok('nested window sets, only planting windows, 100 % = all of them')
c = cs[0]; o = a2.order(D, TU, P['split']['cells'][c]['plant_segs'], 1); W = a2.part(o, 25); pool = a2.Pool(D, TU, W); assert all((pool.lab[i] == 1).sum() == ((D.T(n) >= 128) & D.P(n)).sum() for i, n in enumerate(W))
g1, g2 = np.random.default_rng(1), np.random.default_rng(1); B = [pool.batch(g1) for _ in range(6)]; assert all(np.array_equal(x, u) and np.array_equal(y, v) for (x, y), (u, v) in zip(B, (pool.batch(g2) for _ in range(6)))); assert all((y[:8] == 1).any((1, 2)).all() and not (y[8:] == 1).any() and (y[8:] == 0).mean((1, 2)).min() >= a2.BLANKMIN for _, y in B); ok('every ink px of the windows is labelled; 8 ink crops + 8 ink-free crops; batches repeat exactly')
os.makedirs(f'{sc}/runs', exist_ok=True); Ps = dict(P, dir=sc); R = {}
for n in a2.NETS:
    t = time.time(); net, l1 = a2.train(pool, n, 5, 4, 'cpu'); tt = time.time() - t; net2, l2 = a2.train(pool, n, 5, 4, 'cpu') if n == 'S' else (net, l1); assert l1 == l2; r = a2.Reader(D, net, 'cpu'); t = time.time(); R[n] = [a2.score(r, c, P, D, TU, None, 2), a2.score(r, c, P, D, TU, W, 2)]
    assert {D.seg[str(w)] for w in R[n][0]['wins']} <= set(P['split']['cells'][c]['test_segs']) and set(map(str, R[n][1]['wins'])) <= set(W); print(f'  network {n}: {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M weights, {px.macs(net):.2f} GMAC per crop, CPU {tt / 4:.1f} s/step, scoring {time.time() - t:.0f} s, footprint {px.guard():.1f} GB')
ok('both networks train and score through the frozen evaluate, on test and on training windows; training repeats exactly on CPU')
bad = dict(R['S'][0], e_x_after=np.zeros(1))
try: a2.save(sc, 'REAL', c, 100, 1, bad, {}); raise SystemExit('NOT REFUSED')
except AssertionError as e: ok('refused: ' + str(e)[:80])
C = {n: dict(loss=dict(zip(a2.CAL, l)), ms=m, sec=8.4 * m) for n, l, m in (('S', (.5, .49, .485), 50), ('L', (.5, .4, .3), 150))}; ch, tot = a2.pick(C); assert ch['S'] == dict(flat=1200, steps=1200, flattened=True, cut_by_budget=False) and ch['L']['flat'] == 4800 and ch['L']['cut_by_budget'] and tot <= a2.BUDGET; ok('step rule on made-up losses: flat -> smallest, not flat -> longest that fits the budget')
# the reader on MADE-UP records (a formula, no network): all cells, clean windows, both verdict branches
g0 = np.random.default_rng(0); meta = dict(filed='FAKE', plan=P['md5'], code={})
def fake(wins, m):
    te = sorted({px.GROUP[D.seg[n]] for n in wins}); w = [n for n in wins if TU[n]]; tm = np.concatenate([TU[n]['tmed'] for n in w]); ui = np.concatenate([np.full(TU[n]['n'], i) for i, n in enumerate(w)]); gi = np.array([te.index(px.GROUP[D.seg[n]]) for n in w]); u = lambda x: np.clip(x + g0.normal(0, .2, len(tm)), 0, 1); return dict(groups=np.array(te), wins=np.array(w), u_win=ui, u_g=gi[ui], u_tmed=tm, u_auc=u(.5 + m), u_auc0=u(.5), u_r05=u(.1), u_r0=u(.1), u_rx=u(.1), w_g=gi, w_nb=np.ones(len(w)), w_fx=np.zeros(len(w)), w_blob=np.zeros(len(w)))
for n, top in (('S', 0), ('L', .2)):
    os.makedirs(f'{sc}/runs/a2{n}_A', exist_ok=True)
    for c in cs:
        q = P['split']['cells'][c]
        for s in (1, 2, 3):
            o = a2.order(D, TU, q['plant_segs'], s)
            for k, f in zip(a2.AMOUNTS, (.4, .7, 1)): a2.save(f'{sc}/runs/a2{n}_A', 'REAL', c, k, s, fake([w for w in D.names if D.seg[w] in q['test_segs']], top * f), meta); a2.save(f'{sc}/runs/a2{n}_A', 'TRAINWIN', c, k, s, fake(a2.part(o, 25), .3), meta)
json.dump(dict(choice=ch), open(f'{sc}/runs/A2_STEPS.json', 'w')); import io, contextlib; buf = io.StringIO()
with contextlib.redirect_stdout(buf): rd2.prepare(Ps); rd2.level(Ps); rd2.rise(Ps, 'L')
t = buf.getvalue(); J = json.load(open(f'{sc}/runs/A2_LEVEL.json')); assert t.startswith('test windows 229 | surface components 29') and 'network L: ' in t and 'NO - a fail' in t and J == dict(S=[], L=list(px.BINS)) and t.count('SURVIVES IN THIS BIN') == 3 and t.count('does not carry over') == 3; ok('reader on made-up records: 229 clean windows, 29 components, both verdict branches')
# the real command line, end to end: one cell, full 100 % pool, 2-6 steps, two windows scored; its printout is hidden
import shutil; sd = f'{sc}/cli'; shutil.rmtree(sd, ignore_errors=True); os.makedirs(f'{sd}/runs'); shutil.copy(f'{d}/PLAN.json', sd); LP, SCO = px.load_plan, a2.score; px.load_plan = lambda x: (lambda q: dict(q, cells=dict(list(q['cells'].items())[:1])))(LP(x)); a2.CAL = (2, 4, 6); a2.score = lambda *z: SCO(*z[:5], z[5] if len(z) > 5 else None, 2); top = 0
for cmd in (['calib'], ['level']):
    sys.argv = ['a2.py', cmd[0], sd, '--filed', 'SMOKE']
    with contextlib.redirect_stdout(io.StringIO()): a2.main()
    top = max(top, px.guard())
f = sorted(x for n in a2.NETS for x in os.listdir(f'{sd}/runs/a2{n}_A')); assert len(f) == 12; json.dump(dict(S=[], L=['mid']), open(f'{sd}/runs/A2_LEVEL.json', 'w'))
for argv, w in ((['calib', sd, '--filed', 'SMOKE'], 'already fixed'), (['rise', sd, '--net', 'S', '--filed', 'SMOKE'], 'no bin that passed')):
    sys.argv = ['a2.py'] + argv
    try: a2.main(); raise SystemExit('NOT REFUSED')
    except AssertionError as e: assert w in str(e)
shutil.rmtree(sc); ok(f'command line: calib, then level (2 networks x 3 seeds, all 63 windows), 12 records; second calib and unearned rise refused; footprint {top:.1f} GB'); print('ALL OK, no score shown')
