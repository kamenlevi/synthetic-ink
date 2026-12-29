"""
Made-up rows sit on the filed held-out spots and use the filed real-papyrus statistics (REAL_f.npz) for blank, other, paste and ptaper; painted values are real ones plus small noise."""
import os; os.environ['OMP_NUM_THREADS'] = '1'; os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
import contextlib, io, json, shutil, sys, tempfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, torch, read_v5 as rv
from multiprocessing import get_context
check5 = rv.check5; V = {v: i for i, v in enumerate(check5.VERS)}; I = {s: i for i, s in enumerate(check5.SC)}; D = sys.argv[1] if len(sys.argv) > 1 else '.'; NB = 300; SEED = {0: 102, 1: 101}                  # the first seeds whose made-up models have no flagged cell by chance
def base(f):
    m = rv.SPOTS[str(f)]; n = len(m); r = np.random.default_rng(SEED[f]); Z = np.load(f'{rv.KIT}/REAL_{f}.npz'); B, O, P, T = (Z['sc'][:, i].astype(float) for i in range(4)); jit = lambda x: np.where(np.isin(np.arange(17), rv.det.LOG), x * np.exp(r.normal(0, .01, x.shape)), x + np.r_[np.full(1, .05), 0, np.full(3, .05), np.zeros(12)] * r.normal(0, 1, x.shape))
    sc = np.zeros((n, 10, 17)); sc[:, V['blank']], sc[:, V['other']], sc[:, V['paste']], sc[:, V['ptaper']] = B, O, P, T
    for v in ('real', ): sc[:, V[v]] = B
    for v in ('gen', 'gen0', 'blank0', 'blank0t', 'tp'): sc[:, V[v]] = jit(B)
    c = 12 * np.sin(np.linspace(0, 3, 17)) - 4; pr = r.normal(0, .3, (n, 10, 17)); ink = c * r.normal(1, .1, (n, 1)); pr[:, V['real']] += ink; pr[:, V['gen']] += ink; pr[:, V['tp']] += ink
    L = r.normal(0, 1, n); near = lambda d: np.c_[L + d + r.normal(0, .01, n), L]; st = np.array([q[0] for q in m]); mi = np.concatenate([r.permutation(np.flatnonzero(st == b))[:40] for b in check5.BINS]); mr = r.uniform(.8, 1, len(mi))
    return dict(prof=pr, sc=sc, st=st, seg=np.array([q[1] for q in m]), bseg=np.array([q[2] for q in m]), letter_win=np.array([q[3] for q in m]), spot_win=np.array([q[8] for q in m]), labels=np.array([q[9] for q in m]), meta=json.dumps(m), cnn_blank0=near(0), cnn_blank0t=near(0), cnn_paste=near(3), cnn_gen=near(0), mem_idx=mi, mem_real=mr, mem_gen=mr * r.normal(1.01, .005, len(mi)), mem_ctl=np.full(10, .3))
def curve(a, b): return {w: {k: dict(n=20, G=8, **{'in place': [a * w, a * w - .4, a * w + .4], 'new spot': [b * w, b * w - .4, b * w + .4]}) for k in ('mid', 'strong', 'both')} for w in check5.GRID}
def folder(d, f, z, eff=(.6, .55), edit=None):
    """"""
    e = edit or (lambda s, o: o); os.makedirs(f'{d}/out/check'); os.makedirs(f'{d}/out/fold{f}'); O = f'{d}/out'; K = rv.FILED; C = curve(*eff); w, why = check5.choose({q: C[q]['both']['new spot'] for q in check5.GRID}); fin = f'{O}/fold{f}/final.pt'; torch.save(dict(made_up=True), fin)
    rec = e('rec', dict(w=w, why=why, curve=C, grid=check5.GRID, items=60, inner_list_md5=rv.MF['inner'][str(f)]['list_md5'], inner_skipped=rv.CFG['inner_skip'], windows=sorted(rv.INNER[f] - set(rv.CFG['inner_skip']))[:9], source_ckpt_md5=rv.m5(fin), steps=16, dry=False)); cfg = dict(fold=f, steps=15000, wins=[q['win'] for q in rv.MF['windows'] if q['fold'] == f and q['part'] == 'train'], cfg5_md5=K['CFG5.json'], cg4_md5=K['cg5.py'], train_md5=K['train5.py'], manifest_md5=K['MANIFEST_V5.json'])
    ck = e('ckpt', dict(ema={'a': torch.zeros(2)}, prior=dict(L=np.zeros((3, 3), np.float32)), step=15000, cfg=cfg, w=float(w), w_record=rec)); cw = f'{O}/fold{f}/final_w.pt'; torch.save(ck, cw); json.dump(rec, open(cw.replace('.pt', '.json'), 'w'))
    y = e('rows', dict(z, fold=f, dry=False, ckpt_md5=rv.m5(cw), ckpt_step=15000, gen_steps=16, solver='midpoint', w=float(w), cg4_md5=K['cg5.py'], check_md5=K['check5.py'], detector_md5=K['detector5.py'], manifest_md5=K['MANIFEST_V5.json'])); np.savez(f'{O}/check/ROWS_{f}.npz', **y)
    R = e('result', dict(job=f'cgen5-f{f}', mock=True, fold=f, smoke=False, steps={k: dict(rc=4 if k == 'speed' else 0) for k in ('selftest', 'speed', 'train', 'pickw', 'rows', 'pool')}, kit=K, w=dict(w=w), final_md5=rv.m5(fin), out_md5={n: rv.m5(f'{O}/{n}') for n in (f'check/ROWS_{f}.npz', f'fold{f}/final.pt', f'fold{f}/final_w.pt')}, status='OK')); json.dump(R, open(f'{O}/RESULT_POD5.json', 'w')); return d
def put(z, v, s, b='mid', mul=1., add=0.): k = z['st'] == b; sc = z['sc'].copy(); sc[k, V[v], I[s]] = sc[k, V[v], I[s]] * mul + add; return dict(z, sc=sc)
def prof(z, g): p = z['prof'].copy(); k = z['st'] == 'mid'; p[k] = g(p[k].copy()); return dict(z, prof=p)
def swap(v, g): 
    def h(p): p[:, V[v]] = g(p); return p
    return lambda z: prof(z, h)
def mem(z): k = z['st'][z['mem_idx']] == 'mid'; return dict(z, mem_gen=np.where(k, z['mem_gen'] * .85, z['mem_gen']))
def logits(n, d): return lambda z: dict(z, **{n: z[n] + np.c_[(z['st'] == 'mid') * d, np.zeros(len(z['st']))]})
CASES = []                                                                                  # name, damage to model 1 (bin mid only), check, (part, row name), expected verdict
for x, nm, s, k, f, t in rv.BARS:
    v = {'A': 'blank0', 'B texture': 'gen', 'C texture': 'tp', 'B tails': 'gen'}.get(x); q = k.replace('_ratio', '').replace('_diff', '')
    if x in ('A', 'B texture', 'C texture') and nm != 'CNN AUC': CASES.append((f'{x} {nm}', lambda z, v=v, q=q: put(z, v, q, mul=1.25), x[0], (x, nm), 'FAIL'))
    if x == 'B tails': CASES.append((f'{x} {nm}', lambda z, q=q: put(z, 'gen', q, add=dict(q1=-5, q99=5, q999=8, empty_bins=2, zero=.01)[q]), 'B', (x, nm), 'FAIL'))
    if x in ('B ink', 'C ink'):
        v, n0 = dict(B=('gen', 'gen0'), C=('tp', 'blank0'))[x[0]]
        g = {'profile corr': lambda p, v=v: -p[:, V[v]], 'amplitude': lambda p, v=v: p[:, V[v]] * .5, 'corr above null': None}[nm]
        CASES.append((f'{x} {nm}', swap(v, g) if g else swap(n0, lambda p, v=v: p[:, V[v]]), x[0], (x, nm), 'FAIL'))
CASES += [('A CNN AUC', logits('cnn_blank0', 2.), 'A', ('A', 'CNN AUC'), 'FAIL'), ('D distance', mem, 'D', ('D', 'distance gen / real'), 'FAIL'), ('A detector veto (mean only, no ratio sees it)', lambda z: put(z, 'blank0', 'mean', add=6.), 'A', ('detector veto', 'painted blank AUC'), 'FAIL')]
CASES += [(f'A control {v}', lambda z, v=v: dict(z, sc=np.where((np.arange(10) == V[v])[None, :, None], z['sc'][:, [V['blank']]], z['sc'])), 'A', ('detector control', v), 'UNINFORMATIVE (not a pass)') for v in ('paste', 'ptaper')]
def wide(z):
    u = {g: s for g, s in zip(sorted(set(z['seg'])), np.tile([0., 0., 0., 4.], 99))}; a = np.array([u[g] for g in z['seg']]); k = z['st'] == 'mid'; r = z['prof'][:, V['real']]; a = a * (k.sum() / a[k].sum()); p = z['prof'].copy(); p[k, V['gen']] = r[k] * a[k, None]; return dict(z, prof=p)
CASES.append(('B amplitude: right on average, CI too wide', wide, 'B', ('B ink', 'amplitude'), 'NOT PASSED (inconclusive)'))
def one(i):
    nm, h, c, (x, row), want = CASES[i]
    with tempfile.TemporaryDirectory(dir=D) as d:
        G = {f: rv.gate(folder(f'{d}/{f}', f, h(base(f)) if f == 1 else base(f)), True) for f in (0, 1)}; R, _ = rv.pools(G, d, NB, labels=False); v, E, dv, fl = rv.verdicts(R, True)
    hit = [e for e in E + dv if e[0] == x and e[3] == row and e[5] != 'met']; where = {e[1] for e in hit}; calm = all(v[o][0] == 'PASS' for o in 'ABCD' if o != c); m0 = [e for e in E + dv if e[1] == 'model 0' and e[0] not in ('A taper',) and e[5] != 'met' and not (e[0] in ('B ink', 'C ink') and e[2] not in ('mid', 'strong'))]
    return i, v[c][0] == want and bool(hit) and (x == 'detector veto' or 'model 1' in where) and calm and not m0, nm, v[c][0], sorted(where), {o: v[o][0] for o in 'ABCD'}
def says(txt, *a): return [q for q in a if q not in txt]
def full(name, d, z0, z1, want, ban=(), **k):
    ds = [folder(f'{d}/{f}', f, z, **k) for f, z in ((0, z0), (1, z1))]
    with contextlib.redirect_stdout(io.StringIO()) as o: rc, Q = rv.main([ds[1], ds[0], f'{D}/MOCK_{name}.txt'], True, NB)                         # given in the wrong order on purpose
    t = open(f'{D}/MOCK_{name}.txt').read(); miss = says(t, *want) + ['banned: ' + b for b in ban if b in t.lower()] + ([] if all(x == '' or x.startswith('MOCK, NOT A RESULT') for x in t.split('\n')) else ['a line without the MOCK tag']); print(f'  {name}:', 'ok' if rc == 0 and not miss else f'MISSING {miss}', flush=True); return rc == 0 and not miss, Q, t
if __name__ == '__main__':
    shutil.rmtree(f'{D}/t', ignore_errors=True); os.makedirs(f'{D}/t'); T = f'{D}/t'; ok = {}; b0, b1 = base(0), base(1)
    print('1. whole reports', flush=True); V4 = ['A painted blank papyrus      : PASS', 'B ink painted in place       : PASS', 'C ink painted at a new spot  : PASS', 'D memorisation               : PASS']
    ok['all bars met'], Q, t = full('PASS', f'{T}/p', b0, b1, V4 + ['model 0: NO', 'model 1: NO', 'power certified', 'chosen w = 2', 'OTHER ITEMS', 'are not certified: none.'.replace('are ', 'is '), 'both models used the filed'])
    ok['label split: amplitudes equal check5.pool\'s own'] = all(rv.val(Q['L'][l][n], b, rv.old.PF, 'amp_gen') == Q['R'][n]['by_label_resolution_report_only'][f'{b}|{l}'].get('amp_in_place') for l in ('D1', 'fresh') for n in rv.MODELS for b in rv.BINS)
    sh = lambda z: dict(z, meta=json.dumps([*json.loads(z['meta'])[1:], json.loads(z['meta'])[0]]), **{k: np.roll(z[k], -1, 0) for k in ('prof', 'sc', 'st', 'seg', 'bseg', 'letter_win', 'spot_win', 'labels', 'cnn_blank0', 'cnn_blank0t', 'cnn_paste', 'cnn_gen')}, mem_idx=(z['mem_idx'] - 1) % len(z['st']))
    ok['items differ'], _, t = full('OTHER_ITEMS', f'{T}/o', b0, sh(b1), ['A painted blank papyrus      : UNINFORMATIVE', 'ITEMS DIFFER', ': model 1. A cannot pass', 'NOT READ AS A PASS, because check A is UNINFORMATIVE (not a pass) | its own bars: all met'], ban=('certif',))
    weakcnn = lambda z: dict(z, cnn_paste=z['cnn_blank0']); ok['CNN blind'], _, t = full('CNN_BLIND', f'{T}/c', weakcnn(b0), weakcnn(b1), V4[:1] + ['no detection, power NOT certified', "not certified: model 0 faint, model 0 mid"]); ok['CNN blind'] &= 'power certified' not in t
    ok['w at the edge, weak ink not fixed'], _, t = full('W3', f'{T}/w', b0, b1, ['model 0: YES', 'model 1: YES', 'chosen w = 3 (nearest to 1 (at the grid edge))', 'at least one w is at the grid edge', 'credited to guidance'], eff=(.5, .2))
    ok['weak ink: in place above new spot by more than .20'], _, t = full('GAP', f'{T}/g', b0, b1, ['model 0: YES', 'difference 0.250'], eff=(.75, .50))
    SEED[0] = 100; z = base(0); SEED[0] = 102; ok['model 0 flagged, pooled veto silent'], Q, t = full('FLAG', f'{T}/f', z, b1, V4[:1] + ['model 0: painted papyrus detectable (cells faint; report-only)'])      # by chance this seed's faint cell misses in model 0 (.511 [.506, .519]) and not pooled
    ok['model 0 flagged, pooled veto silent'] &= t.index('model 0: painted papyrus detectable') < t.index('########') and 'model 1: painted papyrus detectable' not in t and Q['flags'] == {'model 0': ['faint'], 'model 1': []}
    print('2. refusals (real mode)', flush=True); bad = lambda s0, g: (lambda s, o: g(o) if s == s0 else o); upd = lambda **k: lambda o: dict(o, **k)
    for i, (nm, ed, want) in enumerate([('nothing damaged: refused only for being made up', None, 'made-up folder'), ('status', bad('result', upd(status='WALL_GUARD')), 'status WALL_GUARD'), ('other kit', bad('result', lambda o: dict(o, kit=dict(o['kit'], **{'check5.py': 'x'}))), 'another kit'), ('smoke', bad('result', upd(smoke=True)), 'smoke run'), ('dry rows', bad('rows', upd(dry=True)), 'dry ROWS'), ('file md5', bad('result', lambda o: dict(o, out_md5={k: 'x' for k in o['out_md5']})), 'file md5 differs'),
            ('no w record', bad('ckpt', lambda o: {k: v for k, v in o.items() if k != 'w_record'}), 'not frozen by pickw'), ('w picked dry', bad('rec', upd(dry=True)), 'dry run'), ('hand-set w', bad('rec', upd(w=1.5)), 'not what check5.choose gives'), ('w from another checkpoint', bad('rec', upd(source_ckpt_md5='x')), 'another final.pt'), ('w on a skipped window', bad('rec', upd(windows=rv.CFG['inner_skip'])), 'inner windows are not the filed list'), ('w in ROWS differs', bad('rows', upd(w=3.)), 'w differs'), ('rows of another checkpoint', bad('rows', upd(ckpt_md5='x')), 'another checkpoint'), ('old checking code', bad('rows', upd(check_md5='x')), 'code md5s'), ('unfinished', bad('ckpt', upd(step=12500)), 'planned 15000'), ('other settings', bad('ckpt', lambda o: dict(o, cfg=dict(o['cfg'], cfg5_md5='x'))), 'settings md5s'), ('columns and item list disagree', bad('rows', lambda o: dict(o, seg=np.roll(o['seg'], 1))), 'disagree')]):
        d = folder(f'{T}/r{i}', 0, b0, edit=ed)
        with contextlib.redirect_stdout(io.StringIO()) as o: rc, _ = rv.main([d, d, f'{D}/never.txt'], False)
        o = o.getvalue(); r = rc == 3 and want in o and not os.path.exists(f'{D}/never.txt') and (ed is not None or o.count(';') == 0); ok[f'refusal: {nm}'] = r; print(f'  {nm}:', 'refused' if r else 'WRONG ' + o, flush=True)
    print('3. one bar missed at a time (model 1, mid letters)', flush=True)
    with get_context('spawn').Pool(4) as p:
        for i, r, nm, v, w, al in p.imap(one, range(len(CASES))): ok[f'miss: {nm}'] = r; print(f'  {nm}: {v} | missed in {w}', '' if r else f'WRONG {al}', flush=True)
    covered = {c[3] for c in CASES}; need = {(x, nm) for x, nm, *_ in rv.BARS if x not in ('A taper', 'A control')}; ok['every deciding bar has a miss case'] = need <= covered; no = [k for k, v in ok.items() if not v]
    print('TEST_READ_V5', 'PASS' if not no else f'FAIL {no}', len(ok), 'tests | reader', rv.m5(rv.__file__))
