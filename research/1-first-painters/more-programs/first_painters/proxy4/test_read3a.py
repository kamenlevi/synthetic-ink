""""""
import sys, os, json; import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import read3a as Q, fake3; A, G = Q.A, Q.G; D0 = sys.argv[1]; SPf = sys.argv[2]; n_ = [0]; VF = fake3.start(f'{D0}/start', SPf, mock=False); VM = G.start(VF); CODE = {n: A.md5f(f'{H}/{n}') for n in ('a3data.py', 'gate3.py', 'items3.py', 'paint3.py', 'train3.py')}
def make(name, gain, doses=A.DOSES, code=CODE, **k): return fake3.records(f'{D0}/{name}', SPf, gain, code, VM, doses, **k)
def ok(t, x): n_[0] += 1; print(f'{n_[0]:2d} {t}: {bool(x)}'); assert x, t
def refuses(t, f, w):
    try: f()
    except (AssertionError, SystemExit) as e: ok(f'refused: {t}', w in str(e)); return
    ok(f'refused: {t}', False)
L2 = {320: 0, 1280: 1, 5120: 2}; quiet = lambda *x: None; base = dict(R=.10, R25=.05); HELP = 'SYNTHETIC INK HELPS'
P = dict(all_three=(lambda a, n: base.get(a, .10 + .04 * L2.get(n, 0) if a == 'S' else .09), dict(c1=True, c2=True, c3=True), HELP),
         misses_1=(lambda a, n: base.get(a, .10 + .04 * L2.get(n, 0)), dict(c1=False, c2=True, c3=True), 'does not beat the null'),
         misses_2=(lambda a, n: base.get(a, .02 + .04 * L2.get(n, 0) if a == 'S' else .02), dict(c1=True, c2=False, c3=True), 'the null harms; no benefit shown'),
         misses_3=(lambda a, n: base.get(a, .16 if a == 'S' else .09), dict(c1=True, c2=True, c3=False), 'growth not shown'),
         harmful_null=(lambda a, n: base.get(a, .10 if a == 'S' else .10 - .02 * (1 + L2.get(n, 0))), dict(c1=True, c2=False, c3=False), 'the null harms; no benefit shown'),
         insensitive=(lambda a, n: .05, dict(c1=False, c2=False), 'no benefit shown'))
for k, (g, want, txt) in P.items():
    d = make(k, g); L = []; r = Q.read('full', d, SPf, VF, out=L.append); ok(f'{k} -> {r["verdict"]}', all(r[q] == v for q, v in want.items()) and txt in r['verdict'] and (HELP in r['verdict']) == (k == 'all_three')); t = '\n'.join(L); ok('all fixed tags and the four v5 lines are printed, S - R is worded as filed', all(x in t for x in VM['tags']) and len(VM['tags']) == 3 and "TAG: A3's ground includes B2 (split B) windows: fake ink painted and scored there" in t and t.count('verdict: ') >= 4 and f'S - R at 5,120 ({G.SR})' in t and 'adding' not in t.lower())
    if k == 'harmful_null': ok('a useless ink with a harmful null is NOT called a benefit, though S - N alone would pass', r['T']['SN']['lb'] > 0 and not r['c2'] and r['T']['NR']['ub'] < 0)
    if k == 'insensitive': ok('wording: instrument insensitive', 'instrument is insensitive' in t and not r['sensitive'])
    if k == 'misses_1': ok('wording: ink did not deliver', 'did not deliver' in t)
    if k == 'all_three': ok('gains recovered: S - R .08, slope .02 per doubling', abs(r['T']['SR']['v'] - .08) < .01 and abs(r['T']['SL']['v'] - .02) < .005); r1 = Q.read('step1', d, SPf, VF, out=quiet); ok('step 1 on the same records: step 2 may run, no word on growth', r1['c3'] is None and 'step 2' in r1['verdict'])
# pairing: a large seed effect shared by all arms must cancel in every difference (S - R crosses two "amounts")
ref = Q.read('full', f'{D0}/all_three', SPf, VF, out=quiet)['T']; big = Q.read('full', make('seeds', P['all_three'][0], seed_sd=.05), SPf, VF, out=quiet)['T']; ok(f"bootstrap is paired over seeds: a shared seed spread of .05 leaves the spread of S - N, S - R, slope as it was ({[(k, round(ref[k]['se'], 4), round(big[k]['se'], 4)) for k in ('SN', 'SR', 'SL')]})", all(abs(big[k]['se'] - ref[k]['se']) < .0005 for k in ('SN', 'SR', 'SL')))
g3 = P['all_three'][0]; d = make('broken', g3); open(f'{d}/S__0A__n5120__s1.npz.tmp.npz', 'w').close(); refuses('leftover tmp', lambda: Q.read('full', d, SPf, VF, out=quiet), 'leftover'); d = make('few', g3, (5120,)); refuses('missing doses', lambda: Q.read('full', d, SPf, VF, out=quiet), 'incomplete'); ok('step 1 reads 48 runs', Q.read('step1', d, SPf, VF, out=quiet)['c1'])
def edit(d, f, **kw): z = dict(np.load(f'{d}/{f}')); m = json.loads(str(z['meta'])) | kw; z['meta'] = json.dumps(m); np.savez(f'{d}/{f}', **z)
for t, kw, w in (('mixed code', dict(code=CODE | {'train3.py': 'x'}), 'code'), ('another split', dict(split='x'), 'split'), ('smoke record', dict(dry=True), 'smoke'), ('another painter', dict(painter='x'), 'painter'), ('other items', dict(items='x'), 'items'), ('another start file', dict(start='x'), 'another start file'), ('another recipe', dict(recipe='x'), 'another recipe'), ('another family', dict(family='x'), 'family'), ('other tags', dict(tags=[]), 'tags'), ('other labels for N', dict(paint=dict(files=dict(LAB='x'))), 'labels')): d = make(t.replace(' ', '_'), g3, (5120,)); edit(d, 'N__1A__n5120__s2.npz', **kw); refuses(t, lambda: Q.read('step1', d, SPf, VF, out=quiet), w)
d = make('allcode', g3, (5120,), CODE | {'train3.py': 'x'}); refuses('code here differs from the code that ran', lambda: Q.read('step1', d, SPf, VF, out=quiet), 'not the code that ran'); refuses('a v5 check that is not a PASS', lambda: Q.read('step1', f'{D0}/few', SPf, fake3.start(f'{D0}/sf', SPf, mock=False, C='FAIL'), out=quiet), 'check C is not a PASS'); refuses('no go', lambda: Q.read('step1', f'{D0}/few', SPf, fake3.start(f'{D0}/sg', SPf, mock=False, go=dict(go=None)), out=quiet), 'says no go')
print('TEST_READ3A PASS', n_[0])
