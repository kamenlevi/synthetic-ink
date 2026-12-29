"""read4so.py (PLAN3 3a) on made-up results with known answers, and its power on the real letter structure of the four test halves (labels only: window, class, surface component). No run of A3 is opened.
Noise per letter = component + window + letter (shared by all arms, sizes of A2's opened runs, power3d.py) + per seed, shared by the arms of a seed + per run. The run noise is set so that the SE of R - R25 on 3d's own structure equals the .016 that 3d measured (two thirds / one third / zero of it put on seeds x components instead of letters, since 3d can't tell which).
"""
import io, json, os, pickle, sys, zipfile; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import numpy as np, a3data as A, read4so as F, main4so as main4; D, MODE = sys.argv[1:3]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 200; SPf = f'{A.GROUND}/full255/SPLIT3.json'; SP = json.load(open(SPf)); U = {f: pickle.load(open(f'{A.GROUND}/full255/units3_f{f}.pkl', 'rb')) for f in (0, 1)}; L = {}
for c in A.CELLS:
    w = sorted(SP['cells'][c]['test']); u, t = [], []
    for i, n in enumerate(w):
        q = U[int(c[0])].get(n)
        if q: u += [i] * q['n']; t += list(q['tmed'])
    L[c] = (np.array(w), np.array(u), np.array(t, float))
CI = {g: i for i, g in enumerate(sorted(set(SP['comp'].values())))}; print('test letters', {c: len(L[c][1]) for c in L}, '| components with letters', len({SP['comp'][L[c][0][i]] for c in L for i in L[c][1]}))
SH = dict(c=.05, w=.05, l=.10)
def world(rng, eff, arms, seeds=(1, 2, 3), run=.12, sc=.03, sd=.004, level=.14):
    """eff[arm] = true gain over R25's level; run = letter noise per run, sc = component noise per run"""
    R = {}; comp = rng.normal(0, SH['c'], len(CI)); se = {s: rng.normal(0, sd) for s in seeds}
    for c in A.CELLS:
        w, u, t = L[c]; ci = np.array([CI[SP['comp'][x]] for x in w]); base = comp[ci][u] + rng.normal(0, SH['w'], len(w))[u] + rng.normal(0, SH['l'], len(u))
        for a in arms:
            for s in seeds: R[a, c, 0, s] = dict(wins=w, u_win=u, u_tmed=t, u_auc=.5 + level + eff[a] + base + se[s] + rng.normal(0, sc, len(CI))[ci][u] + rng.normal(0, run, len(u)), u_auc0=np.full(len(u), .5))
    return R
if MODE == 'truth':
    k = [0]
    def ok(t, x): k[0] += 1; print(f'{k[0]:2d} {t}: {bool(x)}', flush=True); assert x, t
    def dump(d, R, **over):
        os.makedirs(d)
        for (a, c, _, s), r in R.items():
            m = dict(arm=a, cell=c, seed=s, steps=19200, dry=False, split=A.md5f(SPf), code=main4.code(), net='HS', ink=f'i{c}' if F.main4.ARMS[a][1] else None, tags=['t'] if F.main4.ARMS[a][1] else [], device='MOCK') | over; b = io.BytesIO(); np.savez(b, meta=json.dumps(m), **r); n = f'A3__{a}__{c}__s{s}'
            with zipfile.ZipFile(f'{d}/{n}.zip', 'w') as z: z.writestr(f'{n}.npz', b.getvalue())
        return d
    q = []; W1 = lambda e, sd=1, **kw: world(np.random.default_rng(sd), e, ('SO', 'NO'), **(dict(run=.05, sc=.01) | kw))
    def go(n, e, exp, full=False, **kw): v = F.read('SO', dump(f'{D}/{n}', W1(e, **kw)), SPf, f'{D}/{n}.json', out=q.append)[0]; ok(f'{n} -> {v}', v == exp if full else v.startswith(exp))
    NOCUE = 'NO CUE SEEN BEYOND SCRAMBLED INK'; go('painted teaches', dict(SO=.06, NO=0), 'PAINTED INK TEACHES', level=0.); ok("both levels printed, and the tag 'same test letters as A, another question'", any('SO over chance' in x for x in q) and any('NO over chance' in x for x in q) and any('same test letters as A, another question' in x for x in q)); go('both teach the same', dict(SO=0, NO=0), NOCUE, True, level=.1); go('neither teaches', dict(SO=0, NO=0), NOCUE + ': painted ink alone taught no reading of real ink at this scale', True, level=0.); go('scrambled does better', dict(SO=0, NO=.06), NOCUE, True, level=.1); go('painted better, but both below chance', dict(SO=.06, NO=0), 'INCONCLUSIVE', True, level=-.12); go('too noisy to say', dict(SO=.02, NO=0), 'INCONCLUSIVE', True, run=.5, sc=.25, level=.1)
    def no(t, f):
        try: f(); x = False
        except AssertionError as e: x = 'REFUSED' in str(e)
        ok(f'refused: {t}', x)
    W = W1(dict(SO=0, NO=0), 2); X = dict(W); X.pop(('SO', '0A', 0, 2)); rd = lambda n, R, **o: F.read('SO', dump(f'{D}/{n}', R, **o), SPf, out=q.append); no('a missing run', lambda: rd('m1', X)); no('smoke runs', lambda: rd('m2', W, dry=True)); no('other steps', lambda: rd('m3', W, steps=9600)); no("A's trainer instead of main4so", lambda: rd('m4', W, code=__import__('main4').code())); no('five seeds', lambda: rd('m5', W1(dict(SO=0, NO=0), 2, seeds=(1, 2, 3, 4, 5))))
    import subprocess; c = lambda *x: subprocess.run([sys.executable, '-B', f'{HERE}/read4so.py', *x], capture_output=True, text=True).returncode != 0; ok('refused: a second read into the same file', c('read', 'SO', f'{D}/painted teaches', SPf, f'{D}/painted teaches.json')); ok('refused: part A, and a blind step', c('read', 'A', D, SPf, f'{D}/x.json') and c('blind', 'SO', D, SPf, f'{D}/x.json'))
    print('ALL', k[0], 'TESTS PASSED | read4so', A.md5f(f'{HERE}/read4so.py'), '| main4so', A.md5f(f'{HERE}/main4so.py'))
