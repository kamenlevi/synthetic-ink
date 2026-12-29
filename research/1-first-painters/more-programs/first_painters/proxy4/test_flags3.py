""""""
import contextlib, io, json, os, re, sys, tempfile, zipfile; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, a3data as A, real3, flags3 as F
SL = f'{A.S}/data/proxy4/LIST_ea1.json'; J = real3.sel(SL); W = sorted(J['windows']); cm = sorted({q['comp'] for q in J['windows'].values()}); ce = dict(zip(cm, np.random.default_rng(1).normal(0, .02, len(cm)))); NL = 12
def make(d, step, lev, drop=None, dry=False, noise=.05, fold=None):
    cells, seeds = real3.STEPS3[step]; k = 0
    for (n, a), v in lev.items():
        for c in cells:
            for s in seeds:
                k += 1; rg = np.random.default_rng([7, k]); u = np.repeat(np.arange(33), NL); tm = np.tile(np.r_[[100] * 6, [215] * 4, [240] * 2], 33).astype(float); x = np.array([.5 + (v if fold is None or J['windows'][W[i]]['fold'] == fold else 0) + ce[J['windows'][W[i]]['comp']] for i in u]) + rg.normal(0, noise, len(u)); nm = f'{step}__{n}__{a}__{c}__s{s}'
                if nm == drop: continue
                b = io.BytesIO(); np.savez(b, meta=json.dumps(dict(step=step, net=n, arm=a, cell=c, seed=s, steps=9600, dry=dry, sel=real3.SEL_MD5, split=J['split_md5'], code=real3.code(), device='made up')), wins=np.array(W), u_win=u, u_tmed=tm, u_auc=x, u_auc0=np.full(len(u), .5))
                with zipfile.ZipFile(f'{d}/{nm}.zip', 'w') as z: z.writestr(nm + '.npz', b.getvalue())
def go(step, lev, net, **k):
    with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as q: make(d, step, lev, **k); o = F.main(step, d, SL, net); t = open(f'{d}/FLAGS_{step}.json').read()
    return o, q.getvalue(), t
L = lambda s, s25, h, h25: {('S', 'R'): s, ('S', 'R25'): s25, ('HS', 'R'): h, ('HS', 'R25'): h25}
for lev, want, why in ((L(.30, .20, .10, .05), 'S', 'is above the margin and not'), (L(.12, .06, .10, .05), 'HS', 'is not above'), (L(.10, .05, .10, .05), 'HS', 'is not above'), (L(.30, .29, .10, .02), 'HS', 'less sensitive'), (L(.10, .02, .30, .20), 'HS', 'is not above')):
    o, p, t = go('c', lev, 'S'); assert o['pick'] == want and why in o['decided_by'] and o['margin'] >= .05, (lev, o)
print('OK 3c: S wins only above the margin and not less sensitive; ties, near ties and a better 3D stem all go to the 3D stem')
o, p, t = go('d', {('HS', 'R'): .20, ('HS', 'R25'): .10}, 'HS'); assert o['pooled']['flag'] == 'PASS' and o['fold0']['flag'] == o['fold1']['flag'] == F.RO, o
o, p2, t2 = go('d', {('HS', 'R'): 0., ('HS', 'R25'): -.08}, 'HS'); assert o['pooled']['reads_real_ink'] == 'FAIL' and o['pooled']['uses_more_ink'] == 'PASS' and o['pooled']['flag'] == 'FAIL'
o, p3, t3 = go('d', {('HS', 'R'): .20, ('HS', 'R25'): .20}, 'HS'); assert o['pooled']['reads_real_ink'] == 'PASS' and o['pooled']['flag'] == 'FAIL'
o, p4, t4 = go('d', {('HS', 'R'): .25, ('HS', 'R25'): .10}, 'HS', fold=1); assert all(o[f][k] == F.RO for f in ('fold0', 'fold1') for k in ('flag', 'reads_real_ink', 'uses_more_ink')); print('OK 3d: PASS, too low a level and no use of more ink are told apart; the folds print no pass and no fail')
o, _, _ = go('d2', {('HL', 'R'): .20, ('HL', 'R25'): .10}, 'HL'); assert o['pooled']['flag'] == 'PASS'
KEY = {'step', 'result', 'bars', 'runs', 'steps', 'devices', 'code', 'sealed'}; OKC = {'pick', 'margin', 'margin_is', 'decided_by'}; OKD = {'reads_real_ink', 'uses_more_ink', 'se_level', 'mde_level', 'se_more', 'mde_more', 'flag'}
assert set(json.loads(t)) == KEY and set(json.loads(t)['result']) <= OKC | {'pooled', 'fold0', 'fold1'}; assert all(set(v) == OKD for v in json.loads(t2)['result'].values()); assert all(not re.search(r'\b(AUC|lb|lower bound|level [+-]?\d)', x) for x in (p, p2, p3, p4)); print('OK blind: only the allowed fields are printed and written')
for k, why in ((dict(drop='d__HS__R__0B__s11'), 'missing'), (dict(dry=True), 'smoke')):
    try: go('d', {('HS', 'R'): .2, ('HS', 'R25'): .1}, 'HS', **k); raise SystemExit('NOT REFUSED')
    except AssertionError as e: assert why in str(e), e
print('OK refused: a missing run, a smoke run')
