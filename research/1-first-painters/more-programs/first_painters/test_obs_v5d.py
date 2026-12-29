""""""
import ast, hashlib, json, os, sys, zlib, numpy as np
from scipy.stats import rankdata
SRC = 'LABS/first_painters/code/obs_v5d.py'; src = open(SRC).read(); want = {'auc', 'raw_cue', 'run_obs', 'fit_lr', 'weights', 'decide', 'crit_a_tost', 'crit_c'}
G = dict(np=np, rankdata=rankdata, LAM=1e-2, BINS=('faint', 'mid', 'strong'), TOST_MARGIN=.10, EQ_MARGIN=.05, RS_MAX=.58, CUE_MAX=.60, FLOOR_LO=.60, PC_MIN=.85)
exec('\n'.join(ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in want), G)
bad = 0
def check(name, ok):
    global bad; bad += not ok; print('ok  ' if ok else 'FAIL', name)
sym = lambda a: max(a, 1 - a)
def brute(p, n): return float(np.mean((p[:, None] > n[None]) + .5 * (p[:, None] == n[None])))
# training is pooled over bins: the faint bin (many crops) can set opposite directions in the two folds for the strong bin
def case(strong, faint, ns=60, nf=400):
    r = np.random.default_rng(0); x, k, f, b = [], [], [], []
    for fold in (0, 1):
        for st, d, m in (('strong', strong[fold], ns), ('faint', faint[fold], nf)):
            for kind, mu in (('real', d), ('synth', 0.)): x += list(r.normal(mu, 1, m)); k += [kind] * m; f += [fold] * m; b += [st] * m
    x, k, f, b = map(np.array, (x, k, f, b)); G.update(data=[dict(st=u, kind=a) for u, a in zip(b, k)], KIND=k, FOLDA=f); sc = G['run_obs'](x[:, None], G['fit_lr'], 'rs')
    P, N = (b == 'strong') & (k == 'real'), (b == 'strong') & (k == 'synth'); return sym(G['auc'](sc[P], sc[N])), G['raw_cue'](x[P], x[N])[1]
cf, s = case((1.7, 1.7), (1., -1.)); print(f'     opposite fold directions, consistent effect (synthetic numbers): cross-fit sym {cf:.3f}, raw sym {s:.3f}')
check('opposite fold directions: cross-fit cancels, raw does not', s > .80 and cf < .65)
cf, s = case((1.7, 1.7), (1., 1.)); check('same fold directions: cross-fit ~ raw', abs(cf - s) < .03)
cf, s = case((1.7, -1.7), (0., 0.), nf=1); print(f'     known limit, effect sign differs by fold: cross-fit sym {cf:.3f}, raw sym {s:.3f}')
check('known limit: sign-flipping effect cancels in raw, not in cross-fit', s < .60 and cf > .80)
p, n = np.array([1., 2., np.nan, 2.]), np.array([2., 3., 5.])
a, s = G['raw_cue'](p, n); check('raw = pairwise AUC with ties, NaN dropped', np.isclose(a, brute(p[~np.isnan(p)], n)) and s == sym(a))
check('raw sym unchanged when the cue sign flips', np.isclose(G['raw_cue'](-p, -n)[1], s)); check('empty side = None', G['raw_cue'](p, np.array([])) == (None, None))
o = dict(pc_auc=.7, pc_ci95=dict(lo=.63, hi=.75), real_vs_syn_auc=.55, diff_syn_minus_real_vs_blank_ci90=dict(lo=-.08, hi=.09), diff_syn_minus_real_vs_blank_ci95=None)
S6 = ['bp_noise_ratio', 'empty_bins', 'edge_grad', 'hp_nps_slope', 'hp_nps_level', 'depth_of_max']; C5 = ['bp_noise_ratio', 'empty_bins', 'edge_grad', 'hp_nps', 'depth_of_max']
def dec(raw={}, cross={}, unsc={}, drop=None):
    G.update(OBS=dict(argus3_probe=dict(faint=o)), HAS_SYN=True, VETO=dict(faint=dict(veto=False, vetoed_by=[])), RAW_OUT={k: dict(faint=dict(auc_sym=raw.get(k, .55))) for k in S6},
             CUE_OUT={k: dict(faint=dict(auc_sym=cross.get(k, .55))) for k in C5 if k != drop}, CF_UNSC={k: dict(faint=unsc.get(k, 0)) for k in C5})
    r = G['decide']('faint'); c = r['criteria']['c']; return r['decision'], c['ok'], c['status'], c, r['reason']
check('both ok -> PASS', dec()[:3] == ('PASS', True, 'PASS')); check('exactly .60 -> PASS', dec({'empty_bins': .60}, {'empty_bins': .60})[0] == 'PASS')
for k in S6: check(f'raw bad, cross-fit ok -> FAIL ({k})', dec({k: .61})[:3] == ('FAIL', False, 'FAIL'))
for k in C5: check(f'raw ok, cross-fit bad -> FAIL ({k})', dec({}, {k: .61})[:3] == ('FAIL', False, 'FAIL'))
check('hp_nps cross-fit applied to both scalars', dec({}, {'hp_nps': .61})[3]['failing'] == ['hp_nps_slope: crossfit', 'hp_nps_level: crossfit'])
for n_, r in (('cross-fit None', dec({}, {'edge_grad': None})), ('cross-fit nan', dec({}, {'edge_grad': np.nan})), ('cross-fit cue absent', dec(drop='edge_grad')), ('raw None', dec({'edge_grad': None})), ('one fold unscored', dec(unsc={'edge_grad': 7}))):
    check(f'{n_} -> UNEVALUABLE with reason, no pass', r[:3] == (None, None, 'UNEVALUABLE') and 'edge_grad' in r[4])
r = dec({'empty_bins': .9}, {'edge_grad': None}); check('missing + another bad -> UNEVALUABLE, failing listed', r[:3] == (None, None, 'UNEVALUABLE') and r[3]['failing'] == ['empty_bins: raw'])
if len(sys.argv) > 2:
    R = json.load(open(sys.argv[1])); sp = os.path.join(os.path.dirname(sys.argv[1]), R['percrop_cues']['file']); P = json.load(open(sp)); D = json.load(open(sys.argv[2])); C = P['cues']
    check('sidecar md5 / row count = OUT', hashlib.md5(open(sp, 'rb').read()).hexdigest() == R['percrop_cues']['md5'] and len(P['rows']) == R['percrop_cues']['n_rows'])
    check('crops = raw_cues.py crops (byte md5)', P['crop_bytes_md5'] == D['md5'] == R['crop_set']['crop_bytes_md5'])
    key = lambda r: (r['kind'], r['uid'], r['ci']); val = lambda r: [np.nan if v is None else v for v in r['cue']]
    A, B = {key(r): val(r) for r in P['rows']}, {key(r): val(r) for r in D['rows']}
    check(f'per-crop values = raw_cues.py exactly ({len(A)} crops x {len(C)})', len(A) == len(P['rows']) and A.keys() == B.keys() and all(np.array_equal(A[k], B[k], equal_nan=True) for k in A))
    n_ = 0; okp = okd = True
    for j, c in enumerate(C):
        for st in G['BINS']:
            e = R['cues_raw_real_vs_synth'][c][st]
            for rows, w in ((P['rows'], 'p'), (D['rows'], 'd')):
                v = {k: np.array([val(r)[j] for r in rows if r['kind'] == k and r['st'] == st], float) for k in ('real', 'synth')}; v = {k: x[~np.isnan(x)] for k, x in v.items()}
                same = e['auc'] is None if not (len(v['real']) and len(v['synth'])) else np.isclose(brute(v['real'], v['synth']), e['auc'], atol=1e-12) and np.isclose(sym(e['auc']), e['auc_sym'], atol=1e-12)
                okp &= same or w == 'd'; okd &= same or w == 'p'; n_ += w == 'p' and e['auc'] is not None
    check(f'OUT raw AUCs recomputed from the sidecar ({n_} evaluable)', bool(okp) and n_ > 0); check('OUT raw AUCs recomputed from the raw_cues.py dump', bool(okd))
print('ALL OK' if not bad else f'{bad} FAILED'); sys.exit(bool(bad))
