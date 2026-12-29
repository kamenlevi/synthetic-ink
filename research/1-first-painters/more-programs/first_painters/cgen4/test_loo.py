"""Mechanics of the LOO-group pass and --purge-source (text of obs_v5f.py), on REAL / blank dev rows only (mix_dev3 rows; every generator row dropped on load).
1. scores of cgen fold k do not depend on fold 1 - k, nor on the group's own rows; a wrong fold is refused. 2. purge: the synthetic crop of group g with a letter from h is scored the same whatever happens to any
training row with background or source in g or h; real crops of g ignore rows with a source in g; no-source data gives the same scores with the switch on and off.
3. EMULATION (report-only, real ink crops; no generator output): a perfect letter copy. Each 'synthetic' is a real crop of group h, used as if planted in group g of the same fold. Nothing distinguishes it from
real ink, so a fair real-vs-synthetic judge reads .50; below .50 = the read flatters. 40 random assignments."""
import json, types, numpy as np; from scipy.stats import rankdata
S = 'LABS/first_painters/'; src = open(f'{S}/code/obs_v5f.py').read(); FJ = json.load(open(f'{S}/data/cgen4/pack_v1/FOLDS.json')); FO = FJ['fold_of_segment']; GP = {s: g for g, v in FJ['groups'].items() for s in v}
RB = [r for r in json.load(open(f'{S}/data/obs_dev/mix_dev3.rows.json'))['rows'] if r['kind'] in ('real', 'blank')]; B = ('faint', 'mid', 'strong')
def env(rows, purge, flip=None):
    G = dict(np=np, rankdata=rankdata, LAM=1e-2, SHRINK=.1, BINS=B, FJ_FOLD=FO, GROUP=GP, SEGS=sorted({r['seg'] for r in rows}), A=types.SimpleNamespace(purge_source=purge), data=[dict(r, fold=FO[r['seg']] ^ (r['seg'] == flip)) for r in rows])
    exec(compile(src[src.index('def weights(ds):'):src.index('BOOT_SEGS = sorted(')], 'obs_v5f', 'exec'), G); return G
def fit_of(G): return lambda *a: G['fit_lr'](*a, lam=1. / len(a[2]))
F = np.array([r['a3'] for r in RB], float); G = env(RB, False); f = fit_of(G); base = G['run_loo'](F, f, 'pc'); gr, fo = G['GRPA'], G['FOLDA']; assert np.array_equal(env(RB, True)['run_loo'](F, f, 'pc', True), base)
for k in (0, 1): Q = F.copy(); Q[fo != k] = np.random.default_rng(1).normal(size=Q[fo != k].shape) * 50; s = G['run_loo'](Q, f, 'pc'); assert np.array_equal(s[fo == k], base[fo == k]) and not np.array_equal(s[fo != k], base[fo != k])
for g in sorted(set(gr.tolist())): i = np.nonzero(gr == g)[0]; Q = F.copy(); Q[i[0]] += 99; assert np.array_equal(G['run_loo'](Q, f, 'pc')[i[1:]], base[i[1:]])
try: env(RB, False, RB[0]['seg'])['run_loo'](F, f, 'pc')
except AssertionError as e: print('wrong fold refused:', e)
else: raise SystemExit('a wrong fold was accepted')
reals = [r for r in RB if r['kind'] == 'real']; res = {(p, st): [] for p in ('off', 'on') for st in B}; al = {st: [] for st in B}; left = None
def plant(rng):
    out = []
    for r in reals:                                                                      # one copy per real crop, same bin, as a real round: background = r's group, letter = another real crop of the fold
        c = [q for q in reals if q['st'] == r['st'] and FO[q['seg']] == FO[r['seg']]]; q = c[int(rng.integers(len(c)))]; out.append(dict(r, kind='synth', a3=q['a3'], cho=q['cho'], _srcs=[q['seg']], src_seg=q['seg']))
    return reals + out
for d in range(40):
    rows = plant(np.random.default_rng([7, d])); F = np.array([r['a3'] for r in rows], float); E = {p: env(rows, p == 'on') for p in ('off', 'on')}; sc = {p: E[p]['run_loo'](F, fit_of(E[p]), 'rs', p == 'on') for p in E}; sa = E['off']['run_obs'](F, fit_of(E['off']), 'rs')
    K, ST, SG, GR = (E['on'][k] for k in ('KIND', 'ST', 'SRCG', 'GRPA'))
    for st in B:
        for p in E: ok = ~np.isnan(sc[p]) & (ST == st); res[p, st].append(E[p]['auc'](sc[p][ok & (K == 'real')], sc[p][ok & (K == 'synth')]))
        al[st].append(E['off']['auc'](sa[(ST == st) & (K == 'real')], sa[(ST == st) & (K == 'synth')]))
    if d == 0:
        n = 0
        for i in np.nonzero(K == 'synth')[0][::23]:
            bad = {GR[i]} | set(SG[i]); Q = F.copy(); j = np.array([bool(({GR[m]} | SG[m]) & bad) and m != i for m in range(len(rows))]); Q[j] += np.random.default_rng(i).normal(size=Q[j].shape) * 99; s = E['on']['run_loo'](Q, fit_of(E['on']), 'rs', True); assert s[i] == sc['on'][i] or (np.isnan(s[i]) and np.isnan(sc['on'][i])); n += 1
        for i in np.nonzero(K == 'real')[0][::29]:
            j = np.array([GR[i] in SG[m] for m in range(len(rows))]); Q = F.copy(); Q[j] += 99; s = E['on']['run_loo'](Q, fit_of(E['on']), 'rs', True); assert s[i] == sc['on'][i] or np.isnan(sc['on'][i]); n += 1
        print('PURGE_OK:', n, 'crops do not depend on any training row that shares a group or letter;', 'unscored', E['on']['LOO_MISS']['loo_purged']['rs'])
print('EMULATION (perfect letter copies of real ink; a fair judge reads .500). mean real-vs-copy AUC over 40 draws, sd:')
for st in B: print(f'  {st:6s} aligned {np.mean(al[st]):.3f} ({np.std(al[st]):.3f}) | LOO-group, purge off {np.mean(res["off", st]):.3f} ({np.std(res["off", st]):.3f}) | purge on {np.mean(res["on", st]):.3f} ({np.std(res["on", st]):.3f})')
