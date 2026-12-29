"""Code paths a dry run does not reach, with INVENTED numbers: flags, strong's fail-safe and printing in obs_v5f.py, and the verdict rule of twin_eval_v2.py. No real score is read into a verdict or printed."""
import json, subprocess, sys, copy, numpy as np, tempfile, os, hashlib, io, contextlib
S = 'LABS/first_painters/'; src = open(f'{S}/code/obs_v5f.py').read(); blk = src[src.index('FLAGS = None\n'):src.index('def side(ds):\n')]; B = ('faint', 'mid', 'strong'); P3 = ('aligned', 'loo_group', 'loo_purged'); U = 'UNEVALUABLE = NOT PASSED'
def run(al, pur, rule='original R1', verdict='PASS', pc=.9, cho=(.5, .5), ns=20, scored=20, real=9, loo=(.5, .5, .5)):
    q = lambda v, c: dict(pc_auc=c, real_vs_syn_auc=v, pc_auc_per_fold={0: c, 1: None}, real_vs_syn_auc_per_fold={0: v, 1: v}); R = dict(aligned=al, loo_group=loo, loo_purged=pur); C = dict(aligned=.5, loo_group=cho[0], loo_purged=cho[1])
    P = {p: dict(observers=dict(argus3_probe={st: q(R[p][i], pc) for i, st in enumerate(B)}, cho={st: q(.5, C[p]) for st in B}), cues_real_vs_synth=dict(edge_grad={st: dict(auc_sym=.5) for st in B})) for p in P3}
    n = lambda k: {st: (real if k == 'real' else scored) for st in B}; A = type('A', (), dict(dry=False, purge_source=True)); cnn = {st: dict(pc_auc=.8, real_vs_syn_auc=.7) for st in B}
    G = dict(np=np, json=json, BINS=B, GROUP={'a': 'A', 'b': 'B'}, SEGS=['a', 'b'], FOLD={'a': 0, 'b': 1}, PASSES=P, STRONG='loo_purged', HAS_SYN=True, MODE='synth', PASS_MAX=.6, RS_MAX=.58, PC_MIN=.85, SEC_PC_MIN=.85, COUNTS=dict(synth={st: ns for st in B}), LOO_MISS={'loo_group': {'rs': {}}, 'loo_purged': {'rs': {}}},
             LOO_LEFT={'loo_purged': {'rs': {k: {} for k in ('real', 'synth')}}}, SCORED={p: {o: {t: {k: n(k) for k in ('real', 'blank', 'synth')} for t in ('pc', 'rs')} for o in ('argus3_probe', 'cho')} for p in P3}, SC_KEEP={p: {('argus3_probe', 'rs'): np.array([.5, np.nan if p == 'loo_purged' else .4])} for p in P3},
             pair_auc=lambda sc, st, a, b, ok: .5, SRCG=[frozenset('B'), frozenset()], GRPA=np.array(['A', 'A'], object), KIND=np.array(['synth', 'real']), ST=np.array(['strong', 'strong']), data=[{}, {}], A=A, OBS=dict({o: {st: P['loo_purged' if st == 'strong' else 'aligned']['observers'][o][st] for st in B} for o in ('argus3_probe', 'cho')}, cnn_frozen=cnn),
             VERDICT={st: dict(rule=rule, verdict=verdict) for st in B}, PRIMARY={st: dict(verdict=verdict) for st in B}, SUBST={st: dict(best='argus3_probe', decision=verdict) for st in B})
    f = io.StringIO()
    with contextlib.redirect_stdout(f): exec(blk, G)
    json.dumps(G['PASSES'], default=str); return G['FLAGS'], G['VERDICT'], G['FAILSAFE'], f.getvalue(), G
N = 'near the threshold; the fold read may flatter'; mid = (.45, .45, .5)
assert run((.55, .49, .50), (.6, .6, .61))[0] == dict(faint=[N], mid=[], strong=['fold coupling']); assert run((.50, .60, .50), (.6, .6, .59))[0] == dict(faint=[N], mid=[N], strong=[]); assert run((.55, .55, .5), mid, verdict='ITERATE')[0] == dict(faint=[], mid=[], strong=[]); assert run((.49, .47, .5), mid, 'substitute')[0] == dict(faint=[N], mid=[], strong=[])
assert run(mid, (.5, .5, .5), loo=(.5, .5, .9))[0]['strong'] == [], 'the coupling note must compare PURGED with aligned'
r = run(mid, mid); assert r[2] == [] and r[1]['strong']['verdict'] == 'PASS' and '<- decides' in r[3] and 'CNN aligned' in r[3]; assert r[4]['PASSES']['common_scored_subset']['argus3_probe|rs']['strong']['n'] == dict(real=0, synth=1)
for kw, word in ((dict(pc=.84), 'positive control'), (dict(pc=None), 'positive control'), (dict(cho=(.9, .8)), 'takes CHO'), (dict(scored=17), '> 10 %'), (dict(real=0), 'no scored real'), (dict(scored=0), 'no scored synth')):
    r = run(mid, mid, **kw); assert r[1]['strong']['verdict'] == U and r[4]['PRIMARY']['strong']['verdict'] == U and r[4]['SUBST']['strong']['decision'] == U and any(word in w for w in r[2]), (kw, r[2]); assert r[1]['faint']['verdict'] == 'PASS'
assert run(mid, mid, scored=18)[2] == [] and run(mid, mid, cho=(.5, .4))[2] == []                # exactly 10 % is allowed; CHO that never reached its bar is not a drop
q = subprocess.run([sys.executable, '-I', f'{S}/code/obs_v5f.py', '--d1root', 'x', '--split-tag', 'x', '--out', 'x', '--pc-only', '--folds-json', 'x'], capture_output=True, text=True); assert q.returncode and 'REFUSED' in q.stderr, q.stderr[-300:]
D = f'{S}/data/cgen4/adapter_dry'; T, R, PL = (json.load(open(f'{D}/V_F_{k}.json')) for k in ('twin_purge', 'obs_purge', 'place')); d = tempfile.mkdtemp(); m5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest(); C = [f'{D}/DRY_fast_blank.json', f'{D}/DRY_fast_ink.json']
for X in (T, R): X['provenance']['dry'] = False
PL['head']['dry'] = False; json.dump(PL, open(f'{d}/p.json', 'w')); T['pair_lock']['placements_md5'] = m5(f'{d}/p.json')
for X in (T, R): open(f"{d}/{X['percrop_cues']['file']}", 'wb').write(open(f"{D}/{X['percrop_cues']['file']}", 'rb').read())
def ev(a, lo=.4, n=50, scored=None, pc=None, purge=True):                                      # a, scored: one value or (aligned, loo_group, loo_purged)
    a = a if isinstance(a, tuple) else (a,) * 3; sc = scored or (n,) * 3; t, r_ = copy.deepcopy(T), copy.deepcopy(R)
    for X in (t, r_):
        X['passes']['purge_source'] = purge
        for st in B:
            for p in P3: X['passes'][p]['observers']['argus3_probe'][st]['pc_auc'] = .9 if pc is None else pc; X['passes'][p]['observers']['cho'][st]['pc_auc'] = .5
    for st in B:
        t['crop_set']['counts']['synth'][st] = n
        for i, p in enumerate(P3):
            for o in ('argus3_probe', 'cho'): t['passes'][p]['observers'][o][st].update(syn_vs_blank_auc=a[i], syn_vs_blank_ci95=dict(lo=lo, hi=.9, n_valid=1000))
            t['passes'][p]['n_scored']['argus3_probe']['pc'].update(synth={**t['passes'][p]['n_scored']['argus3_probe']['pc']['synth'], st: sc[i]}); t['passes'][p]['n_scored']['argus3_probe']['pc']['real'][st] = t['passes'][p]['n_scored']['argus3_probe']['pc']['blank'][st] = 9
    for X in (t, r_):
        for o in ('argus3_probe', 'cho'):
            for st in B: X['observers'][o][st] = X['passes']['loo_purged' if st == 'strong' else 'aligned']['observers'][o][st]
    json.dump(t, open(f'{d}/t.json', 'w')); json.dump(r_, open(f'{d}/r.json', 'w')); q = subprocess.run([sys.executable, '-I', f'{S}/code/twin_eval_v2.py', f'{d}/t.json', f'{d}/r.json', *C, f'{d}/p.json', f'{d}/o.json'], capture_output=True, text=True)
    if q.returncode: return q.stderr
    b = json.load(open(f'{d}/o.json'))['bins']; return [b[st]['verdict'] for st in B], b['strong']['note'], b['strong']['unevaluable_why'], b['mid']['reads_less_like_ink_than_blank_REPORT_ONLY']
assert ev(.58, .5, 40)[0] == ['PASS'] * 3; assert ev(.59)[0] == ['FAIL'] * 3; assert ev(.57, .51)[0] == ['FAIL'] * 3; x = ev(.3); assert x[0] == ['PASS'] * 3 and x[3]; assert ev(.5, n=39)[0] == ['UNEVALUABLE'] * 2 + [U]
x = ev((.5, .7, .5)); assert x[0] == ['PASS', 'PASS', 'FAIL'] and 'letter shapes' in x[1]; x = ev((.5, .5, .7)); assert x[0][2] == 'FAIL' and x[1] is None; assert ev((.7, .5, .5))[0] == ['FAIL', 'FAIL', 'PASS']
assert ev(.5, n=60, scored=(60, 60, 53))[0] == ['PASS', 'PASS', U]; assert ev(.5, n=60, scored=(60, 60, 54))[0][2] == 'PASS'; assert ev(.5, n=41, scored=(41, 39, 41))[0][2] == U; assert ev(.5, pc=.8)[0][2] == U; assert 'REFUSED' in ev(.5, purge=False)
print('FLAGS_OK: labels; purged-vs-aligned coupling note; strong fail-safes a / b / c with no stand-in; twin gate on both reads, its note and its fail-safes; refusals (invented numbers)')
