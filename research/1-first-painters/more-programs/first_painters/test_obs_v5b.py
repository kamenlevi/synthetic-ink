"""Unit test of obs_v5b.py criterion (a) TOST + secondary veto + decide() on synthetic numbers (no data read). The functions are extracted from the
obs_v5.py source with ast and executed against stub globals (obs_v5 runs its pipeline at import, so it is not imported)."""
import ast, sys, numpy as np
SRC = sys.argv[1] if len(sys.argv) > 1 else 'LABS/first_painters/code/obs_v5b.py'
tree = ast.parse(open(SRC).read()); want = {'ci', 'ci90', 'crit_a_tost', 'decide', 'sec_veto'}
code = '\n'.join(ast.get_source_segment(open(SRC).read(), n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want)
consts = {}
for n in tree.body:   # the constant lines that define the thresholds
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Tuple) and any(getattr(e, 'id', '') in ('TOST_MARGIN', 'FLOOR_LO', 'PC_MIN', 'SEC_PC_MIN') for e in t.elts) or getattr(t, 'id', '') == 'PC_MIN' for t in n.targets):
        exec(compile(ast.Module([n], []), SRC, 'exec'), {}, consts)
G = dict(np=np, **consts); exec(code, G)
assert G['TOST_MARGIN'] == .10 and G['TOST_PCT'] == (5.0, 95.0) and G['EQ_MARGIN'] == .05 and G['RS_MAX'] == .58 and G['CUE_MAX'] == .60 and G['FLOOR_LO'] == .60
fails = 0
def check(name, got, exp):
    global fails; ok = got == exp; fails += not ok; print(('ok  ' if ok else 'FAIL'), name, got, '(expected', exp, ')')
# 1. crit_a_tost boundaries
T = G['crit_a_tost']
check('inside', T(dict(lo=-.09, hi=.09)), True); check('edges inclusive', T(dict(lo=-.10, hi=.10)), True)
check('hi out', T(dict(lo=-.02, hi=.101)), False); check('lo out', T(dict(lo=-.12, hi=.0)), False); check('not evaluable', T(None), None)
# 2. ci90 = 5/95 percentiles; a draw set whose 95 % CI exceeds +-.05 but whose 90 % CI is inside +-.10
rng = np.random.default_rng(0); d = rng.normal(.02, .04, 100000)
c90, c95 = G['ci90'](d), G['ci'](d)
check('ci90 lo ~ q05', round(c90['lo'], 3), round(float(np.percentile(d, 5)), 3)); check('ci90 hi ~ q95', round(c90['hi'], 3), round(float(np.percentile(d, 95)), 3))
check('90 % narrower than 95 %', c90['lo'] > c95['lo'] and c90['hi'] < c95['hi'], True)
check('TOST passes', T(c90), True); check('v4 +-.05 would fail', -.05 <= c95['lo'] and c95['hi'] <= .05, False)
check('ci90 ignores nan', G['ci90'](np.array([np.nan, .1, .2, .3]))['n_valid'], 3)
# 3. decide() with stub observers / cues
def obs(pc, lo, d90, d95, rs): return dict(pc_auc=pc, pc_ci95=dict(lo=lo, hi=pc + .05), real_vs_syn_auc=rs, diff_syn_minus_real_vs_blank_ci90=d90, diff_syn_minus_real_vs_blank_ci95=d95)
def run(o, cues=.55, has_syn=True, cho=None, cnn=None):
    OB = dict(argus3_probe=dict(faint=o), cho=dict(faint=cho or dict(o, pc_auc=.5)))
    if cnn: OB['cnn_frozen'] = dict(faint=cnn)
    G.update(OBS=OB, HAS_SYN=has_syn, CUE_OUT={'c1': dict(faint=dict(auc_sym=cues)), 'c2': dict(faint=dict(auc_sym=.51))})
    G['VETO'] = dict(faint=G['sec_veto']('faint')); return G['decide']('faint')
r = run(obs(.70, .63, dict(lo=-.08, hi=.09), dict(lo=-.10, hi=.11), .55))
check('PASS via TOST (v4 a would fail)', (r['decision'], r['criteria']['a']['ok'], r['criteria']['a_v4_report_only']['ok']), ('PASS', True, False))
check('triggered', r['substitute_triggered'], True)
r = run(obs(.70, .63, dict(lo=-.02, hi=.12), dict(lo=-.04, hi=.15), .55)); check('FAIL on (a) TOST', (r['decision'], r['criteria']['a']['ok']), ('FAIL', False))
r = run(obs(.70, .63, dict(lo=-.08, hi=.09), None, .59)); check('FAIL on (b) .59 > .58', (r['decision'], r['criteria']['b']['ok']), ('FAIL', False))
r = run(obs(.70, .63, dict(lo=-.08, hi=.09), None, .55), cues=.61); check('FAIL on (c) cue .61', (r['decision'], r['criteria']['c']['ok']), ('FAIL', False))
r = run(obs(.70, .59, dict(lo=-.01, hi=.01), None, .50)); check('UNJUDGEABLE floor lo .59', r['decision'], 'UNJUDGEABLE')
r = run(obs(.70, .63, None, None, .55)); check('BLOCKED when 90 % CI missing', (r['decision'], r['criteria']['a']['ok']), (None, None))
r = run(obs(.90, .85, dict(lo=-.08, hi=.09), None, .55)); check('PC >= .85: substitute not triggered', r['substitute_triggered'], False)
# 4. secondary veto (PAINTERS_FILEDS_1215.txt line 17 (1)): secondary PC >= .85 and its real-vs-synth > .70 -> FAIL
assert G['SEC_PC_MIN'] == .85 and G['SEC_RS_MAX'] == .70
good = obs(.70, .63, dict(lo=-.08, hi=.09), None, .55)
r = run(good, cho=dict(pc_auc=.86, real_vs_syn_auc=.71)); check('veto: cho PC .86, rs .71 -> FAIL', (r['decision'], r['secondary_veto']['vetoed_by']), ('FAIL', ['cho']))
r = run(good, cho=dict(pc_auc=.85, real_vs_syn_auc=.7001)); check('veto edge PC = .85 counts', r['decision'], 'FAIL')
r = run(good, cho=dict(good, pc_auc=.86, real_vs_syn_auc=.70)); check('no veto at rs = .70 (> .70 needed)', (r['secondary_veto']['veto'], r['reason'][:9] != 'secondary'), (False, True))
r = run(good, cho=dict(good, pc_auc=.84, real_vs_syn_auc=.95)); check('no veto when secondary PC .84', r['secondary_veto']['veto'], False)
r = run(good, cho=dict(good, pc_auc=.86, real_vs_syn_auc=.20)); check('one-sided: rs .20 no veto (sym .80 report-only)', (r['secondary_veto']['veto'], round(r['secondary_veto']['judges']['cho']['real_vs_syn_auc_sym_report_only'], 6)), (False, .8))
r = run(good, cnn=dict(pc_auc=.90, real_vs_syn_auc=.75)); check('veto by cnn_frozen', r['secondary_veto']['vetoed_by'], ['cnn_frozen'])
r = run(obs(.70, .55, dict(lo=-.01, hi=.01), None, .5), cho=dict(pc_auc=.86, real_vs_syn_auc=.80)); check('veto overrides UNJUDGEABLE floor', r['decision'], 'FAIL')
r = run(good, cho=dict(good, pc_auc=.86, real_vs_syn_auc=None)); check('secondary rs missing: no veto, flagged', (r['secondary_veto']['veto'], r['secondary_veto']['judges']['cho']['not_evaluable']), (False, True))
print('ALL OK' if not fails else f'{fails} FAILED'); sys.exit(1 if fails else 0)
