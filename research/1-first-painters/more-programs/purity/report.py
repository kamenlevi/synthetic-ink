"""lab purity report.py: PURITY_RESULT.txt / .json from the simulation and real-letter outputs, plus the hand-written NARRATIVE.json (answer, implication, untestable).
"""
import json, hashlib, os, glob, time
import numpy as np
H = 'LABS/LAB_PURITY_0211'; md5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
J = lambda p: json.load(open(f'{H}/{p}')) if os.path.exists(f'{H}/{p}') else None
SL, SB, RE, R1, R31, NA = J('out/SIM_loose.json'), J('out/SIM_blank.json'), J('out/REAL.json'), J('out/REAL_v1.json'), J('out/REAL_v3_on_v1letters.json'), J('NARRATIVE.json')
AA, AB, AC = J('audit/AUDIT_A.json'), J('audit/AUDIT_B.json'), J('audit/AUDIT_C.json')
BAR = .92; L = []; P = L.append; f2 = lambda x: '  n/a' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:5.2f}'
def bar(rows, key, pool):
    """E0 coverage >= .92 in every cell / group / pi -> (pass, worst row)"""
    e0 = [r for r in rows if r['kind'] == 'E0' and r['pi'] > 0]
    if not e0: return None, None
    w = min(e0, key=lambda r: r[key]); return all(r[key] >= BAR for r in e0), w
out = dict(what='lab purity: share pi of teacher letters (per strength bin) that is not ink; the painter lab HARD_PROBLEMS 3. Report-only.', made=time.strftime('%Y-%m-%d %H:%M:%S'))
if NA: out['narrative'] = NA
# ---- simulation
sim = {}
for pool, S in (('loose', SL), ('blank', SB)):
    if not S: continue
    sim[pool] = dict(info=S['info'], code_md5=S['code_md5'], nsim=S['nsim'], B=S['B'], rows=S['rows'])
    for key in ('UB_H_cover', 'UB_L_cover', 'UB_S_cover', 'UB_LS_cover', 'MOM_cover90'):
        ok, w = bar(S['rows'], key, pool); sim[pool][f'bar_{key}'] = dict(passes=ok, worst=None if w is None else {k: w[k] for k in ('cell', 'group', 'pi', key)})
out['simulation'] = sim
P('=' * 100); P('lab purity  PURITY_RESULT  (report-only; ' + out['made'] + ')'); P('=' * 100)
if NA:
    for k in ('answer', 'why_not_identifiable', 'comparison_0139', 'assumptions', 'implication_068', 'untestable', 'next', 'versions'):
        if k in NA: P(''); P(k.upper().replace('_', ' ') + ':'); [P('  ' + x) for x in (NA[k] if isinstance(NA[k], list) else [NA[k]])]
P(''); P('-' * 100); P('1. SIMULATION COVERAGE (semi-synthetic: mid+strong letters = ink; share pi replaced by the same outline at one of its own placements)')
P('   bar (PREREG + A1): one-sided 95 % bound covers the true pi in >= 92 % of 200 sets, E0 (random errors), every cell / group / pi. E1 CT-correlated, E2 text-correlated, E3 both = damage, no bar.')
for pool in ('loose', 'blank'):
    if pool not in sim: continue
    S = sim[pool]; P(f'   pool {pool} (' + ('primary for UB-H / UB-L / UB-LS / MOM' if pool == 'loose' else 'for UB-S: errors drawn from blank placements, CT-eligible letters only') + '): ' + '; '.join(f"{k[4:-6]} {'PASS' if v['passes'] else 'FAIL'} (worst {v['worst']})" for k, v in S.items() if k.startswith('bar_') and v['passes'] is not None))
    P(f"   {'cell':4s} {'group':9s} {'n':>4s} {'C':>3s} {'pi':>4s} {'kind':4s} | {'UB_H cov':>8s} {'mean':>5s} | {'UB_L cov':>8s} {'mean':>5s} | {'UB_S cov':>8s} | {'UB_LS cov':>9s} | {'MOM90 cov':>9s} {'med':>5s} | {'minpt_H-pi':>10s}")
    for r in S['rows']:
        P(f"   {r['cell']:4s} {r['group'][:9]:9s} {r['n']:4d} {r['clusters']:3d} {r['pi']:4.2f} {r['kind']:4s} | {r.get('UB_H_cover', float('nan')):8.3f} {r.get('UB_H_mean', float('nan')):5.2f} | {r['UB_L_cover']:8.3f} {r['UB_L_mean']:5.2f} | {r['UB_S_cover']:8.3f} | {r['UB_LS_cover']:9.3f} | {r['MOM_cover90']:9.3f} {r['MOM_median']:5.2f} | {r.get('UB_H_minpoint_bias', float('nan')):10.3f}")
# ---- real
def line(nm, o):
    if 'UB_L' not in o: P(f'   {nm:24s} n {o.get("n")}: {o.get("note", "")}'); return
    h, l = o.get('UB_H', {}), o['UB_L']
    if h and not any(np.isfinite(x) for x in h.get('points', [])): h = dict(h, ub=None)   # no band statistic in this run (v1): n/a, not 1.00
    P(f"   {nm:24s} n {o['n']:4d} (CT {o['n_S']:4d}) C {o['clusters']:3d} | UB_H {f2(h.get('ub'))} pts {' '.join(f2(x) for x in h.get('points', []))} | UB_L {f2(l['ub'])} pts {' '.join(f2(x) for x in l['points'])} | UB_S {f2(o['UB_S']['ub'])} UB_LS {f2(o['UB_LS']['ub'])} | MOM {f2(o['MOM']['point'])} [{f2(o['MOM']['lo90'])},{f2(o['MOM']['hi90'])}] | CT AUC {f2(o['CT_unitAUC_vs_blank'])} | R AUC {f2((o.get('R_desc') or {}).get('unitAUC_vs_blank'))}")
    lbs = o['LB_L']; P('      LB-L | B(q) at d=96: ' + '; '.join(f"{k}: {f2(v['lb'])} (pt {f2(v['point'])})" for k, v in lbs.items()) + f"  [P(L>96) {f2(o['far96'])} vs null {f2(o['null_far96'])}]")
for tag, R in (('2. PI PER SCROLL x CELL (HALF) x BIN, v3 (ridge outlines + same-line band); UB = one-sided 95 % upper bound under A_L (UB-H = the result line, A1; UB-L printed too); pts = ratio points (min = biased low); MOM FAILS the simulation bar: printed, not usable', RE),
               ('3. CHECK: v1 letters only (whole outlines kept by the pre-registered rule), v3 statistics', R31), ('4. CHECK: v1 statistics (whole outlines), its own kept letters', R1)):
    if not R: continue
    P(''); P('-' * 100); P(tag)
    for k, v in R['per_cell'].items():
        for b in ('faint', 'mid', 'strong'): line(f'{k} {b}', v[b])
        for c in ('indep_null', 'indep_strong'):
            if c in v: P(f"      {c}: r {f2(v[c]['r'])} [{f2(v[c]['lo95'])}, {f2(v[c]['hi95'])}] n {v[c]['n']}")
    P('   POOLED (report-only):')
    for k, v in R['pooled'].items():
        for b in ('faint', 'mid', 'strong'): line(f'{k} {b}', v[b])
    P('   letters per group (all / dropped < 10 loose placements / not in CT estimators): ' + json.dumps(R['dropped']))
out['real_v3'] = RE; out['check_v3_on_v1_letters'] = R31; out['check_v1'] = R1
if AB or AC:
    P(''); P('-' * 100); P('5. AUDIT AFTER THE SURPRISE (POST HOC, REPORT-ONLY; code audit.py / audit_b.py / audit_c.py, written after the faint numbers were read)')
    if AA:
        P('   A. touching share (ridge within 10 px of mid/strong ink) and empty-band share, letters vs their own placements:')
        for k, v in AA.items():
            if not k.startswith('windows'): P(f"      {k:24s} n {v['n']:4d} | touching {v['share_L_lt10']:.2f} (placements {v['null_share_L_lt10']:.2f}) | empty band {v['share_H0']:.2f} (placements {v['null_share_H0']:.2f}) | median L {v['L_q10_25_50_75_90'][2]:5.0f} (placements {v['nullL_q'][2]:5.0f})")
    if AB:
        P('   B. letters NOT touching mid/strong ink (L >= 10) vs their placements with L >= 10: ratio of shares, cluster bootstrap 95 % (power of the view beyond adjacency):')
        for k, v in AB.items(): P(f"      {k:26s} n {v['n_nonadjacent']:4d} of {v['n_all']:4d} | far > 96 px ratio {v['far96']['point']:.2f} [{v['far96']['lo95']:.2f}, {v['far96']['hi95']:.2f}] | empty band ratio {v['H0']['point']:.2f} [{v['H0']['lo95']:.2f}, {v['H0']['hi95']:.2f}] C {v['H0']['clusters']}")
    if AC:
        P('   C. mixture reading of the band, pi = (r_faint - r_ref) / (1 - r_ref), joint cluster bootstrap 90 % (assumes faint ink is on lines like the reference bin; untestable):')
        for k, v in AC.items(): P(f"      {k:42s} r faint {v['r']['faint']:.2f} mid {v['r']['mid']:.2f} strong {v['r']['strong']:.2f} | like mid {v['pi_if_faint_ink_like_mid']['point']:+.2f} [{v['pi_if_faint_ink_like_mid']['lo90']:+.2f}, {v['pi_if_faint_ink_like_mid']['hi90']:+.2f}] | like strong {v['pi_if_faint_ink_like_strong']['point']:+.2f} [{v['pi_if_faint_ink_like_strong']['lo90']:+.2f}, {v['pi_if_faint_ink_like_strong']['hi90']:+.2f}]")
out['audit_posthoc'] = dict(note='post hoc, report-only, unproven: written after the faint numbers were read', A=AA, B=AB, C=AC)
files = sorted(glob.glob(f'{H}/code/*.py')) + [f'{H}/{p}' for p in ('INPUTS.txt', 'PREREG.md', 'PREREG_ADDENDUM_A1.md', 'DEVIATIONS.md')] + sorted(glob.glob(f'{H}/out/*.json')) + sorted(glob.glob(f'{H}/audit/*.json')) + [f'{H}/NARRATIVE.json'] + sorted(glob.glob(f'{H}/out/ridgeH/*.npz')) + sorted(glob.glob(f'{H}/out/feat_*.npz'))
out['md5'] = {os.path.relpath(p, H): md5(p) for p in files if os.path.exists(p) and not p.endswith('PURITY_RESULT.json')}
out['replay'] = ['cd LABS/LAB_PURITY_0211; P=python; export OMP_NUM_THREADS=2',
                 'for c in 1A 1B 0B; do nice -n 17 taskpolicy -b $P -I -B code/feat.py $c out/ridgeH/feat_$c.npz --outline ridge; done',
                 'for c in 1A 1B 0B; do nice -n 17 taskpolicy -b $P -I -B code/feat.py $c out/feat_$c.npz; done   # v1 (interior; feat.py v1 copy in logs/ for byte-exact v1, values identical)',
                 'nice -n 17 taskpolicy -b $P -I -B code/sim.py out/SIM_loose.json --feat out/ridgeH --cells 1A,1B,0B --nsim 200 --B 400 --pool loose',
                 'nice -n 17 taskpolicy -b $P -I -B code/sim.py out/SIM_blank.json --feat out/ridgeH --cells 1A,1B,0B --nsim 200 --B 400 --pool blank',
                 'nice -n 17 taskpolicy -b $P -I -B code/real.py out/REAL.json --feat out/ridgeH --B 2000',
                 'nice -n 17 taskpolicy -b $P -I -B code/real.py out/REAL_v3_on_v1letters.json --feat out/ridgeH --restrict out --B 2000',
                 'nice -n 17 taskpolicy -b $P -I -B code/real.py out/REAL_v1.json --feat out --B 2000',
                 'nice -n 17 taskpolicy -b $P -I -B code/audit.py out/ridgeH audit/AUDIT_A.json; nice -n 17 taskpolicy -b $P -I -B code/audit_b.py out/ridgeH audit/AUDIT_B.json; nice -n 17 taskpolicy -b $P -I -B code/audit_c.py out/ridgeH audit/AUDIT_C.json   # post hoc',
                 'nice -n 17 taskpolicy -b $P -I -B code/report.py']
P(''); P('-' * 100); P('MD5'); [P(f'   {v}  {k}') for k, v in out['md5'].items()]; P('REPLAY'); [P('   ' + x) for x in out['replay']]
open(f'{H}/PURITY_RESULT.txt', 'w').write('\n'.join(L) + '\n'); json.dump(out, open(f'{H}/PURITY_RESULT.json', 'w'), indent=1)
print('WROTE PURITY_RESULT.txt', md5(f'{H}/PURITY_RESULT.txt'), 'PURITY_RESULT.json', md5(f'{H}/PURITY_RESULT.json'))
