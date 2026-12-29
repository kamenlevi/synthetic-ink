"""lab finish: INDEP_RESULT.txt + .json for the independent check (md5s computed here, numbers read from dry/indep/INDEP_CHECK.json).
"""
import hashlib, json, os, sys, time
F = 'LABS/LAB_PURITY_0211/finish'; NX = 'LABS/first_painters/code/proxy4/next'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
FILES = ['code/indep59.py', 'code/cross_indep.py', 'code/place_part_mc.py', 'code/proof_to_indep.py', 'code/make_indep_result.py', 'INDEP_CHECK.md',
         'dry/indep/INDEP_CHECK.txt', 'dry/indep/INDEP_CHECK.json', 'dry/indep/PLACE_PART_MC.txt', 'dry/indep/P_ONCE.txt', 'dry/indep/PROOF_TO_INDEP_TEST.txt', 'logs/skeptic2/REVIEW.md', 'logs/skeptic2/sk2_exact.py', 'logs/skeptic2/sk2_exact.out',
         'code/finish_score.py', 'FINISH_RESULT.txt', 'INPUTS.txt']
FACT = {'proof3d.py': f'{NX}/proof3d.py', 'rule59.py': f'{NX}/rule59.py', 'away3d.py': f'{NX}/away3d.py'}
rows = json.load(open(f'{F}/dry/indep/INDEP_CHECK.json')); r1 = [r for r in rows if 'indep_vs_finish_ADDC' in r]; r3 = [r for r in r1 if 'proof3d_points' in r]
d1 = [r for r in rows if r['tag'] == 'D1'][0]; cue = [r for r in rows if r['tag'] == 'cue'][0]
S = dict(fixtures=len(r1), vs_proof3d=dict(points_max_abs=max(r['proof3d_points'] for r in r3), halfwidth_max_rel=max(abs(v) for r in r3 for v in r['proof3d_halfwidth_rel'].values()),
         power_max_abs=max(r['proof3d_power'] for r in r3), words_agree=f"{sum(r['word_agree'] for r in r3)} / {len(r3)}"),
         vs_rule59_away3d_way=dict(ADD_bounds_max_abs=max(r['indep_vs_finish_ADD'] for r in r1), ADDC_bounds_max_abs=max(r['indep_vs_finish_ADDC'] for r in r1), power_max_abs=max(r['power_diff'] for r in r1), eff_places_max_abs=max(r['me_diff'] for r in r1)),
         D1_refused_by_proof3d=d1['proof3d_refused'], D1_message=d1['proof3d_message'], cue_case=dict(finish=cue['finish_word'], proof3d=cue['proof3d_word'], difference='by design: proof3d covers (85) item 1; the cue line is cue3d.py'),
         words=[dict(fixture=r['label'], word91_indep=r['word91_indep'], word91_proof3d=r.get('proof3d_word')) for r in r1])
J = dict(what="lab finish independent check of the painter lab's (85) scorer (the lead change of task): indep59.py (independent, not blind) vs rule59 ADD/ADDC (away3d's step-1 way) and proof3d.py (filed step 2), on fixtures + training-half dummy readers only",
         when=time.strftime('%Y-%m-%d %H:%M:%S'), summary=S, skeptic=sys.argv[1], md5={f: md5f(f'{F}/{f}') for f in FILES if os.path.exists(f'{F}/{f}')}, factory_md5_read_only={k: md5f(v) for k, v in FACT.items()},
         not_covered=["proof3d's pooled line (cells reading different letters)", 'real readers / held-out letters (not opened)', "cue3d.py's cue-only line", "(90)'s side lines, same/other window split, m", 'away3d.py not executed (rule59 + its power formula compared)', 'independence not blind (rule59 / away3d read earlier today; 3 conventions equal the painter lab code)', 'no fixture within ~2 % of a word boundary (12/12 = weak evidence); 1-cell section B (ADD = ADDC); no shared-seed fixture (ADD-decides path)'],
         prediction='16:12 LEDGER: ADDC == rule59 to < 1e-9 MISSED (rule59 place part is a 2,000-draw redraw; gap <= 1.9e-3: a formula gap at few places + redraw noise; rule59 re-made exactly); ADD may differ: did not (same position convention in both, so not an independent check of (59)); proof3d points equal + half-widths ~3 %: MET',
         replay=['cd LABS/LAB_PURITY_0211/finish', 'zsh code/run_all_checks.sh', 'OMP_NUM_THREADS=2 nice -n 17 taskpolicy -b python -I -B code/cross_indep.py dry/indep_replay',
                 'OMP_NUM_THREADS=2 nice -n 17 taskpolicy -b python -I -B code/place_part_mc.py',
                 'the checker on real step-2 folders (LIST_ea1-only line, after proof3d\'s one reading): ... code/proof_to_indep.py <RP_DIR> <XS_DIR> [<RESULT.json>]'])
json.dump(J, open(f'{F}/INDEP_RESULT.json', 'w'), indent=1, default=float)
L = [f"lab finish INDEPENDENT CHECK RESULT ({J['when']}), report-only, fixtures + training-half dummy readers only", '',
     f"indep59.py {J['md5']['code/indep59.py']} (independent, NOT BLIND: no the painter lab code imported or copied; 3 conventions not in the fileds equal the painter lab's filed code: me/(me-1) with t(me-1), ADD's seeds matched by position, the power formula -> it checks the painter lab's ARITHMETIC, not its reading of the fileds)",
     f"vs proof3d.py {J['factory_md5_read_only']['proof3d.py'][:8]} (filed step 2, read-only), {S['fixtures']} fixtures: points <= {S['vs_proof3d']['points_max_abs']:.1e}, half-widths within {100 * S['vs_proof3d']['halfwidth_max_rel']:.1f} %, power within {S['vs_proof3d']['power_max_abs']:.3f}, (91) words agree {S['vs_proof3d']['words_agree']}",
     f"vs rule59.py {J['factory_md5_read_only']['rule59.py'][:8]} ADD / ADDC (away3d's step-1 way): bounds within {S['vs_rule59_away3d_way']['ADDC_bounds_max_abs']:.1e} (at 6.2 effective places a FORMULA gap: my closed-form place part runs up to 19-20 % below the exact 'places redrawn' variance, +2.2 % in half-width, ANTI-CONSERVATIVE; at 12-22 places within +-1 %, and rule59's 2,000-draw noise explains the away fixture, re-made exactly), power within {S['vs_rule59_away3d_way']['power_max_abs']:.3f}, effective places exact",
     f"D1 (unpaired seeds): proof3d {'REFUSED' if S['D1_refused_by_proof3d'] else 'ran'} ({S['D1_message']}); P read once: proof3d refuses a second read (dry/indep/P_ONCE.txt)",
     f"cue-only case: finish '{S['cue_case']['finish']}' | proof3d '{S['cue_case']['proof3d']}' -> named difference, by design", '', 'NOT COVERED: ' + '; '.join(J['not_covered']), '', 'PREDICTION: ' + J['prediction'], '',
     'CONSEQUENCE: at few places (LIST_ea1-only line, ~6 effective places) a word within ~2 % of its boundary is read from proof3d, not indep59.', '', 'SKEPTIC: ' + J['skeptic'], '', 'FILES (md5):'] + [f'  {k} {v}' for k, v in J['md5'].items()] + [f'  the painter lab (read-only) {k} {v}' for k, v in J['factory_md5_read_only'].items()] + ['', 'REPLAY:'] + [f'  {x}' for x in J['replay']]
open(f'{F}/INDEP_RESULT.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[:9]))
