"""lab finish: fill FINAL.md's independent-check placeholders (time, skeptic verdict) and add the check's files with md5s computed here.
"""
import hashlib, sys, time
F = 'LABS/LAB_PURITY_0211/finish'; md5f = lambda p: hashlib.md5(open(f'{F}/{p}', 'rb').read()).hexdigest()
s = open(f'{F}/FINAL.md').read(); assert 'SKEPTIC2_TIME' in s, 'already finalized'
s = s.replace('SKEPTIC2_TIME', time.strftime('%H:%M:%S')).replace('SKEPTIC2_VERDICT', sys.argv[1])
NEW = ['INDEP_CHECK.md', 'INDEP_RESULT.txt', 'INDEP_RESULT.json', 'code/indep59.py', 'code/cross_indep.py', 'code/place_part_mc.py', 'code/proof_to_indep.py', 'code/make_indep_result.py', 'code/finalize_indep.py',
       'dry/indep/INDEP_CHECK.txt', 'dry/indep/INDEP_CHECK.json', 'dry/indep/PLACE_PART_MC.txt', 'dry/indep/P_ONCE.txt', 'dry/indep/PROOF_TO_INDEP_TEST.txt', 'logs/skeptic2/REVIEW.md']
block = '- Independent check (after 16:07):\n' + '\n'.join(f'  - `{p}` {md5f(p)}' for p in NEW) + '\n  - Replay: see INDEP_CHECK.md, Replay (run_all_checks.sh, then code/cross_indep.py and code/place_part_mc.py).\n'
a = '- `logs/LEDGER.txt` (running log, not pinned)\n'; assert s.count(a) == 1; s = s.replace(a, a + block)
open(f'{F}/FINAL.md', 'w').write(s); print('FINAL.md', md5f('FINAL.md'))
