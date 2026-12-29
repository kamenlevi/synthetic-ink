"""mk_ask.py: ASK_ROUND5.md = the text of ask_text.md plus the md5 of every file named; refuses if a file is missing"""
import hashlib, os, re, sys
H = 'LABS/loop_r5'; md = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
R = ['r5parent', 'r5page', 'r5ink', 'r5blank', 'r5pagefew'] + (['r5ink139'] if os.path.exists(f'{H}/VERSION_r5ink139.json') else [])
F = ['CANDIDATES_R5.tsv', 'ROUND5_DESIGN.md', 'the test page', 'the test page', 'the test page', 'the test page', 'the test page', 'dv.py', 'dv_measure.py', 'mk_dv.py', 'mkver.py', 'mk_tsv.py', 'ink_match.py', 'PEN.json', 'STOCK47.json'] + [f'tables/INK_{s}.json' for s in 'AB'] + [f'VERSION_{n}.json' for n in R] + [f'dials/DIALS_{s}_{n}.json' for n in R for s in 'AB'] + [f'logs/identity_r5_{p}_{s}.log' for p in ('page', 'look') for s in 'AB'] + ['tests/identity_r5.py', 'tests/t0pre.py', 'tests/run_ab.zsh', 'tests/fit_page.py', 'the test page', 'present_r5.py', 'tests/fit_pen3.py', 'logs/fit_pen3_A.log', 'logs/fit_pen3_B.log', 'tests/identity_r5_look.py', 'tests/count_page.py', 'logs/count_page_A_final.log', 'logs/count_page_B_final.log', 'skeptic/SKEPTIC_R5.md']
miss = [f for f in F if not os.path.exists(f'{H}/{f}')]; draft = '--draft' in sys.argv
if miss and not draft: sys.exit(f'missing: {miss}')
open(f'{H}/ASK_ROUND5{"_DRAFT" if draft else ""}.md', 'w').write(open(f'{H}/ask_text.md').read().rstrip() + '\n\n## Files (' + H + '/)\n' + '\n'.join(f'- {md(f"{H}/{f}")} {f}' if f not in miss else f'- PENDING {f}' for f in F) + '\n'); print(len(F), 'files,', len(miss), 'missing', miss)
