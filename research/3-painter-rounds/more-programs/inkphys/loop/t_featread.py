"""featread.py on the rehearsal (real letters) must give round.py's own feature numbers, READ c10b2170; and refuse the round without the judge's line"""
import sys, os, subprocess; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
a = json.load(open(f'{HERE}/mock1/READ_near_same.json')); b = json.load(open(f'{HERE}/mock1/FEATREAD.json')); bad = []
for k, c in b['cells'].items(): bad += [(k, q) for q in ('auc', 'lo', 'hi', 'se', 'seeds', 'real_vs_real') if c[q] != a['cells'][k][q]] + ([(k, 'word')] if c['before'] != a['cells'][k]['word'] else [])
bad += [k for k, d in b['ON_minus_OFF'].items() if d != a['ON_minus_OFF'][k]] + [v for v in ('near', 'same') if [(q['group'], q['score']) for q in b[f'RANK {v}']] != [(q['group'], q['score']) for q in a[f'RANK {v}']]]
p = subprocess.run([sys.executable, '-I', '-B', f'{HERE}/featread.py', 'f1', 'v2,v4ro1'], capture_output=True, text=True); shut = p.returncode != 0 and not os.path.exists(f'{HERE}/f1/FEATREAD.json') and 'AUC' not in p.stdout
print('different:', bad, '| round refused without the judge:', shut); print('TEST', 'PASS' if not bad and shut else 'FAIL')
