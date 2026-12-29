"""mkpod_real1s.py (lab scale128): writes pod_real1s.py from pod_big1.py, which the checker and the checker have passed, by exact replacements. What changes: the job's name and the readers that are mapped. Stops if pod_big1.py changed or a line isn't found once."""
import os, sys, hashlib
H = os.path.dirname(os.path.abspath(__file__)); s = open(f'{H}/pod_big1.py').read(); hashlib.md5(s.encode()).hexdigest() == '8e9b4649265fb0ad79031b71a0243d35' or sys.exit('REFUSED: pod_big1.py changed')
def sub(a, b, n=1):
    global s
    s.count(a) == n or sys.exit(f'REFUSED: {s.count(a)} times instead of {n}: {a[:70]}'); s = s.replace(a, b)
a = s.index('"""'); b = s.index('"""', a + 3) + 3
s = s[:a] + '''"""pod_real1s.py KIT OUT MAX_MINUTES MANIFEST_MD5 NAME: REAL1's CANDIDATE RALLP AGAIN WITH THE LETTER LABELS OF PHerc0139 AND 0814 MOVED ONTO THE INK, ON A RENTED GPU (lab scale128, the test page, the judge's the test rules). One machine trains all three starts side by side (NAME = real1s).
Made by mkpod_real1s.py from pod_big1.py 8e9b4649. When the training has ended and its weights lie in OUT with their md5s printed, and only then, look.zip and nine.zip are unpacked and bigmap.py, a second program, maps whole windows with the three new readers and, as time allows, with REAL1's finished RALLP, RALL and RBARE.
On the machine: training windows as for REAL1; for the maps scans and papyrus masks under numbers. No letter list, no label of a judged window, no name of one, no score, no 0211. If time is short the maps wait and the weights come home.
Back come only weights, maps, records and logs; every scan is deleted at the end."""''' + s[b:]
sub("R = dict(job='big1'", "R = dict(job='real1s'"); sub('RESULT_BIG1.json', 'RESULT_REAL1S.json')
sub("""in ((f'RALLP_H__s{START}', f'{OUT}/out/T3__RALLP_H__0B__s{START}.pt', 'H'), (f'RALLP__s{START}', f'{LK}/RALLP_{START}.pt', 'S'), (f'HALF_H__s{START}', f'{OUT}/out/HALF__RALLP_H__0B__s{START}.pt', 'H')):""", """in [(f'RALLP_S__s{q}', f'{OUT}/out/T3__RALLP_S__0B__s{q}.pt', 'S') for q in str(START).split(',')] + [(f'{a}__s{q}', f'{LK}/{a}_{q}.pt', 'S') for a in ('RALLP', 'RALL', 'RBARE') for q in str(START).split(',')]:""")
sub("for z in ('look.zip', 'rallp.zip'):", "for z in ('look.zip', 'nine.zip'):")
open(f'{H}/pod_real1s.py', 'w').write(s); print('pod_real1s.py', hashlib.md5(s.encode()).hexdigest())
