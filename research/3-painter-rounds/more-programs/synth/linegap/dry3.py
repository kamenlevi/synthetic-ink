"""dry run of linegap3.read() in a scratch folder, on made-up score files with a planted answer (gaps gain as much as lines). No real score file is opened."""
import sys, os, json, shutil, numpy as np
sys.path.insert(0, 'LABS/synth/linegap'); import linegap3 as L
H, SB = L.HERE, sys.argv[1]; q = np.random.default_rng(3)
for f in ('LETTERS_LG2.json', 'LETTERS_LG3.json', 'linegap3.py', 'the test page'): shutil.copy(f'{H}/{f}', SB)
for a, f in L.PARTS.items():
    for s in L.SEEDS:
        n = q.normal(.5, .1, 1642); v = n + {'PUB': .03, 'DVA4': .07, 'AR': .17}[a] + q.normal(0, .15, 1642); np.savez(f'{SB}/{f % s}', S=json.dumps({'x': [[float(a_), float(b_)] for a_, b_ in zip(v, n)]}))
L.HERE = L.T3 = SB; L.__file__ = f'{SB}/linegap3.py'
json.dump({f'{SB}/{f % s}': L.md5(f'{SB}/{f % s}') for f in L.PARTS.values() for s in L.SEEDS}, open(f'{SB}/PINS3.json', 'w'))
open(f'{SB}/BAD', 'w').write('nothing here')
try: L.read(f'{SB}/BAD')
except SystemExit: print('refused without the line: OK')
open(f'{SB}/GO', 'w').write('LINEGAP3 MAY BE READ ' + L.md5(L.__file__) + ' ' + L.md5(f'{SB}/FILED_LINEGAP3.md')); L.read(f'{SB}/GO')
try: L.read(f'{SB}/GO')
except SystemExit: print('refused a second time: OK')
