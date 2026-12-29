"""AFTER THE JOINT CPU READING, (184) fef06681's conditions (a) and (b), part of the one reading; nothing is re-scored:
 (a) BESIDE, NO WORD: FS - H1 and FM - H1 (i) / (ii) from JOINTCPU_scores.npz, with read_cpu2.beside() unchanged (read_cpu2 f68e1e7c imported, its md5 asserted).
 (b) BESIDE, NO GATE: the largest per-letter difference (letter score, mean NEAR, every NEAR) JOINTCPU vs MR2CPU_scores 30f3bff4 on the 12 shared reference weights, SINGLE and AVG4;
     above 1e-3 the 'x - M2' lines are CROSS-RUN DIFFERENT and not quoted.
"""
import json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, read_cpu2 as C
R = C.R; R.md5(os.path.join(H, 'read_cpu2.py')) == 'f68e1e7c633fc3a24e16cba7a87b28f7' or R.stop('read_cpu2.py is not f68e1e7c')
pack, split, shares, js, jm, ms, mm, out = sys.argv[1:9]; R.md5(js) == jm and R.md5(ms) == mm or R.stop('scores not at the md5s given')
QJ, QM = np.load(js), np.load(ms); str(QJ['device']) == 'cpu' and str(QM['device']) == 'cpu' or R.stop('not CPU scores'); SJ, SM = json.loads(str(QJ['S'])), json.loads(str(QM['S']))
P, L, Cn = R.letters(pack, split, shares, False); O = [f'POST-JOINT ((184) (a), (b)); JOINTCPU_scores {jm}; MR2CPU_scores {mm}; letters {Cn}']
for x in ('FS', 'FM'): _, ob = C.beside(L, SJ['SINGLE'], x, 'H1', '(184)(a)'); O += ob
ref = [n for n in SJ['SINGLE'] if n.split('__')[1] in C.REFS]; len(ref) == 12 or R.stop('not 12 reference weights'); worst = 0.0
for k in ('SINGLE', 'AVG4'):
    for n in sorted(ref):
        d = max(abs(u - v) for p, q in zip(SJ[k][n], SM[k][n]) for u, v in zip([p[0], p[1]] + list(p[2]), [q[0], q[1]] + list(q[2]))); worst = max(worst, d)
O.append(f'(184)(b) BESIDE, NO GATE: largest per-letter difference JOINTCPU vs MR2CPU on the 12 shared reference weights (SINGLE and AVG4): {worst:.3g} -> ' + ('x - M2 lines may be quoted' if worst <= 1e-3 else 'CROSS-RUN DIFFERENT: the x - M2 lines are NOT quoted'))
open(out, 'w').write('\n'.join(O) + '\n'); print('\n'.join(O))
