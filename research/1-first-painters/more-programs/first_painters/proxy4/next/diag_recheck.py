"""Pre-declared fault re-check (the checker 16:50): re-score the 4 weights of ARM (M2 or H1) from SEAL with read_avg.score3 (SINGLE and AVG4, readers unchanged) and compare per letter with the reading's
saved SCORES. Prints differences only, never a score or a comparison between arms. ALL EQUAL -> the reading stands; ANY difference -> FAULT-SUSPECT.
"""
import sys, os, json, argparse, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import read_mix as R, read_avg as RA
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'scores', 'arm', 'out')]; p.add_argument('--device', default='mps'); p.add_argument('--go'); a = p.parse_args()
Z = json.load(open(a.seal)); W = {n: v for n, v in Z['weights'].items() if n.split('__')[1] == a.arm}; len(W) == 4 or sys.exit('not 4 weights of ' + a.arm); RA.OFFS = {k: RA.OFFS[k] for k in ('SINGLE', 'AVG4')}
P, L, C = R.letters(a.pack, a.split, a.shares, False); S = RA.score3(a, P, L, dict(Z, weights=W)); F = json.loads(str(np.load(a.scores)['S'])); out = [f'RECHECK {a.arm}: seal {R.md5(a.seal)} scores {R.md5(a.scores)} letters {C["used"]}']; ok = True
for k in ('SINGLE', 'AVG4'):
    for n in sorted(W):
        d = np.array([max(abs(x - y) for x, y in zip([p_[0], p_[1]] + p_[2], [q[0], q[1]] + q[2])) for p_, q in zip(F[k][n], S[k][n])]); bad = np.nonzero(d > 0)[0]; ok &= len(bad) == 0
        out.append(f'{k} {n}: letters differing {len(bad)} of {len(d)}; largest {d.max():.4g}; windows {sorted({L[i]["w"] for i in bad})[:10]}')
out.append('ALL EQUAL: THE READING STANDS' if ok else 'DIFFERENCES: FAULT-SUSPECT, words not quoted, to the judge'); open(a.out, 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
