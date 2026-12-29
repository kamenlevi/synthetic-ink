"""DIAGNOSIS of the first look's integrity STOP (0.121): re-score ONE weight (MB s511) with read_avg.score3 (SINGLE and AVG4), compare per letter with AVGREAD_scores b897bae2, and SINGLE with MRREAD_scores dc8e19b9;
"""
import sys, os, json, argparse, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import read_mix as R, read_avg as RA
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'shares', 'roots', 'seal', 'avg', 'mrsc')]; p.add_argument('--device', default='mps'); p.add_argument('--go'); a = p.parse_args()
R.md5(a.avg) == 'b897bae26e296e3239eb8a64600f9df6' and R.md5(a.mrsc) == 'dc8e19b9' + R.md5(a.mrsc)[8:] or sys.exit('not the pinned score files')
Z = json.load(open(a.seal)); n = 'T3__MB__0B__s511'; Zs = dict(Z, weights={n: Z['weights'][n]}); RA.OFFS = {k: RA.OFFS[k] for k in ('SINGLE', 'AVG4')}
P, L, C = R.letters(a.pack, a.split, a.shares, False); print('letters', C['used'], flush=True); S = RA.score3(a, P, L, Zs); F = json.loads(str(np.load(a.avg)['S'])); G = json.loads(str(np.load(a.mrsc)['S']))
for tag, ref, k in (('AVGREAD SINGLE', F['SINGLE'][n], 'SINGLE'), ('AVGREAD AVG4', F['AVG4'][n], 'AVG4'), ('MRREAD SINGLE', G[n], 'SINGLE')):
    d = [max(abs(x - y) for x, y in zip([p_[0], p_[1]] + p_[2], [q[0], q[1]] + q[2])) for p_, q in zip(ref, S[k][n])]; d = np.array(d); bad = np.nonzero(d > 0)[0]
    print(f'{tag}: letters differing {len(bad)} of {len(d)}; largest {d.max():.4g}; windows with a difference: {sorted({L[i]["w"] for i in bad})[:12]} ({len({L[i]["w"] for i in bad})} windows)')
