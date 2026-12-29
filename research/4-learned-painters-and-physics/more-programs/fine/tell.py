""""""
import sys, glob, numpy as np; pre = sys.argv[1]; sys.path.insert(0, 'LABS/fine/code'); sys.argv = ['x', 'cal', 'C', 'DEEP']; import judge2 as J
p = [np.load(f) for f in sorted(glob.glob(f'{pre}_[ABS]_*.npz'))]; F = np.concatenate([q['DEEP'] for q in p]); J.place = np.concatenate([q['place'] for q in p]); J.N = {'DEEP': np.arange(len(F))}; J.ARM = ['letter', 'near', 'far1', 'far2', 'paint']; c = np.cumsum([0, 68, 17, 17, 16, 15, 13, 17, 17, 17]); n = F.shape[2]
S = {'strength by band and layer': range(0, 68), 'skew': range(68, 85), 'tails': range(85, 102), 'link 1 layer apart': range(102, 118), 'link 2 apart': range(118, 133), 'link 4 apart': range(133, 146), 'direction (2 rows)': range(146, 180), 'coarseness (gradient / rms)': range(180, 197), 'line and spot filters: strength': range(197, n, 2), 'line and spot filters: bright against dark': range(198, n, 2), 'all but strength': [*range(68, 197), *range(198, n, 2)], 'EVERYTHING': range(n)}
f3 = lambda q: f'{q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}]'; print(len(F), 'letters,', len(set(J.place)), 'places | share of pairs in which the real letter is picked: over the paint | over bare papyrus | mean (real - paint) by layer 0-16, in sd of real')
for k, ix in S.items():
    J.X = {'DEEP': F[:, :, list(ix)]}; a, b = (J.duel('letter', q, 'DEEP', nb=100, nswap=10)['pair'] for q in ('paint', 'near')); d = ''
    if len(ix) in (17, 16, 15, 13): e = F[:, 0, list(ix)] - F[:, 4, list(ix)]; d = ' '.join(f'{v:+.2f}' for v in e.mean(0) / F[:, 0, list(ix)].std(0))
    print(f'{k:44s} {f3(a)} | {f3(b)} | {d}', flush=True)
e = (F[:, 0] - F[:, 4])[:, :68]; print('strength, real - paint, log ratio, bands 0-.7, .7-1, 1-1.4, 1.4-2 px (rows), layers 0-16'); print('\n'.join(' '.join(f'{v:+.3f}' for v in e.mean(0)[17 * b:17 * b + 17]) for b in range(4)))
