"""Does real ink change the papyrus's own pattern AT THE INK'S DEPTH? One frozen test, two numbers, made on TUNE, to be run once on DEV. Diagnosis, never a result.
For every letter (layers_where.py): inside the outline minus the ring beside it, real crop minus today's bare spot, per layer (skew) and per pair of neighbouring layers (correlation). CONTRAST = mean weighted by real ink's own depth profile (its mean added brightness per layer on TUNE, negative parts set to 0) minus the plain mean over all layers. Papyrus differences that run through all layers drop out.
EXPECTED FROM TUNE: both negative. CONFIRMED on DEV = the 97.5 % range (two numbers) lies below 0. Controls printed: painter v2's flat ink, and the raw painter's texture at the same strength.
"""
import os, sys, time; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, kit3 as K, layers_where as LW; from multiprocessing import Pool
def run(d, part): T = K.load(d, part); J = T['J']; p = Pool(4, K.init, (d, [])); O = p.map(LW.one, J, chunksize=8); p.close(); u, h = np.unique([x['place'] for x in J], return_inverse=True); return J, [np.array([o[i] for o in O]) for i in range(5)], K.Q1.weights(np.array([x['cls'] for x in J]), h, len(u))
if __name__ == '__main__':
    d, part = sys.argv[1:3]; J, A, W = run(d, 'TUNE'); pr = np.maximum((W @ A[4])[0], 0); pr /= pr.sum()
    if part == 'DEV': open(f'{d}/KIT3_LOOKS.txt', 'a').write(f"{time.strftime('%F %T')} | depth_test | skew at the ink's depth; neighbouring layers at the ink's depth | depth_test {K.md5(os.path.abspath(__file__))} layers_where {K.md5(LW.__file__)}\n"); J, A, W = run(d, 'DEV')
    pp = (pr[1:] + pr[:-1]) / 2; pp /= pp.sum(); print(part, len(J), 'letters,', len({x['place'] for x in J}), 'places. Depth weights from TUNE', pr.round(2))
    for nm, s, q in (('skew of values', slice(33, 50), pr), ('neighbouring layers', slice(0, 16), pp)):
        for k, a in (('REAL INK', A[0]), ('painter v2, flat', A[2]), ('raw texture', A[3])): y = W @ (a - A[1])[:, s]; t = y @ q - y.mean(1); lo, hi = np.percentile(t[1:], [1.25, 98.75]); print(f"  {nm:20s} {k:17s} {t[0]:+.4f}  97.5 % range [{lo:+.4f}, {hi:+.4f}]{('  CONFIRMED' if hi < 0 else '  not confirmed') if k == 'REAL INK' else ''}")
    print('depth_test', K.md5(os.path.abspath(__file__)), 'layers_where', K.md5(LW.__file__))
