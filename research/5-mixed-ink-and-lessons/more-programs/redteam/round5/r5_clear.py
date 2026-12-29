"""r5_clear.py K [K ...]: round 5's power when CLEAR letters alone decide (the judge 23:47:00), 'satt' interval, segment error in, three rows. K = how much larger a gain shows on clear letters than on faint marks, raw units; from the calibration give K, its low end and its high end. True gain = +.0105 raw on faint marks (+.030 full at .35).
Start noise on clear letters: .0142 (2 painters x 3 starts), with the 80 % range used for the faint marks (x .71 to x 1.96). Reader share 0 and 1, the lower and higher are printed. Drop line and gain both at K's scale."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r5_sharp as S, r5_letters as L
from concurrent.futures import ProcessPoolExecutor
S.RULES = ('satt',); R, k, c1, c2 = S.DES['six']; S.DES['ten'] = (10, k, c1, c2)
def cell(a): d, K, f = a; r = [S.sim(d, 3, P=L.Pc, s=f * L.sc, sl=.35 * K, share=x)['satt'][0] for x in (0., 1.)]; return f'{min(r):.2f}-{max(r):.2f}'
if __name__ == '__main__':
    Ks = [float(x) for x in sys.argv[1:]]; J = [(d, K, f) for d in ('four', 'six', 'ten') for K in Ks for f in (.71, 1., 1.96)]; print('design of six', S.DES['six'], '| clear noise', round(L.Pc, 4), round(L.sc, 4))
    with ProcessPoolExecutor(2) as p: o = dict(zip(J, p.map(cell, J)))
    for d in ('four', 'six', 'ten'):
        for K in Ks: print(f'{d:5s} readers k={K}: starts quieter {o[d, K, .71]} | as seen {o[d, K, 1.]} | louder {o[d, K, 1.96]}')
