"""r5_letters2.py M DESIGN: the judge's three choices of 23:44:44, 'satt' interval, segment error in. (a) clear letters | (b) faint marks on the lines | (c) (b) and (a) together, weights fixed by scale and noise (scale / variance).
k = a gain on clear letters / on all faint marks, raw units, NOT KNOWN. j = the same for faint marks on the lines, NOT KNOWN. Gain on all faint marks +.0105 raw.
(b)'s noise: the 229 line letters at 71 places are 1.5 times as noisy as all 807 (AR - PUB full test: half width .0394 against .0261, read3.log and the painter lab's known read); place noise x 1.5, start noise x 1 (starts move all marks alike) or x 1.5 (they don't). (c): the two noises independent (rho 0) or correlated by .5; weights always from rho 0."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import r5_sharp as S, r5_letters as L; S.RULES = ('satt',)
Pf, sf, Pc, sc = L.Pf, L.sf, L.Pc, L.sc; m, d = int(sys.argv[1]), sys.argv[2]; R = {'six': 6, 'four': 4}[d]
def see(P, s, sl): r = [S.sim(d, m, P=P, s=s, sl=sl, share=x)['satt'][0] for x in (0., 1.)]; return f'{min(r):.2f}-{max(r):.2f}'
print(f'{m} rows, {d}: all faint {see(Pf, sf, .35)}'); print('clear', ' '.join(f'k={k}: {see(Pc, sc, .35 * k)}' for k in (1., 1.5, 2.2, 3., 5.)), flush=True)
for st in (1., 1.5):
    P, s = 1.5 * Pf, st * sf; print(f'(b) start noise x {st}:', ' '.join(f'j={j}: {see(P, s, .35 * j)}' for j in (1., 1.5, 2.)), flush=True)
    for j in (1., 1.5):
        for k in (1., 1.5, 2.2, 3., 5.):
            a = (k / (Pc ** 2 + sc ** 2 / R)) / (j / (P ** 2 + s ** 2 / R)); print(f'  (c) j={j} k={k} clear weight {a:.2f}:', ' '.join(f'rho {q}: {see((P*P + (a*Pc)**2 + 2*q*a*P*Pc)**.5, (s*s + (a*sc)**2 + 2*q*a*s*sc)**.5, .35 * (j + a * k))}' for q in (0., .5)), flush=True)
