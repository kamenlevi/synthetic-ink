"""read_v3.py: the words of the test page 354120b7 from out/M*.pt. A word needs three starts; with fewer, numbers only. The interval is read_v2.gap, tested by read_v2.py test"""
import numpy as np; from read_v2 import load, key, gap, word
def gap2(T):          # T: one list of starts a test set. Scrolls are redrawn within each set (the sets differ in size), then the sets' mean is taken
    if len(T) == 1: return gap(T[0])
    r = np.random.default_rng(893981); m = np.mean([[x.mean() for x in q] for q in T], 0); v = sum(np.mean(q, 0)[r.integers(0, len(q[0]), (4000, len(q[0])))].mean(1).var() for q in T) / len(T) ** 2; return m.mean(), float(np.hypot(4.303 * m.std(ddof=1) / 3 ** .5, 1.96 * v ** .5)), m
N = ('narrow_small', 'broad_small', 'narrow_wide', 'broad_wide', 'P_nograin', 'P_nofine', 'P_lean', 'OWN', 'BASE8'); A = {n: [load(f'M{s}_{n}') for s in (0, 1, 2)] for n in N}; dos = [2 ** i for i in range(6)]
print('MEAN SCORES (starts read)')
for k in ('F0', 'fibre', 'bright', 'rough', 'broad'):
    for n, R in A.items(): v = [[r[key(k, d)].mean() for r in R if key(k, d) in r] for d in dos]; any(v) and print(f'  {k:7s}{n:13s}', ' '.join(f'{np.mean(x):.3f}({len(x)})' if x else '   -    ' for x in v))
def say(tag, a, b, ks, yes='', no=''):
    """a, b arms; ks the scores averaged"""
    q = [(x, y) for x, y in zip(A[a], A[b]) if all(k in x and k in y for k in ks)]; T = [[x[k] - y[k] for x, y in q] for k in ks]
    if len(q) == 3: g = gap2(T); print(tag, word(g, yes, no) if yes else word(g, '', '').replace('NOT SHOWN', '(no word)'))
    else: print(tag, 'only', len(q), 'starts:', [round(float(np.mean([z[i].mean() for z in T])), 4) for i in range(len(q))])
br = N[:4]; full = lambda st: max([d for d in dos if all(key('fibre', d) in A[n][s] for n in br for s in st)], default=0); D = full((0, 1, 2)); D = D if D >= 16 else 0
print(f'\nTOP DOSE all 12 breadth runs reach: {D or "none of 16x or more yet"}'); d = D or 16
say('1 BREADTH, small reader, on long fibres:', 'broad_small', 'narrow_small', [key('fibre', d)], 'CARRIES OVER', 'HURTS'); say('2 SIZE, broad training, mean of F0 and fibre:', 'broad_wide', 'broad_small', [key('F0', d), key('fibre', d)], 'HELPS', 'HURTS')
for n in N[4:7]:
    for k in ('F0', 'fibre'): say(f'3 PART {n[2:]:8s} on {k:6s}', 'narrow_small', n, [key(k, 16)], 'HELPS', 'HURTS')
say('4 OWN LOOK, 16 crops at once:', 'OWN', 'BASE8', ['at16_16'], 'HELPS', 'HURTS'); print('\nbeside, never a word')
for k in ('F0', 'bright', 'rough', 'broad'): say(f'  breadth, small, on {k}', 'broad_small', 'narrow_small', [key(k, d)])
for k in ('F0', 'fibre'): say(f'  size, narrow training, on {k}', 'narrow_wide', 'narrow_small', [key(k, d)])
for n in br:
    for a, b in zip(dos, dos[1:]): p = [r[key('F0', b)] - r[key('F0', a)] for r in A[n] if key('F0', b) in r]; len(p) == 3 and print(f'  {n} {a}x to {b}x at home', word(gap(p), '', '').replace('NOT SHOWN', ''))
