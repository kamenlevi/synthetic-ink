"""words of the test page 10bf39a2"""
import numpy as np; from read_v2 import load, key, gap, word
H, N, F = [[load(f'{p.format(s)}') for s in (0, 1, 2)] for p in ('H{}_hide', 'M{}_narrow_small', 'M{}_P_nofine')]; assert all('16' in x for x in H), 'not all three starts'
d = lambda A, B, k, n=16: [a[key(k, n)] - b[key(k, n)] for a, b in zip(A, B)]
print('1 where ink shows by brightness:', word(gap(d(H, N, 'bright')), 'HIDING HELPS', 'HIDING HURTS')); print('2 at home (F0):', word(gap(d(H, N, 'F0')), 'HIDING HELPS AT HOME', 'HIDING COSTS AT HOME')); print('\nbeside, no word')
for k in ('F0', 'fibre', 'bright', 'rough', 'broad'):
    for t, A in (('hide', H), ('base', N), ('without the input', F)): print(f'  {k:7s}{t:18s}', ' '.join(f'{np.mean([a[key(k, n)].mean() for a in A]):.3f}' for n in (1, 2, 4, 8, 16)))
for k in ('fibre', 'rough', 'broad'): print(f'  hide - base on {k}', word(gap(d(H, N, k)), '', '').replace('NOT SHOWN', ''))
for k in ('F0', 'bright'): print(f'  hide - without the input, {k}', word(gap(d(H, F, k)), '', '').replace('NOT SHOWN', ''))
