"""read_cut.py: the test page, read once, when all starts are in"""
import sys; sys.argv = ['read.py', 'ceilF0.auc']; exec(open('LABS/scale_net/code/read.py').read())
A = {a: load('p_' + a) for a in ('rep', 'pap', 'cut', 'twin')}; d = A['rep'][0]; assert all(v[0] == d and d[-1] == 64 and len(v[1]) == 3 for v in A.values()), 'not all starts are in'
print('\nmean of 3 starts at', d); [print(f'  {a:5s}', np.nanmean(v[1], (0, 2)).round(4).tolist()) for a, v in A.items()]
k = int(np.nanmean(A['rep'][1], (0, 2)).argmax()); R = A['rep'][1][:, k]; print(f'the repeating arm at its own best dose, {d[k]}x')
for a in ('cut', 'twin'): c = ci(A[a][1][:, -1] - R); print(f'{a} at 64x minus rep at its best: {f(c)}: ' + ('CUTTING LETTERS OUT ONTO NEW PAPYRUS HELPS' if c[1] > 0 else "IT DOESN'T HELP" if c[2] < .01 else 'NOT SETTLED')); print(f'   beside, no word: {a} minus pap (ink lifted cleanly) {f(ci(A[a][1][:, -1] - A["pap"][1][:, -1]))}')
c = ci(A['twin'][1][:, -1] - A['cut'][1][:, -1]); print(f'twin minus cut at 64x: {f(c)}: ' + ('THE BARE TWINS HELP' if c[1] > 0 else 'THE BARE TWINS COST' if c[2] < 0 else 'NOT SETTLED'))
