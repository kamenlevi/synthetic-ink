import sys, importlib.util as U, numpy as np; H='LABS/ink0211'; sys.path.insert(0, f'{H}/code')
def m(n, f): s = U.spec_from_file_location(n, f); x = U.module_from_spec(s); s.loader.exec_module(x); return x
a, b = m('o', f'{H}/code/old/swap_49e1cdf4.py'), m('n', f'{H}/code/swap.py'); B = 'LABS/fine/big'; M = np.load(f'{B}/FM_clearS.npz'); A = np.load(f'{B}/F_clearS.npy', mmap_mode='r'); J = np.flatnonzero(M['scroll'].astype(str) == 'PHerc0139')[::12]
for lk in ('X', 'Y', 'P4'): d = [np.abs(a.paint(M['sd'][i] <= 0, np.array(A[i, 1]), int(i), lk).astype(int) - b.paint(M['sd'][i] <= 0, np.array(A[i, 1]), int(i), lk)).max() for i in J]; print(lk, 'letters', len(J), 'same bytes', int((np.array(d) == 0).sum()), 'largest difference', max(d))
