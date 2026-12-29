"""lab endless blackcount.py DIR: all crops: px with a label (0 or 1) that are 0 in every layer (= blanked for v9.py) and labelled px with a 0 in some layer only"""
import sys, numpy as np
D = sys.argv[1]
for t in ('', '_bare'):
    v, b = np.load(f'{D}/v{t}.npy', mmap_mode='r'), np.load(f'{D}/b{t}.npy', mmap_mode='r'); A = []
    for i in range(len(v)): k = np.array(b[i]) != 255; z = np.array(v[i]) == 0; A.append(((z.all(0) & k).sum(), (z.any(0) & ~z.all(0) & k).sum(), k.sum(), (z.all(0) & (np.array(b[i]) == 1)).sum()))
    A = np.array(A); print('ink ' if not t else 'twin', len(v), 'crops | blanked px under a label: crops', (A[:, 0] > 0).sum(), 'px', A[:, 0].sum(), 'worst', A[:, 0].max(), ', of them called ink', A[:, 3].sum(), '| 0 in some layers only: crops', (A[:, 1] > 0).sum(), 'px', A[:, 1].sum(), 'worst', A[:, 1].max(), '| labelled px', A[:, 2].sum())
