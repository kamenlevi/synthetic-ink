import os; os.environ["OMP_NUM_THREADS"] = "1"
import childink as C, numpy as np
for s in ('P4', '0009B'):
    V, F = C.lay(s, 'front'); b = V.Bank(); w = {}
    for i in range(b.n):
        A = b.letter(i); k = b.sd[i] <= 0; r = b.ring(i, A); t = V.top(A[:, r].mean(1)) if r.sum() else -1; q = 'ok' if b.fine(i) else 'ring under 300 px' if r.sum() < 300 else 'holes' if (A[:, k] > 0).mean() <= .98 else f'brightest layer {t}' if not 4 <= t <= 9 else 'both spots bad'; w[q, i % 2] = w.get((q, i % 2), 0) + 1
    print(s, {f'{k[0]} | {("front", "behind")[k[1]]}': v for k, v in sorted(w.items())}, f'peak {C.peak():.2f}')
