"""C against Python, same recipes: how many px differ, where labels agree and where not"""
import mill as M, numpy as np, time
B = M.Bank(); P = M.Plan(B, 1); R = [P.next() for _ in range(12)]; a, b = M.Paint(B, c=False), M.Paint(B); T = [0, 0]
for r in R:
    t = time.process_time(); x = a.make(r); T[0] += time.process_time() - t; t = time.process_time(); y = b.make(r); T[1] += time.process_time() - t
    for k, l in ((0, 7), (1, 8)): same = x[l] == y[l]; q = x[5] < 6; d = np.abs(x[k].astype(int) - y[k]).max(0); far = M.dist(same) > 12; print(f'{["ink","twin"][k]}: same piece on {same[q].mean():.3f} of px, largest gap 12 px and more from any difference {d[far & q].max() if (far & q).any() else -1}, all {d.max()}, mean {d[q].mean():.3f}', end=' | ')
    print()
print('ms python, C', [round(t / len(R) * 1e3) for t in T])
