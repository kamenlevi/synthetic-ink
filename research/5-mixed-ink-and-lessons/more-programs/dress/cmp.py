"""cmp.py: how far the bare papyrus of the rolls lies apart, halves of one roll beside it; and how strong the map is"""
import sys, os; sys.path.insert(0, '.'); import dress as D, numpy as np
R = [r for r in ('0139', '0841', '0211') if os.path.exists(f'out/ST_{r}_judge.npz')]; S = {f'{r} {s}': dict(np.load(f'out/ST_{r}_{s}.npz')) for r in R for s in ('learn', 'judge')}; k = list(S)
for i in range(len(k)):
    for j in range(i + 1, len(k)): print(k[i], '|', k[j], D.compare(S[k[i]], S[k[j]]))
np.set_printoptions(linewidth=200, precision=2, suppress=True)
for a, b in [(a, b) for a in R for b in R if a != b]:
    d, h = S[a + ' learn'], S[b + ' learn']; T = D.plan(d, h); g = np.sqrt(np.einsum('bazz->ba', h['S']) / np.einsum('bazz->ba', d['S'])); print(a, 'as', b, '| strength host/donor by wave (px)', dict(zip((1 / D.MID).round(1).tolist(), g[:, [0, 2]].round(2).tolist())), '| largest and smallest eigenvalue of the map', round(float(np.linalg.eigvalsh(T).max()), 2), round(float(np.linalg.eigvalsh(T).min()), 2))
