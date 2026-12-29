"""the test rulesa07ba3 on look 1's spent rows: the per-letter strength s = prof . rbar / |rbar|^2; r10 / r90, b90 / b95; do COVERAGE and FLOOR separate painters? No fresh CT.
Stand-in painters on look-1 spots: X = untouched spot profile + a x (mean real ink), a drawn per letter."""
import sys; sys.path.insert(0, 'LABS/first_painters/code/cgen4'); import numpy as np, power51 as p
V = p.V; ms = np.isin(p.st, ('mid', 'strong')); R, B, T = (p.prof[:, V[k]] for k in ('real', 'blank', 'tp')); rb = R[ms].mean(0); s = lambda X: X @ rb / (rb @ rb); q = lambda x: np.percentile(x, [5, 10, 25, 50, 75, 90, 95]).round(2).tolist(); rng = np.random.default_rng(0)
ink = rb - B[ms].mean(0); c = s(ink[None])[0]; print('rbar', rb.round(2).tolist(), '| true mean ink in units of s:', round(c, 2))
print('percentiles 5 10 25 50 75 90 95 (unit: mean real ink)')
for n, k in (('real faint', p.st == 'faint'), ('real mid', p.st == 'mid'), ('real strong', p.st == 'strong'), ('real mid + strong', ms)): print(f'{n:22s} mean {s(R[k]).mean():5.2f} sd {s(R[k]).std():5.2f}', q(s(R[k])))
print(f'{"untouched blank spots":22s} mean {s(B).mean():5.2f} sd {s(B).std():5.2f}', q(s(B))); d = s(T) - s(B); print(f'{"v5 painted - blank":22s} mean {d.mean():5.2f} sd {d.std():5.2f}', q(d))
r10, r90 = np.percentile(s(R[ms]), [10, 90]); b90, b95 = np.percentile(s(B), [90, 95]); print(f'r10 {r10:.2f} r90 {r90:.2f} b90 {b90:.2f} b95 {b95:.2f}'); print('AUC of s: real mid+strong vs blank', round(p.det.auc(s(R[ms]), s(B)), 3), '| real strong vs blank', round(p.det.auc(s(R[p.st == 'strong']), s(B)), 3), '| real faint vs blank', round(p.det.auc(s(R[p.st == 'faint']), s(B)), 3))
print('COVERAGE and FLOOR for stand-in painters'); 
for n, a in (('NO INK AT ALL (a = 0)', (0, 0)), ('exact mean strength', (1, 1)), ('spread 0-2', (0, 2)), ('spread .5-2', (.5, 2)), ('spread 1-5', (1, 5)), ('always 4 x real', (4, 4))):
    x = s(B) + rng.uniform(*a, len(B)) * 1.0; lo, hi = np.percentile(x, [5, 95]); m = np.mean((x >= r10) & (x <= r90)); f = s(B).mean() + a[0] + .1 * (a[1] - a[0]) / 2
    print(f'{n:24s} TOP {lo*0+hi:.2f} >= {r90:.2f}: {"met" if hi >= r90 else "missed"} | BOTTOM {lo:.2f} <= {max(r10, b95):.2f}: {"met" if lo <= max(r10, b95) else "missed"} | MASS {m:.2f}: {"met" if m >= 1/3 else "missed"} | FLOOR mean of the lowest decile {f:.2f} >= {b90:.2f}: {"possible" if f >= b90 else "IMPOSSIBLE"}')
print('strength needed at the faint end for the FLOOR bar:', round(b90 - s(B).mean(), 2), 'x mean real ink (before its CI)')
