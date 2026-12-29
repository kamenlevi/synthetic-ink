""""""
import sys, time; sys.path.insert(0, 'LABS/learned3/code'); import numpy as np, torch; import l3 as A
torch.set_num_threads(1); n = int(sys.argv[1]); t0 = time.time(); g = np.random.default_rng([914200, n]); L, S = 9, 48; T = A.truth(L); z0 = lambda k: (torch.zeros(k, 2), torch.zeros(k, S, S)); H, wf, co = A.world(g, n, L, S); Q, wq, cq = A.world(g, n, L, S); V, wv, cv = A.world(g, 24, L, S)
with torch.no_grad(): real = Q + T.change(Q, wq, *z0(n))
torch.manual_seed(0); M = A.L3(L); h = A.fit(M, H, 0 * H, wf, co, real, cq, steps=70, bs=16, lr=.03)
def cor(M):
    with torch.no_grad(): a, b = M.change(V, wv, *z0(24)), T.change(V, wv, *z0(24)); k = (cv > 0)[:, None].expand_as(a); return float(np.corrcoef(a[k], b[k])[0, 1]), float(a[k].std() / b[k].std())
c, s = cor(M); tl = M.t.detach().clone(); M.t.data.zero_(); c1, _ = cor(M); C, D = M.C.detach(), T.C.detach(); sy = lambda C: .5 * (C + torch.stack([torch.roll(C[:, :, 6 - k], 3 - k, 1) for k in range(7)], 2))
print(f'{n} letters: correlation {c:.3f}, strength {s:.2f} | tail part off: {c1:.3f} | last distance {np.mean(h[-15:]):.4f} | {time.time() - t0:.0f} s'); print('  layers 3-6, step 0, bands 0..4: planted', D[:, 3:7, 3].mean(1).numpy().round(2), 'learned', C[:, 3:7, 3].mean(1).numpy().round(2)); print('  other layers, step 0: learned', C[:, [0, 1, 2, 7, 8], 3].mean(1).numpy().round(2), '| steps -2, +2, band 1: planted -.15, learned', C[1, 3:7, [1, 5]].mean(0).numpy().round(2) if 0 else [round(float(C[1, 3:7, k].mean()), 2) for k in (1, 5)], '| tails', tl.abs().mean().item().__round__(2))
