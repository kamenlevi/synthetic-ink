"""how much does the trained network add to its linear start? On 8 teaching crops (T_cardlin.pt), kept states 800 / 1600 / 2400: spread of (whole painter - linear alone), as a share of the whole output's spread, inside the region; and the same for the switch: |ink - bare| of the whole painter and of the linear part. No letter of the reading."""
import sys, os; sys.argv = ['x', 'none']; L4 = 'LABS/learned4'; sys.path[:0] = [f'{L4}/code', 'LABS/match/code', 'LABS/speed/check1']; os.environ['OMP_NUM_THREADS'] = '1'
import torch, gen4c as G, paint4c as P, glob; torch.set_num_threads(1); torch.set_grad_enabled(False); z = torch.load(f'{L4}/big/T_cardlin.pt'); x, R, K = (z[k][:8] for k in 'xRK'); w = (R > 0)[:, None].expand_as(x)
import fastcpu
for t in (800, 1600, 2400):
    M = G.Net(); M.load_state_dict(torch.load(f'{L4}/big/G4C_B_0_0_s{t}.pt', map_location='cpu', weights_only=False)['E']); M.eval(); A = P.alone(M)
    for lam in (4., .5, -4.):
        L = torch.full((8,), lam); a, s = (v[:, None, None, None] for v in G.al(L)); e = torch.randn(x.shape, generator=torch.Generator().manual_seed(7)); q = torch.where(R[:, None] > 0, a * x + s * e, x); o = {}
        for n, f in (('all', M), ('lin', A)):
            for k in (0., 1.): o[n, k] = f(q, R, K, torch.full((8,), k), L)[w]
        fastcpu.off(); p = M(q, R, K, torch.ones(8), L)[w]; fastcpu.on(); r = M(q, R, K, torch.ones(8), L)[w]; fastcpu.off(); d = lambda a_, b_: float((a_ - b_).std()); print(f'step {t}, noise level {lam:+.1f}: network adds {d(o["all", 1.], o["lin", 1.]) / float(o["all", 1.].std()):.3f} of the output spread | ink minus bare: whole {d(o["all", 1.], o["all", 0.]):.4f}, linear {d(o["lin", 1.], o["lin", 0.]):.4f} | fastcpu against PyTorch, largest {float((p - r).abs().max()):.1e}', flush=True)
