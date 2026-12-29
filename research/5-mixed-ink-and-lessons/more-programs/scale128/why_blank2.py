"""why_blank2.py (lab scale128): which step makes the gap? door_k2.study() sums up how layers and neighbouring px hang together in 32 bit (one product, one Fourier transform) and then divides by those sums (17 x 17 and 49 x 49 tables, in 64 bit). In a crop with blanked papyrus every layer and px moves together, so the tables are close to singular and the last digits of the sums decide. Test on this processor, label-free, same crops as why_blank.py:
  A  everything in 64 bit (the yardstick)          B  32 bit, as the maps are made
  C  32 bit, only the two sums in 64 bit           D, E  32 bit, only one of the two sums in 64 bit (layers; px)
  F  32 bit, the px sums nudged by 1e-7 of their largest value, as another machine's Fourier transform would round
  why_blank2.py START"""
import sys, os; os.environ['DEV'] = 'cpu'; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time, json, numpy as np, bigmap as M
S = sys.argv[1]; L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LK = f'{L}/out/big1/look'; H = 'DISK/Prizes/scale128_maps/big1_home/two'; P = f'LABS/first_painters/data/pod_out/c1222-big1-{S}/out/out'
n, torch, KB = M.load(f'{P}/T3__RALLP_H__0B__s{S}.pt', 'H', 'cpu'); [m._forward_hooks.clear() for m in n.modules()]; import door_k2 as DA
D, R, LAG, IDX = DA.D, DA.R, DA.LAG, DA.IDX; old = DA.study; MODE = dict(c=False, t=False, nudge=0.); g = np.random.default_rng(4)
@torch.no_grad()
def study(x, floors, eps=.01):
    """door_k2.study, line for line, with a switch at the two sums"""
    B, L_, H_, W = x.shape; X = x.flatten(2).float() if x.dtype != torch.float64 else x.flatten(2); X = X - X.mean(2, keepdim=True)
    if MODE['c']: Y = x.flatten(2).to(D); Y = Y - Y.mean(2, keepdim=True); C = Y @ Y.transpose(1, 2) / Y.shape[2]
    else: C = (X @ X.transpose(1, 2) / X.shape[2]).to(D)
    C = C + (eps * C.diagonal(dim1=1, dim2=2).mean(1).view(-1, 1, 1) + 1e-6) * torch.eye(L_, dtype=D); ch = torch.linalg.cholesky(C); W0 = torch.linalg.solve_triangular(ch, torch.eye(L_, dtype=D).expand(B, -1, -1), upper=False); Wh = W0.to(X.dtype); z = (Wh @ X).view(B, L_, H_, W); q = (W0 @ (x.flatten(2).to(D) - x.flatten(2).to(D).mean(2, keepdim=True))).view(B, L_, H_, W) if MODE['t'] else z
    f = torch.fft.rfft2(q, s=(2 * H_, 2 * W)); a = torch.fft.irfft2((f.real ** 2 + f.imag ** 2).mean(1), s=(2 * H_, 2 * W)) / (H_ * W); a = a + MODE['nudge'] * a.abs().amax() * torch.from_numpy(g.standard_normal(a.shape)).to(a.dtype); o = []
    i, j = (torch.arange(-LAG, LAG + 1) % (2 * m) for m in (H_, W)); T = a[:, i[:, None], j].flatten(1).to(D); t = T[:, T.shape[1] // 2].view(-1, 1, 1); I = torch.eye(len(IDX), dtype=D); Q = T[:, IDX]
    for f_ in floors: A = Q + (f_ * t + 1e-9) * I; p = torch.linalg.solve(A, I[len(I) // 2].expand(B, -1)[..., None])[..., 0]; p = p / p[:, len(I) // 2:len(I) // 2 + 1].clamp(min=1e-9).sqrt(); o.append(p.view(B, 1, 2 * R + 1, 2 * R + 1).to(X.dtype)); COND.append(float(torch.linalg.cond(A)[0]))
    return z, Wh, o
COND = []; DA.study = study; sg = lambda x: 1 / (1 + np.exp(-np.clip(np.asarray(x, np.float64), -60, 60))); St = json.load(open(f'{LK}/INDEX.json'))['stats'][105]; v = np.load(f'{LK}/w105.npy'); G = np.load(f'{P}/LOOK__RALLP_H__s{S}.npy', mmap_mode='r')[105]; z0 = (v == 0).all(0); keep = torch.Tensor.float
def run(x, bits=32, **k):
    MODE.update(dict(dict(c=False, t=False, nudge=0.), **k))
    with torch.no_grad():
        if bits == 32: return KB.out(n.float(), x.float())[0].numpy()[32:96, 32:96]
        torch.Tensor.float = lambda t, *a, **q: t if t.dtype == torch.float64 else keep(t, *a, **q)
        try: return KB.out(n.double(), x.double())[0].numpy()[32:96, 32:96]
        finally: torch.Tensor.float = keep; n.float()
gap = lambda a, b: float(np.abs(sg(a) - sg(b)).max()); X0 = (torch.from_numpy(v[:, 640:768, 64:192].copy()).double()[None] - St[0]) / St[1]; DA.study = old; a = run(X0); DA.study = study; print('my copy of study() gives the same bits:', bool(np.array_equal(a, run(X0))))
print(f'start {S}, window 105, largest gap to the 64 bit answer'); print('  y    x  empty | card | B 32 bit here | C both sums 64 | D layers 64 | E px 64 | F nudged against B | how close to singular (sharp table)')
for y, x in ((640, 64), (256, 256), (512, 320), (640, 704)):
    t = time.time(); X = (torch.from_numpy(v[:, y:y + 128, x:x + 128].copy()).double()[None] - St[0]) / St[1]; A = run(X, 64); B = run(X); COND.clear(); C = run(X, c=True, t=True); k = max(COND); print(f'{y:4d} {x:4d}  {z0[y:y + 128, x:x + 128].mean():.2f}  | {gap(G[y + 32:y + 96, x + 32:x + 96], A):.1e} | {gap(B, A):.1e} | {gap(C, A):.1e} | {gap(run(X, c=True), A):.1e} | {gap(run(X, t=True), A):.1e} | {gap(run(X, nudge=1e-7), B):.1e} | {k:.0e}   ({time.time() - t:.0f} s)', flush=True)
