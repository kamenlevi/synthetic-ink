"""why_blank.py (lab scale128): why do the rented card and this processor differ by up to .008 of a chance of ink in BIG1's window 105 (blanked papyrus) and not in 108? Label-free. The same crops through the same reader: 32 bit, 64 bit (the yardstick), and 32 bit with the scan nudged by one part in ten million (rounding-sized). If 32 bit itself is that far from 64 bit in blanked crops, the gap is the reader's own rounding, on either machine.
  why_blank.py START"""
import sys, os; os.environ['DEV'] = 'cpu'; os.environ.setdefault('OMP_NUM_THREADS', '1'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np, bigmap as M
S = sys.argv[1]; L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LK = f'{L}/out/big1/look'; H = 'DISK/Prizes/scale128_maps/big1_home/two'; P = f'LABS/first_painters/data/pod_out/c1222-big1-{S}/out/out'
n, torch, KB = M.load(f'{P}/T3__RALLP_H__0B__s{S}.pt', 'H', 'cpu'); [m._forward_hooks.clear() for m in n.modules()]; import door_k2 as DA
sg = lambda x: 1 / (1 + np.exp(-np.clip(np.asarray(x, np.float64), -60, 60))); I = json.load(open(f'{LK}/INDEX.json'))['stats']; w = 105; v = np.load(f'{LK}/w{w:03d}.npy'); C = np.load(f'{H}/LOOK__RALLP_H__s{S}.npy', mmap_mode='r')[w]; G = np.load(f'{P}/LOOK__RALLP_H__s{S}.npy', mmap_mode='r')[w]; d = np.abs(sg(C) - sg(G)); z = (v == 0).all(0); R = []
for y, x in M.AT:
    q = d[y + 32:y + 96, x + 32:x + 96]
    if np.isfinite(q).any(): R.append((float(np.nanmax(q)), float(z[y:y + 128, x:x + 128].mean()), y, x))
R.sort(reverse=True); full = [r for r in R if r[1] == 0]; pick = R[:4] + [r for r in R if .25 < r[1] < .5][:2] + full[:2]
keep = torch.Tensor.float; g = np.random.default_rng(3)
def run(x, bits):
    with torch.no_grad():
        if bits == 32: return KB.out(n.float(), x.float())[0].numpy()[32:96, 32:96]
        torch.Tensor.float = lambda t, *a, **k: t if t.dtype == torch.float64 else keep(t, *a, **k)
        try: u = KB.out(n.double(), x.double())[0]; assert u.dtype == torch.float64; return u.numpy()[32:96, 32:96]
        finally: torch.Tensor.float = keep; n.float()
def cond(x):
    c = torch.cov(x[0].double().flatten(1) - x[0].double().flatten(1).mean(1, keepdim=True)); e = torch.linalg.eigvalsh(c); return float(e[-1] / e[0])
gap = lambda a, b: float(np.abs(sg(a) - sg(b)).max())
print(f'start {S}, window {w}. Largest gap of a chance of ink in the middle 64 px of each crop'); print('  y    x  empty | card-processor | processor 32-64 bit | card 32 - here 64 bit | 32 bit nudged by 1e-7 | layers tied together (condition)')
for m, e, y, x in pick:
    t = time.time(); X = (torch.from_numpy(v[:, y:y + 128, x:x + 128].copy()).double()[None] - I[w][0]) / I[w][1]; a = run(X, 32); b = run(X, 64); c = run(X * (1 + 1e-7 * torch.from_numpy(g.standard_normal(X.shape))), 32); k = G[y + 32:y + 96, x + 32:x + 96]
    print(f'{y:4d} {x:4d}  {e:.2f}  | {m:.1e} | {gap(a, b):.1e} | {gap(k, b):.1e} | {gap(a, c):.1e} | {cond(X):.1e}   ({time.time() - t:.0f} s)', flush=True)
