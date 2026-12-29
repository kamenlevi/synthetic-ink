"""toy.py (lab scale128): MADE-UP WORLD, mechanics only. Every group of crops comes from a new imaginary scroll: its own layer-to-layer texture and its own ink depth profile, ink too faint for any single layer.
One run streams never-repeated examples; the averaged weights are scored at 1x, 2x ... 128x on unseen scrolls: 'same' = same kind of world, 'shift' = texture and ink of a kind never trained on (stands for painted against real).
arms: today | group (today with group norm: the fair partner of compare) | grow | compare (bare references from the same scroll) | both | self (the crop is its own reference) ; 'wrong' = the same trained reader given another scroll's references at test time
"""
import sys, time, copy, json; sys.path.insert(0, 'LABS/scale128/code')
import torch, torch.nn.functional as F, reader128 as R
torch.set_num_threads(1); L, S = 17, 16; AX = torch.arange(L).float()
def prof(n, lo, hi, g): c = 2 + 13 * torch.rand(n, 1, generator=g); w = lo + (hi - lo) * torch.rand(n, 1, generator=g); p = torch.exp(-.5 * ((AX - c) / w) ** 2); return p / p.norm(dim=1, keepdim=True)
def world(G, n, K, g, shift=False, amp=1.1):
    """G scrolls: x (G*n,17,S,S), mask, refs (G,K,17,S,S)"""
    r = 6 if shift else 4; lo, hi = (.8, 1.5) if shift else (1.5, 4.); V = prof(G * r, .8, 4., g).view(G, r, L); a = 1.5 + 3 * torch.rand(G, r, 1, generator=g); A = torch.eye(L) + ((V * a).transpose(1, 2) @ V)
    e = torch.randn(G, n + K, L, S + 2, S + 2, generator=g); k = torch.tensor([[.3, .5, .3], [.5, 1, .5], [.3, .5, .3]]); k = (k / k.norm()).view(1, 1, 3, 3); e = F.conv2d(e.view(-1, 1, S + 2, S + 2), k).view(G, n + K, L, -1)
    X = torch.einsum('gij,gnjp->gnip', A, e).view(G, n + K, L, S, S); u = prof(G, lo, hi, g); yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij')
    t = torch.rand(G * n, 2, generator=g) * 3.1416; o = (torch.rand(G * n, 2, generator=g) - .5) * 10; d = ((xx - 7.5) * t.cos()[..., None, None] + (yy - 7.5) * t.sin()[..., None, None] - o[..., None, None]).abs().amin(1); m = (d < 1.6).float()
    X[:, :n] += amp * u[:, None, :, None, None] * m.view(G, n, 1, S, S); sd = X.std((2, 3, 4), keepdim=True); X = (X - X.mean((2, 3, 4), keepdim=True)) / sd; return X[:, :n].reshape(-1, L, S, S), m, X[:, n:]
def auc(z, m):
    o = []
    for a, b in zip(z.flatten(1), m.flatten(1) > .5):
        r = a.argsort().argsort().float(); k = int(b.sum())
        if 8 < k < b.numel() - 8: o.append(float((r[b].mean() - (k - 1) / 2) / (b.numel() - k)))
    return o
ARMS = dict(today=dict(width=.5), group=dict(width=.5, norm='gn'), grow=dict(width=1.5, deep=1, norm='gn'), compare=dict(width=.5, refs=True, norm='gn'), both=dict(width=1.5, deep=1, norm='gn', refs=True)); ARMS['self'] = ARMS['compare']
if __name__ == '__main__':
    arm, seed, s1, mx = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); torch.manual_seed(seed); m = R.Reader128(**ARMS[arm]); ema = copy.deepcopy(m).eval(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2); g = torch.Generator().manual_seed(1000 + seed)
    T = {k: world(96, 2, 2, torch.Generator().manual_seed(5), shift=k == 'shift') for k in ('same', 'shift')}; t0 = time.time(); res = []; at = {s1 * 2 ** i: 2 ** i for i in range(20) if 2 ** i <= mx}
    for s in range(1, s1 * mx + 1):
        for q in opt.param_groups: q['lr'] = 1e-3 * min(1, s / 40)
        x, y, f = world(4, 4, 2, g); z = m(x, f if arm != 'self' else x[:, None]); l = F.binary_cross_entropy_with_logits(z, y, reduction='none'); l = .5 * (l * y).sum() / y.sum() + .5 * (l * (1 - y)).sum() / (1 - y).sum(); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); b = (1 - 1 / s) ** 8
        with torch.no_grad():
            for p, q in zip(ema.state_dict().values(), m.state_dict().values()): p.lerp_(q, 1 - b) if p.is_floating_point() else p.copy_(q)
        if s in at:
            r = dict(arm=arm, seed=seed, dose=at[s], loss=round(l.item(), 3), sec=round(time.time() - t0))
            with torch.no_grad():
                for k, (x, y, f) in T.items():
                    a = torch.tensor(auc(ema(x, f if arm != 'self' else x[:, None]), y)); r[k] = round(float(a.mean()), 4)
                    if m.cmp is not None and arm != 'self': r[k + '_wrong'] = round(float(torch.tensor(auc(ema(x, f.roll(1, 0)), y)).mean()), 4)
            res.append(r); print(json.dumps(r), flush=True)
