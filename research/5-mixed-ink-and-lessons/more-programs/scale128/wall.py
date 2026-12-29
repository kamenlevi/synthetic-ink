"""wall.py (lab scale128): MADE-UP WORLD, where does the wall come from? The same world as toy.py, but the truth (each scroll's texture A and ink profile u) is returned, so the best possible scores can be computed exactly.
ceilings: FIXED = the best single linear filter for all scrolls at once (one fixed idea of ink); KNOWS THE PAPYRUS = also whitened by this scroll's own texture, ink look unknown but its usual range known; KNOWS ALL = texture and ink look known.
"""
import sys, time, copy, json, math; sys.path.insert(0, 'LABS/scale128/code')
import torch, torch.nn.functional as F, toy; from toy import prof, auc, L, S; torch.set_num_threads(1)
K3 = torch.tensor([[.3, .5, .3], [.5, 1, .5], [.3, .5, .3]]); K3 = (K3 / K3.norm()).view(1, 1, 3, 3)
def world(G, n, K, g, amp=1.1, r=4, lo=1.5, hi=4., raw=False):
    V = prof(G * r, .8, 4., g).view(G, r, L); a = 1.5 + 3 * torch.rand(G, r, 1, generator=g); A = torch.eye(L) + ((V * a).transpose(1, 2) @ V); e = torch.randn(G, n + K, L, S + 2, S + 2, generator=g); e = F.conv2d(e.view(-1, 1, S + 2, S + 2), K3).view(G, n + K, L, -1)
    X = torch.einsum('gij,gnjp->gnip', A, e).view(G, n + K, L, S, S); u = prof(G, lo, hi, g); yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij')
    t = torch.rand(G * n, 2, generator=g) * 3.1416; o = (torch.rand(G * n, 2, generator=g) - .5) * 10; d = ((xx - 7.5) * t.cos()[..., None, None] + (yy - 7.5) * t.sin()[..., None, None] - o[..., None, None]).abs().amin(1); m = (d < 1.6).float()
    X[:, :n] += amp * u[:, None, :, None, None] * m.view(G, n, 1, S, S); sd = X.std((2, 3, 4), keepdim=True)
    if raw: return X[:, :n].reshape(-1, L, S, S), m, X[:, n:], A, u
    X = (X - X.mean((2, 3, 4), keepdim=True)) / sd; return X[:, :n].reshape(-1, L, S, S), m, X[:, n:], A, u
def ceil():
    """exact Bayes scores: the noise is Gaussian with covariance (layers) x (pixels), the ink a bar of unknown place and angle, so the chance of ink at every pixel follows from summing over bars (and over ink looks when unknown)"""
    P = torch.eye(S * S).double(); ker = torch.zeros(S * S, (S + 2) ** 2).double()
    for y in range(S):
        for x0 in range(S):
            for a in range(3):
                for b in range(3): ker[y * S + x0, (y + a) * (S + 2) + x0 + b] = K3[0, 0, a, b]
    Si = torch.linalg.inv(ker @ ker.T + 1e-4 * P); yy, xx = torch.meshgrid(torch.arange(S).float(), torch.arange(S).float(), indexing='ij'); g = torch.Generator().manual_seed(1); t = torch.rand(1500, generator=g) * 3.1416; o = (torch.rand(1500, generator=g) - .5) * 10
    M = (((xx - 7.5) * t.cos()[:, None, None] + (yy - 7.5) * t.sin()[:, None, None] - o[:, None, None]).abs() < 1.6).double().flatten(1); MS = M @ Si; q = (MS * M).sum(1); amp = 1.1; U = prof(300, 1.5, 4., torch.Generator().manual_seed(9)).double()
    G = 150; X, m, f, A, u = world(G, 2, 2, torch.Generator().manual_seed(5), raw=True); X = X.double().flatten(2); C = torch.linalg.inv((A @ A.transpose(1, 2)).double()); Cb = C.mean(0); r = {}
    R = f.double().transpose(1, 2).reshape(G, L, -1); R = R - R.mean(2, keepdim=True); Ce = torch.linalg.inv(R @ R.transpose(1, 2) / R.shape[2] + .02 * torch.eye(L))
    def post(x, V, c): s = V @ c @ x; k = ((V @ c) * V).sum(1); l = amp * (s @ MS.T) - .5 * amp ** 2 * k[:, None] * q[None]; p = torch.softmax(l.flatten(), 0).view_as(l).sum(0); return p @ M
    for i in range(2 * G):
        j = i // 2; x = X[i]; y = m[i][None]
        for n, V, c in (('knows papyrus and ink look', u[j][None].double(), C[j]), ('knows papyrus, not the ink look', U, C[j]), ('papyrus from 2 bare crops, not the ink look', U, Ce[j]), ('ONE AVERAGE papyrus for all, not the ink look', U, Cb)): r.setdefault(n, []).extend(auc(post(x, V, c)[None], y))
    for n, v in r.items(): print(f'{n:48s} {sum(v)/len(v):.4f}  ({len(v)} crops)')
def main(arm, seed, s1, mx):
    import ingestor, reader128, grain, grain2; G2 = dict(g2=dict(K=6, A=8, r=5, floors=(.02, .2)), g2own=dict(own=True, K=6, A=8, r=5, floors=(.02, .2)), g2off=dict(grain=False, K=6, A=8, r=5), g2big=dict(ch=(96, 192, 288), deep=2)); torch.manual_seed(seed); GR = dict(grain={}, grain_own=dict(own=True), grain_off=dict(grain=False), grain_nostroke=dict(strokes=False)); KW = dict(narrow=dict(wide=False, refs=False), wide=dict(refs=False), refs=dict(), full=dict(bank=8), fullbig=dict(bank=8, ch=(48, 96, 144, 192)), deep3=dict(deep=3), cool=dict(), batch4=dict(), batch4cool=dict(), big4cool=dict(ch=(48, 96, 144, 192), deep=2))
    m = reader128.Reader128(width=.5) if arm == 'today' else reader128.Reader128() if arm == 'today1' else grain2.Grain2(**G2[arm]) if arm in G2 else grain.Grain(**GR[arm]) if arm in GR else ingestor.Ingest(**KW[arm]); ema = copy.deepcopy(m).eval(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2); g = torch.Generator().manual_seed(1000 + seed)
    x1, y1, f1, _, _ = world(150, 2, 2, torch.Generator().manual_seed(5)); at = {s1 * 2 ** i: 2 ** i for i in range(20) if 2 ** i <= mx}; t0 = time.time()
    for s in range(1, s1 * mx + 1):
        for q in opt.param_groups: q['lr'] = 1e-3 * min(1, s / 40) * ((.5 * (1 + math.cos(math.pi * s / (s1 * mx))) + .01) if 'cool' in arm else 1)
        x, y, f, _, _ = world(16 if '4' in arm else 4, 4, 2, g); l = F.binary_cross_entropy_with_logits(m(x, f), y, reduction='none'); l = .5 * (l * y).sum() / y.sum() + .5 * (l * (1 - y)).sum() / (1 - y).sum(); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); b = (1 - 1 / s) ** 8
        with torch.no_grad():
            for p, q in zip(ema.state_dict().values(), m.state_dict().values()): p.lerp_(q, 1 - b) if p.is_floating_point() else p.copy_(q)
        if s in at:
            with torch.no_grad(): a = auc(ema(x1, f1), y1); r = dict(arm=arm, seed=seed, dose=at[s], score=round(sum(a) / len(a), 4), M=round(reader128.size(m) / 1e6, 2), sec=round(time.time() - t0))
            if arm not in ('narrow', 'wide', 'today', 'today1'):
                with torch.no_grad(): a = auc(ema(x1, f1.roll(1, 0)), y1); r['wrong_scroll'] = round(sum(a) / len(a), 4)
            print(json.dumps(r), flush=True)
if __name__ == '__main__': ceil() if sys.argv[1] == 'ceil' else main(sys.argv[1], *map(int, sys.argv[2:5]))
