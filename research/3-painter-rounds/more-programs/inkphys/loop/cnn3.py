"""CNN of the loop, third design. Two branches pooled by mean AND max: (1) outline (mask + clipped signed distance), started from pretrain.py's weights learned on made-up shapes; (2) ink: the 10 frame-aligned layers + mask, zeroed beyond 20 px. At least STEPS training steps per fold, at most EPOCHS passes.
The trained weights can be kept (keep=list) so the same weights can be scored on another device."""
import os, numpy as np, cv2, torch, torch.nn as nn; from common import apart
STEPS, EPOCHS, WA = 280, 40, .3; PRE = os.environ.get('CNN_PRE', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'PRE.pt'))
def sdf(K):
    o = np.empty(K.shape, np.float32)
    for i, k in enumerate(K.astype(np.uint8)): a = cv2.distanceTransform(k, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - k, cv2.DIST_L2, 5); o[i] = np.clip(a, -8, 8) / 8
    return o
def blk(i, o, p=True): return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()] + ([nn.MaxPool2d(2)] if p else [])
def outline_branch(): return nn.Sequential(*blk(2, 16), *blk(16, 24), *blk(24, 32), *blk(32, 32, False))
def pool(z): return torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1)
class Net(nn.Module):
    def __init__(s): super().__init__(); s.a = outline_branch(); s.b = nn.Sequential(nn.Conv2d(11, 24, 4, 2, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(), *blk(24, 32), *blk(32, 48), *blk(48, 48, False)); s.h = nn.Sequential(nn.Dropout(.3), nn.Linear(160, 1)); s.ha = nn.Linear(64, 1); s.hb = nn.Linear(96, 1)
    def forward(s, x): a, b = pool(s.a(x[:, 10:12].contiguous())), pool(s.b(x[:, :11].contiguous())); return s.h(torch.cat([a, b], 1))[:, 0], s.ha(a)[:, 0], s.hb(b)[:, 0]
def score(m, A, te, dev):
    m.eval()
    with torch.no_grad(): return np.concatenate([sum(m(torch.flip(x, (3,)) if f else x)[0] for f in (0, 1)).cpu().numpy() for b in range(0, len(te), 256) for x in (A[torch.from_numpy(te[b:b + 256]).to(dev)],)])
def stack(S, K): return torch.from_numpy(np.concatenate([S.astype(np.float32), K[:, None].astype(np.float32), sdf(K)[:, None]], 1))
def fit(S, K, y, fo, seed, dev, lr=3e-3, keep=None, don=None):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2))); p = np.zeros(len(y)); A = stack(S, K).to(dev); Y = torch.from_numpy(y.astype(np.float32)).to(dev); pre = torch.load(PRE, weights_only=True) if PRE != 'none' else None
    for k in np.unique(fo):
        torch.manual_seed(1000 * seed + int(k)); r = np.random.default_rng([77, seed, int(k)]); tr = np.flatnonzero(apart(fo, k, np.full(len(y), -1) if don is None else don)); te = np.flatnonzero(fo == k); m = Net(); pre is None or m.a.load_state_dict(pre); m = m.to(dev); nb = len(tr) // 64; ep = min(EPOCHS, int(np.ceil(STEPS / nb))); ga = list(m.a.parameters()); rest = [q for n, q in m.named_parameters() if not n.startswith('a.')]; la = lr * (WA if pre is not None else 1.)
        opt = torch.optim.AdamW([dict(params=ga, lr=la), dict(params=rest, lr=lr)], weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [la, lr], total_steps=nb * ep); L = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y[tr] == 0).sum() / (y[tr] == 1).sum()), device=dev))
        for _ in range(ep):
            m.train(); q = r.permutation(tr)
            for b in range(nb): j = torch.from_numpy(q[b * 64:(b + 1) * 64]).to(dev); x = torch.rot90(A[j], int(r.integers(4)), (2, 3)); x = torch.flip(x, (3,)) if r.random() < .5 else x; opt.zero_grad(); z = m(x); (L(z[0], Y[j]) + .3 * L(z[1], Y[j]) + .3 * L(z[2], Y[j])).backward(); opt.step(); sch.step()
        p[te] = score(m, A, te, dev); keep is None or keep.append({n: v.cpu().clone() for n, v in m.state_dict().items()})
    return p
