"""CNN of the loop, second design (the first could not see a 5 px cut in an outline: mock AUC .50). Two branches, both pooled by mean AND max: (1) outline: mask + clipped signed distance; (2) ink: the 10 frame-aligned layers + mask, zeroed beyond 20 px."""
import numpy as np, cv2
def sdf(K):
    o = np.empty(K.shape, np.float32)
    for i, k in enumerate(K.astype(np.uint8)): a = cv2.distanceTransform(k, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - k, cv2.DIST_L2, 5); o[i] = np.clip(a, -8, 8) / 8
    return o
def fit(S, K, y, fo, seed, dev, epochs=20, lr=3e-3, ink=True):
    import torch, torch.nn as nn; torch.set_num_threads(2); p = np.zeros(len(y)); A = np.concatenate([S.astype(np.float32), K[:, None].astype(np.float32), sdf(K)[:, None]], 1); A = torch.from_numpy(A).to(dev); Y = torch.from_numpy(y.astype(np.float32)).to(dev)
    def blk(i, o, pool=True): return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()] + ([nn.MaxPool2d(2)] if pool else [])
    class Net(nn.Module):
        def __init__(s): super().__init__(); s.a = nn.Sequential(*blk(2, 8), *blk(8, 24), *blk(24, 32), *blk(32, 32, False)); s.b = nn.Sequential(nn.Conv2d(11, 24, 4, 2, 1, bias=False), nn.BatchNorm2d(24), nn.ReLU(), *blk(24, 32), *blk(32, 48), *blk(48, 48, False)); s.h = nn.Sequential(nn.Dropout(.3), nn.Linear(160, 1)); s.ha = nn.Linear(64, 1); s.hb = nn.Linear(96, 1)
        def forward(s, x): q = lambda z: torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1); a, b = q(s.a(x[:, 10:12])), q(s.b(x[:, :11])); return s.h(torch.cat([a, b], 1))[:, 0], s.ha(a)[:, 0], s.hb(b)[:, 0]
    for k in np.unique(fo):
        torch.manual_seed(1000 * seed + int(k)); r = np.random.default_rng([77, seed, int(k)]); tr = np.flatnonzero(fo != k); te = np.flatnonzero(fo == k); m = Net().to(dev); nb = len(tr) // 64; opt = torch.optim.AdamW(m.parameters(), lr, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=nb * epochs); L = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((y[tr] == 0).sum() / (y[tr] == 1).sum()), device=dev))
        for ep in range(epochs):
            m.train(); q = r.permutation(tr)
            for b in range(nb): j = torch.from_numpy(q[b * 64:(b + 1) * 64]).to(dev); x = torch.rot90(A[j], int(r.integers(4)), (2, 3)); x = torch.flip(x, (3,)) if r.random() < .5 else x; opt.zero_grad(); z = m(x); (L(z[0], Y[j]) + .3 * L(z[1], Y[j]) + .3 * L(z[2], Y[j])).backward(); opt.step(); sch.step()
        m.eval()
        with torch.no_grad(): p[te] = np.concatenate([sum(m(torch.flip(x, (3,)) if f else x)[0] for f in (0, 1)).cpu().numpy() for b in range(0, len(te), 256) for x in (A[torch.from_numpy(te[b:b + 256]).to(dev)],)])
    return p
