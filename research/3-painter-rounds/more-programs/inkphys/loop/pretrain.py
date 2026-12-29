"""lab inkphys loop/pretrain.py: teaches the CNN's outline branch what outline changes look like, on MADE-UP blobs and strokes only (no real letter, no painted letter, no donor outline). Task: which of 8 changes was made (none, one cut, a bump, a rough edge, smoothing, a resampled turn, thinner / thicker, a hole).
"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
import cv2, cnn3; from scipy import ndimage as ndi
Y_, X_ = np.mgrid[:96, :96].astype(np.float32); own = lambda K: (lambda n, c, s, _: c == 1 + int(np.argmax(s[1:, 4])) if n > 1 else K.astype(bool))(*cv2.connectedComponentsWithStats(K.astype(np.uint8), connectivity=8))
def shape(r):
    while True:
        if r.random() < .6:          # smooth random blob
            f = cv2.GaussianBlur(r.normal(size=(96, 96)).astype(np.float32), (0, 0), r.uniform(3, 9)); f /= f.std(); d = np.hypot((Y_ - 48) / r.uniform(10, 34), (X_ - 48) / r.uniform(10, 34)); K = f * r.uniform(.2, .8) + 1.2 - d > 0
        else:          # a few thick strokes
            K = np.zeros((96, 96), np.uint8); p = [tuple(int(v) for v in r.integers(14, 82, 2)) for _ in range(int(r.integers(2, 5)))]
            for a, b in zip(p[:-1], p[1:]): cv2.line(K, a, b, 1, int(r.integers(5, 16)))
            K = cv2.GaussianBlur(K.astype(np.float32), (0, 0), r.uniform(.8, 2.5)) >= .5
        if K.any():
            K = own(K); ys, xs = np.nonzero(K); a = K.sum()
            if 120 <= a <= 5000 and np.ptp(ys) < 84 and np.ptp(xs) < 84: return np.roll(np.roll(K, 48 - int(round(ys.mean())), 0), 48 - int(round(xs.mean())), 1) if min(ys.min(), xs.min()) > 4 and max(ys.max(), xs.max()) < 91 else shape(r)
def change(K, c, r):
    e = np.argwhere(K & ~ndi.binary_erosion(K)); y, x = e[r.integers(len(e))]; R = r.uniform(2, 5); disc = (Y_ - y) ** 2 + (X_ - x) ** 2 <= R * R
    if c == 1: k = K & ~disc
    elif c == 2: k = K | ((Y_ - y) ** 2 + (X_ - x) ** 2 <= (R * .8) ** 2)
    elif c == 3: g = cv2.GaussianBlur(r.normal(size=(96, 96)).astype(np.float32), (0, 0), .8); k = ndi.distance_transform_edt(~K) - ndi.distance_transform_edt(K) < .5 + r.uniform(.4, 1.2) * g / g.std()
    elif c == 4: k = cv2.GaussianBlur(K.astype(np.float32), (0, 0), r.uniform(1., 2.5)) >= .5
    elif c == 5: k = cv2.warpAffine(K.astype(np.float32), cv2.getRotationMatrix2D((48, 48), float(r.uniform(5, 85)), 1.), (96, 96), flags=cv2.INTER_LINEAR) >= .5
    elif c == 6: q = float(r.choice([-1, 1]) * r.uniform(1, 3)); k = ndi.distance_transform_edt(~K) < q if q > 0 else ndi.distance_transform_edt(K) > -q
    elif c == 7: i = np.argwhere(ndi.distance_transform_edt(K) > 3); (y, x) = i[r.integers(len(i))] if len(i) else (y, x); k = K & ~((Y_ - y) ** 2 + (X_ - x) ** 2 <= r.uniform(1.5, 3) ** 2)
    else: k = K
    return own(k) if k.sum() >= 60 else K
def main(out, n=8000, epochs=14, dev='mps'):
    import torch, torch.nn as nn, time; r = np.random.default_rng(1221); t0 = time.time(); c = r.integers(0, 8, n); K = np.stack([change(shape(r), int(q), r) for q in c]); print(f'{n} made-up shapes, {time.time() - t0:.0f} s', flush=True)
    A = torch.from_numpy(np.stack([K.astype(np.float32), cnn3.sdf(K)], 1)).to(dev); Y = torch.from_numpy(c).to(dev); torch.manual_seed(1221); b = cnn3.outline_branch().to(dev); h = nn.Linear(64, 8).to(dev); m = n * 7 // 8; nb = m // 64; ps = list(b.parameters()) + list(h.parameters()); opt = torch.optim.AdamW(ps, 3e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=nb * epochs); L = nn.CrossEntropyLoss()
    for ep in range(epochs):
        b.train(); q = r.permutation(m)
        for i in range(nb): j = torch.from_numpy(q[i * 64:(i + 1) * 64]).to(dev); x = torch.rot90(A[j], int(r.integers(4)), (2, 3)); opt.zero_grad(); L(h(cnn3.pool(b(x))), Y[j]).backward(); opt.step(); sch.step()
        if ep % 4 == 3 or ep == epochs - 1:
            b.eval()
            with torch.no_grad(): z = torch.cat([h(cnn3.pool(b(A[i:i + 256]))) for i in range(m, n, 256)]).argmax(1)
            print(f'epoch {ep + 1}: right on unseen made-up shapes {float((z == Y[m:]).float().mean()):.3f} (chance .125), {time.time() - t0:.0f} s', flush=True)
    torch.save({k: v.cpu() for k, v in b.state_dict().items()}, out); print(out, md5f(out))
if __name__ == '__main__': os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('nice >= 15'); a = sys.argv[1:]; os.path.exists(a[0]) and stop('exists'); kw = {a[i][2:]: a[i + 1] for i in range(1, len(a), 2)}; main(a[0], int(kw.get('n', 8000)), int(kw.get('epochs', 14)), kw.get('dev', 'mps'))
