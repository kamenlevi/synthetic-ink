"""ft/bench_ft.py: can one training step be split into single crops on single threads, with the normalisation held at its stored values? Made-up crops, no data, no score.
Each task = one crop's gradient (loss parts divided by the whole batch's ink and bare counts); the parent adds them in crop order, so the sum cannot depend on the number of workers."""
import os, sys, time; os.environ['TAG'] = 'bench'; os.environ['TH'] = '1'; L = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, L + '/speed'); sys.argv = sys.argv[:1]
import probe_speed as Q, numpy as np, hashlib, multiprocessing as mp
R2, px, a2, torch = Q.frozen(); import torch.nn.functional as Fn; torch.set_num_threads(1); r = np.random.default_rng(0)
X = r.normal(0, 1, (32, 17, 160, 160)).astype(np.float32); Y = (r.random((32, 160, 160)) < .1).astype(np.uint8); NI, NB = float((Y == 1).sum()), float((Y == 0).sum()); n = Q.reader(511, px, a2, torch).eval()
def task(q):
    j, full = q; P = list(n.parameters() if full else n.body.parameters()); x, y = torch.from_numpy(X[j:j + 1]), torch.from_numpy(Y[j:j + 1])
    if full: h = n.stem(x[:, None])
    else:
        with torch.no_grad(): h = n.stem(x[:, None])
    z = n.body(h).reshape(y.shape); i, b = (y == 1).float(), (y == 0).float(); s = float(px.SMOOTH); l = Fn.binary_cross_entropy_with_logits(z, i * (1 - s) + (1 - i) * s, reduction='none')
    g = torch.autograd.grad(.5 * (l * i).sum() / NI + .5 * (l * b).sum() / NB, P); return torch.cat([v.reshape(-1) for v in g]).numpy()
for full in (0, 1):
    for W in (1, 8, 14):
        with mp.get_context('fork').Pool(W) as p:
            p.map(task, [(j, full) for j in range(W)], 1); k = 1 if W == 1 else 4; t = time.time()
            for _ in range(k): G = p.map(task, [(j, full) for j in range(32)], 1); s = G[0].copy(); [np.add(s, g, out=s) for g in G[1:]]
            print('all layers' if full else '2D body only', 'workers', W, f'{(time.time() - t) / k:.2f} s a step', hashlib.md5(s.tobytes()).hexdigest()[:8], 'weights', len(s), 'load', round(os.getloadavg()[0]), flush=True)
