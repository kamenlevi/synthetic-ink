"""lab sim speed test (not a result): time to build one cell's world + pool, and seconds per training step of the 2D gate reader (net S) on CPU.
"""
import os, sys, time, json, resource
LAB = 'LABS/LAB_SIM_0211'; sys.path.insert(0, f'{LAB}/fcode/code/proxy4/next')
os.environ.setdefault('LE_DIALS', 'LABS/first_painters/data/teach/dials')
PACK = 'LABS/first_painters/data/cgen5/pack'; SPLIT = 'LABS/first_painters/data/a3speed/kit_real_v3/SPLIT3.json'; INKR = 'DISK/prizes_renders/the painter lab/a3main'
fam, arm, c, seed, steps, th = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
import importlib; T = importlib.import_module(fam); G = T if fam == 'gate4' else T.G; A, M = G.A, G.M
import torch, cv2, numpy as np; torch.set_num_threads(th); cv2.setNumThreads(1)
t0 = time.time(); cg5, px, a2, run = A.frozen(); sp = json.load(open(SPLIT))
D, TU, W, src, ink = G.world(PACK, px, a2, c, SPLIT, INKR, sp, seed); t1 = time.time()
p = G.pool(arm, a2, px, D, TU, W, M.ts(c, seed), ink, src); t2 = time.time()
print(f'world {t1 - t0:.1f} s, pool {t2 - t1:.1f} s, windows {len(W)}, places {len({D.seg[w] for w in W})}, letters {sum(len(b) for b in ink.plain_by)}, maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
tb = time.time(); B = [p.batch(None) for _ in range(5)]; print(f'batch make {(time.time() - tb) / 5:.3f} s each', flush=True)
import torch.nn.functional as F
m = px.build_net(a2.NETS['S']).train(); opt = torch.optim.AdamW(m.parameters(), lr=px.LR, weight_decay=px.WD); x, y = torch.from_numpy(B[0][0]), torch.from_numpy(B[0][1])
ts = time.time()
for k in range(steps):
    z = m(x); ink_, bl = (y == 1).float(), (y == 0).float(); l = F.binary_cross_entropy_with_logits(z, ink_ * (1 - px.SMOOTH) + (1 - ink_) * px.SMOOTH, reduction='none'); loss = .5 * (l * ink_).sum() / ink_.sum().clamp(min=1) + .5 * (l * bl).sum() / bl.sum().clamp(min=1); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
print(f'net step {(time.time() - ts) / steps:.3f} s each on {th} threads; maxrss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB', flush=True)
ti = time.time(); r = np.random.default_rng([1, 2]); q = [p.one(np.random.default_rng([5150, j])) for j in range(16)]; print(f'one() crop {(time.time() - ti) / 16:.3f} s each; crop {q[0][0].shape} lab {q[0][1].shape} meta {q[0][3]}', flush=True)
with torch.no_grad():
    te = time.time(); o = m.eval()(torch.from_numpy(np.stack([np.ascontiguousarray(a[0]) for a in q]).astype(np.float32))); print(f'infer 16 crops {time.time() - te:.2f} s, out {tuple(o.shape)}', flush=True)
