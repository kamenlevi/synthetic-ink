"""lab fine kind.py: WHICH KIND of extra detail does clear ink have? Three made versions of the near bare spot, each tuned to real's strength per band and layer (average log ratio in the core, same side), so only the KIND differs:
  AMPLIFY = the spot's own fine pattern raised (band by band) | GRAIN = a new grain of its own, constant size in grey for all letters, no direction, about 2 px in every direction | HALF = half of the log gain from each.
The other rows (direction, links between layers, evenness, tails, correlation, spread between letters, slope with brightness) are NOT tuned: they decide. A measurement, not a painter, no reader; new grain is made-up noise, never papyrus from elsewhere.
"""
import sys, os, glob; av = sys.argv[1:]; sys.argv = sys.argv[:1]; sys.path.insert(0, 'LABS/fine/code'); from meas import measure, bands, G; import numpy as np, read_clear as R
F = 'LABS/fine'; box = np.zeros((128, 128), bool); box[32:96, 32:96] = True; KZ = np.array([1, .75, -.2]); KZ /= np.linalg.norm(KZ); NB = 6; NAMES = ('AMPLIFY', 'GRAIN', 'HALF')
W = lambda sd: np.interp(sd, [-8, -6, -5, -1, 1], [1, .9, .35, .2, 0]).astype(np.float32)[..., None]
def grain(seed):
    g = np.random.default_rng(seed); z = g.standard_normal((128, 128, 19)).astype(np.float32); z = sum(KZ[j] * z[..., j:j + 17] for j in range(3)); bs = bands(z)[2][:NB]; return [b / b.std() for b in bs]
def make(b, sd, i, s, Q):
    """b (128,128,17) float32; Q = {name: (gain[band, layer], grain[band, layer])} -> three uint8 crops"""
    bs = bands(b)[2][:NB]; n = grain([894000, ord(s), int(i)]); w = W(sd); return [np.clip(np.round(b + w * sum(g[k] * bs[k] + a[k] * n[k] for k in range(NB))), 0, 255).astype(np.uint8) for g, a in (Q[m] for m in NAMES)]
def data(s): M = np.load(f'{F}/big/FM_clear{s}.npz'); return M, np.load(f'{F}/big/F_clear{s}.npy', mmap_mode='r')
def tune(s):
    Z = R.load(s); lr = .5 * np.log(Z['band'][:, 0, :NB] / Z['band'][:, 1, :NB]); T = np.maximum(lr.mean(0), 0); P = np.sqrt(Z['band'][:, 1, :NB].mean(0)); Q = dict(AMPLIFY=[np.exp(T) - 1, 0 * T], GRAIN=[0 * T, P * np.sqrt(np.exp(2 * T) - 1)], HALF=[np.exp(T / 2) - 1, P * np.sqrt(np.exp(T) - 1)]); M, A = data(s); I = np.random.default_rng(894100).choice(len(A), 40, False)
    pre = [(i, np.moveaxis(np.array(A[i, 1]), 0, -1).astype(np.float32), M['sd'][i]) for i in I]
    for it in range(9):
        e = {m: [] for m in NAMES}
        for i, b, sd in pre:
            c = (sd <= -2) & box; c = c if c.sum() >= 40 else (sd <= 0) & box; p0 = np.array([(q[c] ** 2).mean(0) for q in bands(b)[2][:NB]])
            for m, v in zip(NAMES, make(b, sd, i, s, Q)): e[m].append(.5 * np.log(np.array([(q[c] ** 2).mean(0) for q in bands(v.astype(np.float32))[2][:NB]]) / p0))
        for m in NAMES:
            a = np.mean(e[m], 0); print(s, it, m, 'layers 8-12, bands: made', a[:, 8:13].mean(1).round(3).tolist(), 'real', T[:, 8:13].mean(1).round(3).tolist())
            if it < 8:
                f = np.clip((T + .004) / (np.maximum(a, 0) + .004), .5, 2)
                Q[m][0] = Q[m][0] * f; Q[m][1] = Q[m][1] * np.sqrt(f)
    np.savez(f'{F}/out/KIND_Q_{s}.npz', **{f'{m}_{j}': Q[m][j] for m in NAMES for j in (0, 1)})
def go(s, w, nw):
    q = np.load(f'{F}/out/KIND_Q_{s}.npz'); Q = {m: (q[f'{m}_0'].astype(np.float32), q[f'{m}_1'].astype(np.float32)) for m in NAMES}; M, A = data(s); I = np.arange(len(A))[w::nw]; O = {}
    for i in I:
        X = np.array(A[i]); V = make(np.moveaxis(X[1], 0, -1).astype(np.float32), M['sd'][i], i, s, Q); k = np.where(box, M['sd'][i], 999.)
        for n, z in measure(np.concatenate([X, np.stack([np.moveaxis(v, -1, 0) for v in V])]), k <= 0, k, M['bad'][i]).items(): O.setdefault(n, []).append(z)
    np.savez(f'{F}/out/KIND_{s}_{w}.npz', idx=I, place=M['place'][I], **{n: np.stack(z) for n, z in O.items()})
def read():
    t = lambda q: f'{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]'; TUNED = ('a ', 'b ', 'brightness', 'e ')
    for s in 'AB':
        p = [np.load(f) for f in sorted(glob.glob(f'{F}/out/KIND_{s}_[0-9]*.npz'))]; Z = {k: np.concatenate([q[k] for q in p]) for k in p[0].files}; P = R.props(Z); B = R.Boot(Z['place']); real = {(r['row'], r['layers']): r for r in __import__('json').load(open(f'{F}/out/C_ROWS.json'))}; print(f"\n=== side {s}, {len(Z['place'])} patches; layers 8-12, rows that real shows; * = tuned, no evidence\nrow | real | " + ' | '.join(NAMES)); miss = np.zeros(3)
        for k, v in P.items():
            if k[1] != '8-12' or not real[k]['shown']: continue
            tu = k[0].startswith(TUNED); d = [B(v[:, 0] - v[:, 4 + j]) for j in range(3)]; miss += 0 if tu else np.array([(q[1] * q[2] > 0) for q in d]); print(f"{'*' if tu else ' '} {k[0]:58s} | {t(B(v[:, 0] - v[:, 1]))} | " + ' | '.join(f'{t(B(v[:, 4 + j] - v[:, 1]))} {"off" if d[j][1] * d[j][2] > 0 else "ok "}' for j in range(3)))
        print('untuned rows off:', dict(zip(NAMES, miss.astype(int).tolist())))
        f = .5 * np.log(Z['fine'][:, :, 0, 8:13].mean(-1)); m = Z['mean'][:, :, 0, 8:13].mean(-1); w = np.vstack([np.ones(len(f)), B.W]); v = lambda x: (w @ x ** 2) / w.sum(1) - ((w @ x) / w.sum(1)) ** 2; c = lambda x, y: (w @ (x * y)) / w.sum(1) - (w @ x) * (w @ y) / w.sum(1) ** 2; ci = lambda b: f'{b[0]:+.4f} [{np.quantile(b[1:], .025):+.4f}, {np.quantile(b[1:], .975):+.4f}]'
        for nm, a in (('real', 0), ('near bare', 1)) + tuple((n, 4 + j) for j, n in enumerate(NAMES)): g = 0 if a == 0 else 1; print(f'  {nm:10s} sd of log detail between letters {ci(np.sqrt(v(f[:, a] - f[:, 3])))} | detail per grey {ci(c(m[:, a] - m[:, 2], f[:, a] - f[:, 3]) / v(m[:, a] - m[:, 2]))}')
if __name__ == '__main__': dict(tune=lambda: tune(av[1]), go=lambda: go(av[1], int(av[2]), int(av[3])), read=read)[av[0]]()
