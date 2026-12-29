"""lab learned3 room.py: how much is there for L3 to learn from? The loss's own distance between real letters and (a) the untouched spots, (b) the base paint, per family of measures, on all letters of a side; and the same between two random halves of the REAL letters' places (= what 'no difference' looks like). No fit, no judge, no reader.
measure SIDE ARM (real | host | paint) -> big/RM_<side>_<arm>.npy | read SIDE"""
import sys, time; sys.path.insert(0, 'LABS/learned3/code'); import numpy as np, torch, l3; torch.set_num_threads(1); B = 'LABS/learned3/big'
FAM = dict(brightness=(0, 1), bands=(1, 6), strength=(6, 7), links=(7, 13), correlation=(13, 19), tails=(19, 22))
def cols(a, b):          # the order in l3.measures: 17 a block, links 16, 16, 15, 15, 14, 14
    w = [17] * 7 + [16, 16, 15, 15, 14, 14] + [17] * 9; e = np.r_[0, np.cumsum(w)]; return slice(e[a], e[b])
if sys.argv[1] == 'measure':
    s, arm = sys.argv[2:4]; t = time.time(); L = lambda n: np.load(f'{B}/IN_{s}_{n}.npy', mmap_mode='r'); C = L('core'); H = L('host'); R = L('real'); D = L('base'); O = []
    with torch.no_grad():
        for i in range(0, len(C), 8): x = R[i:i + 8].astype(np.float32) if arm == 'real' else H[i:i + 8].astype(np.float32) + (D[i:i + 8].astype(np.float32) if arm == 'paint' else 0); O.append(l3.measures(torch.from_numpy(np.clip(np.rint(x), 0, 255)), torch.from_numpy(C[i:i + 8].astype(np.float32))).numpy())
    np.save(f'{B}/RM_{s}_{arm}.npy', np.concatenate(O)); print(s, arm, np.concatenate(O).shape, f'{time.time() - t:.0f} s')
else:
    s = sys.argv[2]; M = {a: np.load(f'{B}/RM_{s}_{a}.npy') for a in ('real', 'host', 'paint')}; assert M['real'].shape[1] == cols(0, 22).stop; pl = np.load(f'{B}/IN_{s}.npz')['place']; sd = M['host'].std(0) + .02; u, ix = np.unique(pl, return_inverse=True); g = np.random.default_rng([915500, ord(s)]); n = len(pl)
    def parts(a, b, W=None):          # mean difference (squared, noise by places taken off below) and spread difference
        w = np.ones(len(a)) if W is None else W[0]; v = np.ones(len(b)) if W is None else W[1]; w, v = w / w.sum(), v / v.sum(); a, b = a / sd, b / sd; ma, mb = w @ a, v @ b; return ma - mb, .5 * np.log((w @ (a - ma) ** 2 + .02) / (v @ (b - mb) ** 2 + .02))
    cnt = lambda c: c[ix].astype(float)
    print(f'side {s}: {n} letters, {len(u)} places. rms gap in sd of bare spots, noise taken off (places redrawn 300 x). MEANS: untouched spot | paint || SPREADS (log): untouched spot | paint || what redrawing alone gives: means, spreads')
    dr = [cnt(np.bincount(g.integers(0, len(u), len(u)), minlength=len(u))) for _ in range(300)]; bo = {a: [parts(M['real'], M[a], (w, w)) for w in dr] for a in ('host', 'paint')}
    for f, (i, j) in dict(FAM, all=(0, 22)).items():
        k = cols(i, j); o = []
        for q in (0, 1):
            for a in ('host', 'paint'): d = parts(M['real'], M[a])[q][k]; se = np.std([b[q][k] for b in bo[a]], 0); e = (d ** 2 - se ** 2).mean(); o.append((np.sign(e) * np.sqrt(abs(e)), np.sqrt((se ** 2).mean()), (abs(d) > 3 * se).mean()))
        print(f'  {f:12s} {k.stop - k.start:4d} | {o[0][0]:+.3f} | {o[1][0]:+.3f} || {o[2][0]:+.3f} | {o[3][0]:+.3f} || {o[1][1]:.3f}, {o[3][1]:.3f} || share of measures more than 3 errors off: means {o[0][2]:.2f} -> {o[1][2]:.2f}, spreads {o[2][2]:.2f} -> {o[3][2]:.2f}')
