"""DOES TODAY'S PAINT FOLLOW THE PAPYRUS' SURFACE PX BY PX? Painted crops only (L3_READ's draw 7878, cell 1A, 0814), no reader, no real letter.
Surface height z0 per px, two ways, smoothed by 2 px: CENTRE = centre of mass over the 17 layers of the papyrus above its darker quarter; EDGE = depth of the steepest change on the side where the crop is darker outside. Letter px are split at their crop's median z0 into high and low; SLOPE = (paint's mean depth, high - low) / (z0, high - low), all crops pooled, places redrawn, 95 %.
"""
import argparse, json, os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import cv2, numpy as np, read_learn3d as RL; from scipy import ndimage as ndi
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink')]; p.add_argument('--n', type=int, default=320); a = p.parse_args(); cg, px, a2, run = RL.A.frozen(); RL.T3.stem3.add(px, a2); cv2.setNumThreads(1); L, g = RL.crops(a, px, a2, '1A', 'PHerc0814', json.load(open(a.split))); z = np.arange(17.)[:, None, None]; sm = lambda q: cv2.GaussianBlur(q.astype(np.float32), (0, 0), 2.); R = {}; U = {}
for (v, l, h, *_), pl in zip(L, g):
    h = np.asarray(h, np.float32); d = np.asarray(v, np.float32) - h; m = np.asarray(l) == 1
    if m.sum() < 150: continue
    hs = np.stack([sm(x) for x in h]); w = np.clip(hs - np.percentile(hs, 25), 0, None); Z = dict(CENTRE=(w * z).sum(0) / w.sum(0).clip(1e-6)); gr = np.diff(hs, axis=0); top = hs[:3].mean() < hs[-3:].mean(); G = np.clip(gr if top else -gr, 0, None); G = G * (G >= np.partition(G, -3, axis=0)[-3]); Z['EDGE'] = (G * (z[:-1] + .5)).sum(0) / G.sum(0).clip(1e-6)
    pr = d[:, m].mean(1)
    for k, z0 in Z.items():
        x = z0[m]; hi = x > np.median(x); mv = lambda s: np.stack([np.interp(np.arange(17) - t, np.arange(17), pr, 0, 0) for t in s], 1); sub = np.random.default_rng(1).permutation(len(x))[:400]; D = dict(paint=(d[:, m], hi, x), FIXED=(np.repeat(pr[:, None], m.sum(), 1), hi, x), LOCKED=(mv(x[sub] - x.mean()), hi[sub], x[sub])); U.setdefault(k, []).append((x.std(), np.percentile(x, 95) - np.percentile(x, 5)))
        for n, (q, i, y) in D.items():
            c = lambda q: (lambda b: (np.clip(b, 0, None) * np.arange(17)).sum() / max(np.clip(b, 0, None).sum(), 1e-9))(q.mean(1)); R.setdefault((k, n), []).append((pl, c(q[:, i]) - c(q[:, ~i]), y[i].mean() - y[~i].mean(), pr.sum()))
for k in U:
    print(f'surface by {k}: spread of z0 inside a letter {np.median([u[0] for u in U[k]]):.2f} layers, 5 to 95 % {np.median([u[1] for u in U[k]]):.2f} layers (medians)')
    for n in ('paint', 'FIXED', 'LOCKED'):
        q = [r for r in R[k, n] if r[3] > 0]; P = np.unique([r[0] for r in q]); f = lambda S: sum(r[1] * r[2] for r in S) / sum(r[2] ** 2 for r in S); by = {u: [r for r in q if r[0] == u] for u in P}; B = [f(sum((by[u] for u in np.random.default_rng([7, b]).choice(P, len(P))), [])) for b in range(1000)]; print(f'   {n:6s} slope {f(q):+.2f} [{np.percentile(B, 2.5):+.2f}, {np.percentile(B, 97.5):+.2f}], {len(q)} crops, {len(P)} places')
