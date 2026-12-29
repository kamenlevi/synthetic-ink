"""HOW MUCH FOREIGN DETAIL DOES TODAY'S PAINT BRING? Painted crops only, no reader, no real letter: L3_READ's own draw (7878) of cell 1A, 0814. Delta = painted minus the same crop unpainted, per layer.
Bands as lab ingredient: FINE under 6.3 px, MIDDLE 6.3 to 25, COARSE over 25 with the mean. FLAT = what a perfectly smooth letter of the same outline, layer profile and mean would carry in the band (outline edges have fine detail too); TEXTURE = delta minus FLAT.
"""
import argparse, json, os, sys, types; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, cv2, read_learn3d as RL; T3, A = RL.T3, RL.A
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink')]; p.add_argument('--n', type=int, default=320); a = p.parse_args(); cg, px, a2, run = A.frozen(); T3.stem3.add(px, a2); cv2.setNumThreads(1); L, g = RL.crops(a, px, a2, '1A', 'PHerc0814', json.load(open(a.split)))
f = np.hypot(np.fft.fftfreq(128)[:, None], np.fft.fftfreq(128)[None]); B = dict(FINE=f > 1 / 6.3, MIDDLE=(f <= 1 / 6.3) & (f > 1 / 25), COARSE=f <= 1 / 25); band = lambda x, b: np.fft.ifft2(np.fft.fft2(x) * B[b]).real; R = {b: [] for b in B}
for v, l, h, *_ in L:
    v, h = np.asarray(v, float), np.asarray(h, float); d = v - h; m = np.asarray(l) == 1; z = np.abs(d).max(0) > 1e-6
    if m.sum() < 150: continue
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.); k = [float((x * w).sum() / (w * w).sum()) for x in d]; F = np.stack([c * w for c in k]); X = d - F
    for b in B: q = [np.stack([band(y, b) for y in u])[:, m] for u in (d, F, X, h, v)]; s = lambda u: float((u ** 2).mean()); c = lambda x, y: float(((x - x.mean(1, keepdims=True)) * (y - y.mean(1, keepdims=True))).mean() / (x.std() * y.std() + 1e-12)); R[b].append((s(q[0]), s(q[1]), s(q[2]), s(q[3]), c(q[2], q[3]), q[4].std() / q[3].std()))
print(len(R['FINE']), 'painted crops,', len(set(g)), 'places; values in units of the papyrus spread (IQR), inside the letter, all 17 layers, medians')
tot = np.median(np.sum([[x[0] for x in R[b]] for b in B], 0))
for b in B: r = np.array(R[b]); q = np.median(r, 0); print(f'{b:7s} share of the paint\'s energy {q[0] / tot:.2f} | paint rms {q[0] ** .5:.3f}, flat letter {q[1] ** .5:.3f}, texture {q[2] ** .5:.3f} | papyrus rms {q[3] ** .5:.3f} | texture against papyrus {(q[2] / q[3]) ** .5:.2f} | fits its papyrus (correlation) {q[4]:+.3f} [{np.percentile(r[:, 4], 10):+.2f}, {np.percentile(r[:, 4], 90):+.2f}] | spread painted / bare {q[5]:.3f}')
