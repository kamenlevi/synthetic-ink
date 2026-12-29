"""lab sim2 preflight for P2 (PREFLIGHT_P2.txt items 1-4): reads ONLY crops and labels (no observer, no gain). Prints, per cell:
(1) share of crops where X_P2T / X_P2R differ from today's cap crop on stroke voxels, and how much of the change lies outside stroke + 3 px rim;
(2) share of crops where P2T differs from P2R;
(3) stroke mean per layer, P2 minus today, in window-IQR units (crop's own st);
(4) finest-pattern energy (crop minus Gaussian blur sigma 2, per layer) inside the stroke core / in the ring 4-12 px around it, medians for bare, today, P2T, P2R.
"""
import sys, argparse
import numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument('bank'); ap.add_argument('cap'); ap.add_argument('--n', type=int, default=160); ap.add_argument('--vt', default='P2T'); ap.add_argument('--vr', default='P2R'); a = ap.parse_args(); B = a.bank
m1 = np.load(f'{B}/meta1.npz'); st = m1['st']; N = min(a.n, len(st)); Y = np.load(f'{B}/Y.npy', mmap_mode='r'); X0 = np.load(f'{B}/X0.npy', mmap_mode='r')
XC, XT, XR = (np.load(f'{B}/X_{v}.npy', mmap_mode='r') for v in (a.cap, a.vt, a.vr))
ch1 = []; out = []; ch2 = []; dm = []; sg = []; ER = {k: [] for k in ('bare', 'today', 'P2T', 'P2R')}
def fine(x): x = x.astype(np.float32); return x - np.stack([cv2.GaussianBlur(l, (0, 0), 2) for l in x])
for j in range(N):
    y = np.asarray(Y[j]); K = y == 1
    if K.sum() < 20: continue
    d = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); rim = d <= 3; ring = (d >= 4) & (d <= 12) & (y != 255)
    c, t, r = (np.asarray(X[j]).astype(np.int16) for X in (XC, XT, XR)); dt = np.abs(t - c).sum(0)
    ch1.append(bool((dt[K] > 0).any()) and bool((np.abs(r - c).sum(0)[K] > 0).any())); out.append(float(dt[~rim].sum() / max(dt.sum(), 1)))
    ch2.append(bool((t != r).any())); q = st[j][1]
    dm.append(float(np.abs((t[:, K].mean(1) - c[:, K].mean(1)) / q).max())); sg.append(float(((t[:, K].mean(1) - c[:, K].mean(1)) / q).mean()))
    for k, x in (('bare', X0[j]), ('today', c), ('P2T', t), ('P2R', r)):
        f = fine(np.asarray(x)); ER[k].append(float(np.median(f[:, K].std(1) / np.maximum(f[:, ring].std(1), 1e-6)))) if ring.sum() >= 50 else None
n = len(ch1)
print(f'{B}: {n} crops with >= 20 stroke px (of the first {N})')
print(f'  (1) P2T and P2R both differ from today on stroke voxels: {sum(ch1)} / {n}; share of |change| outside stroke + 3 px rim: median {np.median(out):.4f}, max {max(out):.4f}')
print(f'  (2) P2T differs from P2R: {sum(ch2)} / {n}')
print(f'  (3) stroke mean per layer, |P2T - today| / window IQR (max over layers): median {np.median(dm):.5f}, max {max(dm):.5f}; signed mean over crops and layers {np.mean(sg):+.5f} (the crop shows part of the stroke, so single crops can move; the signed mean is the strength check)')
print('  (4) finest-pattern energy, stroke core / ring 4-12 px, median over crops: ' + ' | '.join(f'{k} {np.median(v):.3f}' for k, v in ER.items()))
ok = sum(ch1) >= .9 * n and sum(ch2) >= .9 * n
print('  VOID: the crops do not carry P2 (item 1 or 2 under 90 %)' if not ok else '  items 1-2 hold: the crops carry P2'); sys.exit(0 if ok else 3)
