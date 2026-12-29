"""gap_matters.py (lab scale128): how much can the gap between the rented card's map and this processor's map of window 105 move the judge's measure (how often a letter px ranks above a bare px)? No label is opened: 400 made-up letters (two or three strokes, 24 px wide, 120 to 200 px high) are laid at random on the window's papyrus, 5 a time as in a real window, and each set is scored with both maps."""
import numpy as np, sys
H = 'DISK/Prizes/scale128_maps/big1_home/two'; P = 'LABS/first_painters/data/pod_out/c1222-big1-%s/out/out'; g = np.random.default_rng(1205)
yy, xx = np.mgrid[:1024, :1024]
def stroke(y0, x0, y1, x1, r=12): d = np.array([y1 - y0, x1 - x0], float); n = max((d ** 2).sum(), 1); t = np.clip(((yy - y0) * d[0] + (xx - x0) * d[1]) / n, 0, 1); return (yy - y0 - t * d[0]) ** 2 + (xx - x0 - t * d[1]) ** 2 <= r * r
def auc(a, b): s = np.sort(b); return float((np.searchsorted(s, a, 'left') + np.searchsorted(s, a, 'right')).mean() / 2 / len(s))
SETS = []
for k in range(80):
    I = np.zeros((1024, 1024), bool); N = I.copy()
    for _ in range(5):
        y, x, h, w = g.integers(60, 800), g.integers(60, 860), g.integers(120, 201), g.integers(80, 141); q = np.zeros_like(I)
        for _ in range(g.integers(2, 4)): a, b, c, d = g.random(4); q |= stroke(y + a * h, x + b * w, y + c * h, x + d * w)
        I |= q
    SETS.append(I)
for s in sys.argv[1:]:
    C, G = (np.asarray(np.load(f, mmap_mode='r')[105]).astype(np.float32) for f in (f'{H}/LOOK__RALLP_H__s{s}.npy', (P % s) + f'/LOOK__RALLP_H__s{s}.npy')); f = np.isfinite(C); D = []
    for I in SETS:
        near = I.copy()
        for a in (0, 1):
            for k in (-8, 8): near |= np.roll(I, k, a)
        i, b = I & f, ~near & f
        if i.sum() > 2000: D.append((auc(C[i], C[b]), auc(G[i], G[b])))
    D = np.array(D); e = D[:, 1] - D[:, 0]; print(f'start {s}: {len(D)} made-up letter sets; score with the processor map {D[:, 0].mean():.3f} (spread {D[:, 0].std():.3f}); card minus processor: mean {e.mean():+.6f}, largest {np.abs(e).max():.6f}')
