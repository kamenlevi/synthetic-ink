"""1) sd ratio that cg4.generate's Euler scheme gives for a PERFECT velocity on Gaussian data (per band: data sd s, starting-noise sd p; exact answer = 1). Formulas only.
2) independent check of the texture deficit on the kernel's saved example crops: strength 0 on blank (blank0) vs the untouched spot (blank), DoG bands written here, no code shared with check.py."""
import numpy as np, cv2
def euler(s, p, N, mid=False):
    v = lambda t: (t * s * s - (1 - t) * p * p) / (t * t * s * s + (1 - t) ** 2 * p * p); g = p
    for k in range(N):
        t, h = k / N, 1 / N
        g = g * (1 + h * v(t + h / 2) * (1 + h / 2 * v(t))) if mid else g * (1 + h * v(t))
    return g / s
for r in (.5, .75, 1, 1.5, 2): print(f'noise sd / data sd {r}: Euler', {N: round(euler(1, r, N), 4) for N in (16, 32, 64, 128, 256)}, '| midpoint', {N: round(euler(1, r, N, True), 4) for N in (8, 16, 32)})
V = ['real', 'gen', 'gen0', 'blank', 'blank0', 'blank0t', 'paste', 'tp']
for f in (0, 1):
    e = np.load(f'LABS/first_painters/data/cgen4/cloud_out_v1/cgen4/check/EX_{f}.npz')['ex'].astype(np.float32)          # (n, 9, 17, 160, 160): 8 versions + one more plane set
    res = {}
    for i in range(len(e)):
        a, b = e[i, 3], e[i, 4]; ch = (a != b).any(0); m = cv2.erode(ch.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if m.sum() < 400: continue
        for lo, hi in ((.5, 1), (1, 2), (2, 4), (4, 8)):
            q = []
            for x in (b, a): q.append(np.mean([(cv2.GaussianBlur(l, (0, 0), lo) - cv2.GaussianBlur(l, (0, 0), hi))[m].var() for l in x]))
            res.setdefault((lo, hi), []).append(q)
        res.setdefault('sd', []).append([np.mean([l[m].var() for l in b]), np.mean([l[m].var() for l in a])])
    print('fold', f, 'crops', len(res['sd']), {k: round(float(np.sum(np.array(v)[:, 0]) / np.sum(np.array(v)[:, 1])), 3) for k, v in res.items()}, '(power, blank0 / untouched; interior >= 4 px from the border; sd key = variance ratio)')
