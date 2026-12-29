"""fit_w.py SIDE OUT.npz --yes 'the judge line time'   |   fit_w.py SIDE dry (made-up targets: the mean outline of the PHerc0139 stock letters alone; nothing real, nothing saved). Donor weights (dial Wd). ONLY FILED SUMMARY NUMBERS of real letters are used: lab inkphys's printed means and SDs of the side's own TRAINING half, even places (OUTLINE_PARTS_v2_v4ro1.json cf22PLACE_A1). No real letter, no paint, no classifier.
Weight of donor letter i: w_i = exp(L . g_i), the smallest change (maximum entropy) of v7new's draw that makes the average admitted painted outline equal the average real one in SEVEN measures: area, box height, box width, convexity, roundness, length^2 / area, widest inner radius.
g_i = donor i's mean over its own draws (PER_DONOR.npz) of [admitted by the test's size rule] x (measure - real mean) / real SD, so letters the size rule never admits keep the average weight. Not fitted: turning steps, wiggle (they come from the turn, not from the donor).
GUARDS, fixed before the fit: every weight within 1/4 .. 4 of the mean; effective number of donor letters >= 1/2 of the unweighted pool's; no donor above 0.5 % of the draw. If a guard fails, the targets are approached only part of the way (100, 90, .. 10 %), the largest share that passes."""
import sys, os, json, hashlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, dv
s, out = sys.argv[1:3]; DRY = out == 'dry'; DRY or (len(sys.argv) == 5 and sys.argv[3] == '--yes' and sys.argv[4].startswith('2026-12-2')) or sys.exit('needs the judge\'s yes'); os.path.exists(out) and sys.exit('exists: one fit per side'); md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); F = 'LABS/inkphys/loop/r1/OUTLINE_PARTS_v2_v4ro1.json'; md5f(F).startswith('cf22PLACE_A1') or sys.exit('parts md5')
q = json.load(open(F))[{'A': 'P4B', 'B': 'P4A'}[s] + ' v2']; FIT = ('area', 'bbox_h', 'bbox_w', 'solidity', 'ol_ecc', 'ol_compact', 'ol_width_max'); z = np.load(f'{H}/out/PER_DONOR.npz'); M = z['M'].tolist(); RE = np.array([q[m]['real'] for m in M]); SD = np.array([(q[m]['painted'] - q[m]['real']) / q[m]['d'] for m in M])
R = z['R']
if DRY: k = ~z['new']; ak = R[k][..., -1] == 1; RE = R[k][..., :-1][ak].mean(0); SD = R[k][..., :-1][ak].std(0)
a = np.nan_to_num(R[..., -1]); X = np.nan_to_num((R[..., :-1] - RE) / SD) * a[..., None]; G = X.mean(1); ad = a.mean(1); comp = z['comp']
d = np.load(f'{H}/../v5/out/DONORS_{s}.npz'); n = np.load(f'{H}/out/NEW.npz'); m = n['meta']; I = d['I']; MIN = int(d['MIN']); L1, C1, _ = dv.donor_only(d['lab'].astype(np.uint8), I[:, 9]); L2, C2, _ = dv.donor_only(n['lab'].astype(np.uint8), m[:, 4]); OWN = np.concatenate([L1, L2]); ids = np.r_[I[:, 2], dv.NEWID + np.arange(len(m))]
it, sh = dv.bin_items(OWN, dv.usable(OWN, MIN) & ~np.r_[C1, C2 | m[:, 5].astype(bool)], json.load(open(f'{H}/../v6/dials/DIALS_{s}_v6apart.json'))['dials']['SP'], ids); pos = {int(c): i for i, c in enumerate(comp)}; p = np.zeros(len(comp))
for g, v in zip(it, sh):
    for x in g: p[pos[int(ids[x[0]])]] += v / len(g)
use = p > 0; J = [M.index(f) for f in FIT]; g, P = G[use][:, J], p[use] / p[use].sum(); mean = lambda w: (w * P) @ G[use] / ((w * P) @ ad[use]); e0 = mean(np.ones(len(P))); ess = lambda w: (w * P).sum() ** 2 / ((w * P) ** 2).sum()
def solve(t):          # the admitted mean of the fitted measures goes to (1 - t) x today's gap
    h = g - (1 - t) * e0[J] * ad[use][:, None]; L = np.zeros(len(J))
    for _ in range(200):
        w = np.exp(np.clip(h @ L, -20, 20)); gr = (P * w) @ h; Hs = (h * (P * w)[:, None]).T @ h + 1e-9 * np.eye(len(J)); st = np.linalg.solve(Hs, gr); f0 = (P * w).sum(); k = 1.
        while (P * np.exp(np.clip(h @ (L - k * st), -20, 20))).sum() > f0 + 1e-15 and k > 1e-6: k /= 2
        L = L - k * st
        if np.abs(gr).max() < 1e-10: break
    w = np.exp(h @ L); return np.clip(w / (w @ P), .25, 4), L
for t in np.arange(1, 0, -.1):
    w, L = solve(t); w = np.clip(w / (w @ P), .25, 4); E, mx = ess(w), (w * P).max() / (w @ P); ok = E >= .5 * ess(np.ones(len(P))) and mx <= .005; print(f'{s} share {t:.1f}: effective letters {E:.0f} of {ess(np.ones(len(P))):.0f}, heaviest {mx:.4f}, weights {w.min():.2f}..{w.max():.2f}, at a limit {np.mean((w <= .2501) | (w >= 3.999)):.3f}', 'OK' if ok else 'guard', flush=True)
    if ok: break
else: sys.exit('no share passes')
W = np.ones(len(comp)); W[use] = w; DRY or np.savez(out, comp=comp, w=W); e1 = mean(w); print(f'{"":10s}', *(f'{x[-8:]:>9s}' for x in M)); print('gap before', *(f'{v:+9.3f}' for v in e0)); print('gap after ', *(f'{v:+9.3f}' for v in e1), f'| sum d^2 {(e0 ** 2).sum():.3f} -> {(e1 ** 2).sum():.3f}'); grp = np.where(comp < dv.NEWID, 'stock', np.array([f'{str(n["scroll"][m[c - dv.NEWID, 0]])[5:]}_{n["group"][m[c - dv.NEWID, 0]]}' if c >= dv.NEWID else '' for c in comp]))[use]
print('share of the draw before / after', {k: (round(float(P[grp == k].sum()), 3), round(float((w * P)[grp == k].sum() / (w @ P)), 3)) for k in np.unique(grp)}); DRY or print(out, md5f(out))
