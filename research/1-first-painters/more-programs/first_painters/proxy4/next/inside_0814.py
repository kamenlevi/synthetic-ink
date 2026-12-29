"""PLAN_DIAG_0814 D3: what is different INSIDE real 0814 letters? kit3's TUNE letters, CPU, diagnosis; LEADS ONLY, nothing is chosen by it, DEV stays closed. Grey in units of the window's own spread. Every line = inside minus beside (ring at least 8 px off), real crop MINUS the same number on the letter's bare spot, places redrawn, 95 %. 0139 is the positive control.
LINES, fixed before the run:
 A  strength at the filed depth weights (what V2 measured)
 B  strength at the letter's OWN best depth (weights moved -5..+5 layers, the largest is kept; bare spots get the same search)
 C  strength with the outline's OWN best place (moved up to 6 px, steps of 3; bare spots the same search)
 D  AGREEMENT OF TWO HALVES: the letter is cut into left and right; per layer inside minus beside in each half; product of the two halves, mean over the 17 layers. Ink of ANY depth and ANY sign that is the same in both halves makes it positive; papyrus's own share is taken out by the bare spot. It needs no search
 E  spread of A over letters (variance, real minus bare): letters that are sometimes brighter and sometimes darker
 F  strength by distance from the outline, 6 bands: ink that sits beside the outline
 G  log variance of fine (< 1 px), middle (1-3 px) and coarse (3-8 px) patterns at the ink's layers; H correlation of neighbouring layers there
PLANTED CONTROLS on the same bare spots (painter v2's flat ink scaled per letter): .068, .170, and .170 moved by a random -3..+3 layers (diluted in depth) and .170 with a random sign per letter (not brightness on average). They show what each line can see.
READING, fixed before the run, for 0814: B, C or D above 0 while A is not -> H1, ink is there but diluted (B depth, C place, D any). D and E at 0 while the control planted at .170 is seen by D -> no common brightness of that size in any depth: H2, look at G and H. If D doesn't see the planted ink either: not decided.
"""
import os, sys; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); import numpy as np, kit3 as K, cv2
BAND = [(-99, -4), (-4, 0), (0, 3), (3, 6), (6, 10), (10, 16)]
def shift(w, s): o = np.zeros_like(w); n = len(w); o[max(s, 0):n + min(s, 0)] = w[max(-s, 0):n - max(s, 0)]; return o
def one(x):
    z = dict(np.load(f"{K._G['d']}/{x['f']}")); k, N, Nh, M, w = z['K'], z['N'], z['Nh'], z['M'], K._G['q'][0]; r = np.random.default_rng([814, x['id']]); sd = cv2.distanceTransform((~k).astype(np.uint8), 2, 5) - cv2.distanceTransform(k.astype(np.uint8), 2, 5); xs = np.where(k)[1]; mid = np.median(xs); side = np.indices(k.shape)[1] < mid; u = np.abs(w) >= np.sort(np.abs(w))[-5]
    def num(X, t, n):
        X = (X.astype(np.float32) - np.float32(t[0])) / np.float32(t[1]); p = X[:, k].mean(1) - X[:, n].mean(1); o = [w @ p, max(shift(w, s) @ p for s in range(-5, 6))]; F = np.tensordot(w, X, 1); bg = F[n].mean(); g = []
        for dy in range(-6, 7, 3):
            for dx in range(-6, 7, 3): m = np.roll(k, (dy, dx), (0, 1)); g.append(F[m].mean() - bg)
        o.append(max(g)); h = []
        for q in (side, ~side): a, b = k & q, n & q; h.append(X[:, a].mean(1) - X[:, b].mean(1) if a.sum() > 30 and b.sum() > 30 else np.full(17, np.nan))
        o.append(np.mean(h[0] * h[1])); o += [F[(sd > a) & (sd <= b)].mean() - bg if ((sd > a) & (sd <= b)).any() else np.nan for a, b in BAND]; Y = X[u]; f = [np.stack([cv2.GaussianBlur(y, (0, 0), s) for y in Y]) for s in (1, 3, 8)]
        for q in (Y - f[0], f[0] - f[1], f[1] - f[2]): o.append(np.log(q[:, k].var(1)).mean() - np.log(q[:, n].var(1)).mean())
        c = lambda m: np.mean([np.corrcoef(X[j][m], X[j + 1][m])[0, 1] for j in np.flatnonzero(u) if j < 16]); return np.array(o + [c(k) - c(n)])
    s = z['st']; E = K.paint(z, x, []); t = float(w @ E[:, k].mean(1)) / s[1][1]; E = E / max(t, 1e-2); d = int(r.integers(-3, 4)); E2 = np.zeros_like(E); n = 17; E2[max(d, 0):n + min(d, 0)] = E[max(-d, 0):n - max(d, 0)]; P = lambda e: K.crop(z['B'], M, e[:, M]); return [num(z['V'], s[0], N), num(z['B'], s[1], Nh)] + [num(P(e), s[1], Nh) for e in (.068 * E, .170 * E, .170 * E2, .170 * E * r.choice([-1, 1]))] + [np.full(14, t)]
if __name__ == '__main__':
    from multiprocessing import Pool; d = sys.argv[1]; J = K.load(d, 'TUNE')['J']
    with Pool(2, K.init, (d, [])) as p: O = np.array(p.map(one, J, chunksize=8))
    NM = ['A strength, filed depth', 'B own best depth', 'C own best place', 'D two halves agree (x100)'] + [f'F {a} to {b} px from the edge' for a, b in BAND] + ['G fine pattern, log var', 'G middle pattern', 'G coarse pattern', 'H neighbour layers']; O[:, :6, 3] *= 100; KIND = ['real', '', 'planted .068', 'planted .170', '.170, depth -3..3', '.170, random sign']; print('D3, TUNE letters, diagnosis, leads only. Minus bare spot, 95 %, places redrawn; * = leaves out 0. 2 scrolls x 15 lines looked at.')
    for sc in ('PHerc0139', 'PHerc0814'):
        i = np.array([x['sc'] == sc for x in J]); j = [x for x in J if x['sc'] == sc]; o = O[i]; pl, h = np.unique([x['place'] for x in j], return_inverse=True); W = K.Q1.weights(np.array([x['cls'] for x in j]), h, len(pl)); print(f'{sc}: {len(j)} letters, {len(pl)} places, by class {np.bincount([x["cls"] for x in j], minlength=3).tolist()}')
        f = lambda v: (lambda l, u: f'{v[0]:+.3f} [{l:+.3f},{u:+.3f}]{"*" if l > 0 or u < 0 else " "}')(*np.percentile(v[1:], [2.5, 97.5]))
        def mean(a): ok = np.isfinite(a); return (W @ np.where(ok, a, 0)) / (W @ ok)
        for q, nm in enumerate(NM): print(f'  {nm:30s}', ' | '.join(f'{KIND[g]} {f(mean(o[:, g, q] - o[:, 1, q]))}' for g in (0, 2, 3, 4, 5)))
        v = lambda g: mean(o[:, g, 0] ** 2) - mean(o[:, g, 0]) ** 2; print(f'  {"E spread over letters (x100)":30s}', ' | '.join(f'{KIND[g]} {f(100 * (v(g) - v(1)))}' for g in (0, 2, 3, 4, 5)))
