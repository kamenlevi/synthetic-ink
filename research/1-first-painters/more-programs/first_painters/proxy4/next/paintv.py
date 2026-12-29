"""Painter versions P3, P4, P34 = both (PLAN_BETTER_FASTER.md); P1 was withdrawn before any run, its grain effect is not there on the training halves (fit_paintv.py). Array maths on the saved painted letters; nothing is trained. Each changes ONE thing of today's training paint; the rest, the outline, the labels and the strength at each scroll's cap stay.
 P1 grain   the papyrus's own pattern under the stroke, at the ink's depth, is made stronger or weaker, band by band (0-1, 1-2, 2-4, 4-8 px), by a factor drawn per letter: exp(m + s z). No real pixels.
 P3 halo    around the stroke the paint gets brighter or darker by an amount drawn per letter, at the ink's depth, falling off with distance; mean change 0.
 P4 layers  inside the stroke every layer gets its own smooth random pattern (3 px), mean 0 per layer, so that neighbouring layers no longer move exactly together.
LAW = numbers per cell, measured on that cell's own training letters, real against bare papyrus (fit_paintv.py)."""
import cv2, numpy as np; BANDS = ((0, 1), (1, 2), (2, 4), (4, 8))
blur = lambda a, s: a if s == 0 else np.stack([cv2.GaussianBlur(np.ascontiguousarray(x), (0, 0), s, borderType=cv2.BORDER_REFLECT) for x in a])
def depth(w): v = np.abs(w) / np.abs(w).max(); return v.astype(np.float32)
def apply(kind, L, B, K, M, e, iqr, w, r):
    """B (17,160,160) bare papyrus, grey; K stroke, M painted area, bool; e (17, px of M) today's paint, grey; w ink's depth weights, unit length; r random stream of its own -> new e"""
    if kind == 'P34': return apply('P4', L, B, K, M, apply('P3', L, B, K, M, e, iqr, w, r), iqr, w, r)
    E = np.zeros(B.shape, np.float32); E[:, M] = e; z = r.standard_normal(8); B = B.astype(np.float32); v = depth(w)[:, None, None]
    if kind == 'P1':
        soft = cv2.GaussianBlur(K.astype(np.float32), (0, 0), 1.); S = [blur(B, s) for s in (0, 1, 2, 4, 8)]; D = np.zeros_like(E)
        for i, (m, s) in enumerate(zip(L['grain_m'], L['grain_s'])): H = S[i] - S[i + 1]; D += (np.exp(np.clip(m + s * z[i], -1.5, 1.5) / 2) - 1) * H
        D *= v * soft; D -= (D[:, K].mean(1) / soft[K].mean())[:, None, None] * soft; E += D
    elif kind == 'P3':
        sd = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, 5); E += (iqr * L['halo_s'] * z[0] * np.interp(sd, [0, 1, 2, 8, 14, 20], [0, .5, 1, 1, L['halo_far'], 0]).astype(np.float32)) * w.astype(np.float32)[:, None, None]
    elif kind == 'P4':
        F = blur(r.standard_normal(B.shape).astype(np.float32), 3.); F /= F.std(); F -= F[:, K].mean(1)[:, None, None]; E += iqr * L['layers_a'] * F * K
    else: raise SystemExit('REFUSED: no such version')
    return E[:, M]
