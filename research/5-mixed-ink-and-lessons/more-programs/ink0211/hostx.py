"""lab ink0211 hostx.py: 0139 papyrus made to look like 0211's (TRAITS_0211.md): narrower sheet, the next sheet closer, weaker and more one-way texture. A change of the bare window, before any paint.
hostx(V, s, dz=1.45, tex=.58, along=0.) : V (17, H, W) uint8, s = the sheet's surface layer. Depth is squeezed by dz round the sheet's middle, so that a 58 um sheet becomes 40 um; layers from beyond the 17 come from a mirror of the pack (flagged by the caller: share of px beyond). Then the texture (px minus the layer's smooth level, blur 24 px) is scaled by tex.
measure(V, pap): the TRAITS rows that need no reader: sheet width at half height, rise after the gap / sheet contrast, texture spread / sheet contrast, neighbouring-layer correlation."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ[v] = '1'
import sys, json, numpy as np, cv2; cv2.setNumThreads(1); NL = 17
def squeeze(V, c, dz):
    """layer l of the result = layer c + (l - c) * dz of V (linear), mirrored at the pack's ends"""
    p = c + (np.arange(NL) - c) * dz; q = np.abs(p); q = np.where(q > NL - 1, 2 * (NL - 1) - q, q); a = np.clip(np.floor(q).astype(int), 0, NL - 2); f = (q - a)[:, None, None].astype(np.float32); return V[a] * (1 - f) + V[a + 1] * f, float(((p < 0) | (p > NL - 1)).mean())
def hostx(V, c, dz=1.45, tex=.58, nxt=.35, top=None):
    """version 2: only the sheet's SMOOTH part (blur 24 px, layer by layer) is squeezed in depth round layer c; the fibre texture keeps its place and its link from layer to layer and is scaled by tex. nxt: the next sheet, a smooth rise after the gap up to nxt of the sheet contrast (None = leave it)."""
    X = V.astype(np.float32); ok = (X > 0).astype(np.float32); G = lambda a: cv2.GaussianBlur(a, (0, 0), 24., borderType=cv2.BORDER_REFLECT_101); m = np.stack([G(X[l] * ok[l]) / np.maximum(G(ok[l]), .02) for l in range(NL)]); t = X - m; m2, out = squeeze(m, c, dz)
    if nxt is not None:
        p = m2.mean((1, 2)); j = int(p[2:13].argmax()) + 2; g = j + int(p[j:min(j + 7, NL)].argmin()); con = p[j] - p[g]; r = np.zeros(NL); r[g:] = np.minimum((np.arange(NL)[g:] - g) / 4., 1.) * nxt * con; m2 = m2 + np.maximum(r - (p - p[g]) * (np.arange(NL) >= g), 0)[:, None, None]
    return np.where(X > 0, np.clip(np.rint(m2 + tex * t), 1, 255), 0).astype(np.uint8), out
def rows(V, M):
    """V (17, H, W), M (H, W) bool papyrus -> dict"""
    x = V[:, M].astype(np.float32); p = x.mean(1); j = int(p[2:13].argmax()) + 2; g = j + int(p[j:].argmin()); con = p[j] - p[g]; nxt = p[g:].max() - p[g]; h = p[g] + con / 2
    def cross(i, d):
        while 0 < i < NL - 1 and p[i + d] > h: i += d
        n = i + d; return (i + d * (p[i] - h) / max(p[i] - p[n], 1e-6)) if 0 <= n < NL else np.nan
    z = x - p[:, None]; c = [np.corrcoef(z[l, ::7], z[l + 1, ::7])[0, 1] for l in range(3, 13)]; return dict(top=j, gap=g, contrast=con, half_width_gap_side=cross(j, 1) - j, next_rise=nxt / con, texture=z[max(j - 2, 0):j + 3].std() / con, link=float(np.mean(c)))
