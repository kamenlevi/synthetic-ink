"""post-hoc, beside (no word): reader-free. On the first N hosts (filed order): added log level on K per layer for MOVED (real ink, K-only paste at p) and FE3,
relative to round(s) (the letter's surface, where MOVED's ink sits) and, for FE3, relative to its own s_ = rint(E4)."""
import os, sys, numpy as np
os.environ.setdefault('RE2_ARM', 'FE3'); sys.argv = sys.argv[:1]
import readereye2 as R2
R, T, E, cg5, H = R2.R, R2.T, R2.E, R2.cg5, R2.H
H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '60')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; R2.a12()
def lev(V, edit, k, p, z0, zs):
    (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); B = np.asarray(V[:, y0:y1, x0:x1], float); A = B.copy(); wy, wx, val = edit; A[:, wy - y0, wx - x0] = val
    return [float(np.log(A[zl][Kc].mean() / B[zl][Kc].mean())) if 0 <= zl < V.shape[0] else np.nan for zl in range(z0 + zs[0], z0 + zs[1] + 1)]
mv, f3s, f3e, pl, dl = [], [], [], [], []
for i in o[:n]:
    q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i])
    ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); e4 = R2.a12()[0].e4(V, ok, p, k); m = R.paste(V, own, p, k, 0); f = R2.paint_fe2(V, p, k, s, i, ok)
    p2 = R.near2(V, z, K, q, p); c = None if p2 is None else R.paste(V, p2, p, k, 0)
    if m is None or f is None or e4 is None or c is None: continue
    r0 = int(round(s)); sE = int(np.rint(e4)); mv.append(lev(V, m, k, p, r0, (-2, 6))); f3s.append(lev(V, f, k, p, r0, (-2, 6))); f3e.append(lev(V, f, k, p, sE, (-2, 6))); dl.append(sE - r0); pl.append(lev(V, c, k, p, r0, (-2, 6)))
dd = np.array(dl); f = lambda a: ' '.join(f'{v:+.3f}' for v in np.nanmean(a, 0))
print(f'POSTHOC FE3 vs MOVED, reader-free, {len(mv)} hosts; added log level on K at layers -2..+6')
print(f'  MOVED (real) rel. round(s): {f(mv)}'); print(f'  FE3          rel. round(s): {f(f3s)}'); print(f'  FE3          rel. rint(E4): {f(f3e)}')
print(f'  PLACM        rel. round(s): {f(pl)}'); print(f'  MOVED-PLACM  rel. round(s): {f(np.array(mv) - np.array(pl))}'); print(f'  |rint(E4) - round(s)| <= 1 hosts only: MOVED-PLACM {f((np.array(mv) - np.array(pl))[np.abs(dd) <= 1])}; FE3 {f(np.array(f3s)[np.abs(dd) <= 1])} (n={int((np.abs(dd) <= 1).sum())})')
print(f'  sum over layers: MOVED {np.nansum(np.nanmean(mv, 0)):+.3f}, FE3 {np.nansum(np.nanmean(f3s, 0)):+.3f}, MOVED-PLACM {np.nansum(np.nanmean(np.array(mv) - np.array(pl), 0)):+.3f}')
