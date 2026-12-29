"""post-hoc, beside (no word), reader-free: how the added brightness is spread over K's pixels (layers round(s)+0..+3 summed),
for MOVED (real), PLACM (placebo), FE2, FE3, on the first N hosts. Per host: mean, std over K px, p90, p99 of the per-pixel added log level; and the
same for the 0-2 px edge ring outside K."""
import os, sys, numpy as np, cv2
os.environ['RE2_ARM'] = 'FE2'; sys.argv = sys.argv[:1]
import readereye2 as R2
R, T, E, cg5, H = R2.R, R2.T, R2.E, R2.cg5, R2.H
import importlib.util as IU
sp = IU.spec_from_file_location('train3arms15', R2.ARMS_SRC['FE3'][0]); A15 = IU.module_from_spec(sp); sp.loader.exec_module(A15)
H.pins(); z, K, zi, place, half = R.load(); o = R.order(zi, place); n = int(os.environ.get('RE_CHECK', '80')); P = cg5.Pack(E.PACK, 0, 'train'); px_ = E.frozen()[0]; R2.a12()
def img(V, edit, k, p, r0):
    (y0, y1, x0, x1), Kc, _ = T.canvas(p, k, V.shape[1]); B = np.asarray(V[:, y0:y1, x0:x1], float); A = B.copy(); wy, wx, val = edit; A[:, wy - y0, wx - x0] = val
    L = slice(max(r0, 0), min(r0 + 4, V.shape[0])); d = np.log((A[L].sum(0) + 1) / (B[L].sum(0) + 1)); return d, Kc
st = {k_: [] for k_ in ('MOVED', 'PLACM', 'FE2', 'FE3')}
for i in o[:n]:
    q = zi['ix'][i]; w = int(z['w'][q]); V = P.sv[w]; k = K[q]; s = float(z['surf'][q]); p = tuple(int(v) for v in zi['near'][i]); own = tuple(int(v) for v in zi['own'][i]); r0 = int(round(s))
    ok = np.asarray(px_.allow_of(P.t[w], P.pap[w]), bool); p2 = R.near2(V, z, K, q, p)
    ed = dict(MOVED=R.paste(V, own, p, k, 0), PLACM=None if p2 is None else R.paste(V, p2, p, k, 0), FE2=R2.paint_fe2(V, p, k, s, i, ok))
    R2.ARM = 'FE3'; R2._A.clear(); R2.A12_PATH, R2.A12_MD5, R2.FN = R2.ARMS_SRC['FE3']; ed['FE3'] = R2.paint_fe2(V, p, k, s, i, ok); R2.ARM = 'FE2'; R2._A.clear(); R2.A12_PATH, R2.A12_MD5, R2.FN = R2.ARMS_SRC['FE2']
    if any(v is None for v in ed.values()): continue
    for nm, e in ed.items():
        d, Kc = img(V, e, k, p, r0); v = d[Kc]; ring = (cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, 5) <= 2) & ~Kc
        st[nm].append([v.mean(), v.std(), np.percentile(v, 90), np.percentile(v, 99), (v > .3).mean(), d[ring].mean()])
print(f'POSTHOC per-pixel spread on K, layers round(s)+0..+3 summed, log((A+1)/(B+1)), {len(st["MOVED"])} hosts; host means of: mean, std over K px, p90, p99, share px > .3, edge 0-2 px mean')
for nm, a in st.items(): print(f'  {nm:6s}', ' '.join(f'{x:+.3f}' for x in np.mean(a, 0)))
M, Pl = np.array(st['MOVED']), np.array(st['PLACM']); print('  MOVED-PLACM', ' '.join(f'{x:+.3f}' for x in (M - Pl).mean(0)))
