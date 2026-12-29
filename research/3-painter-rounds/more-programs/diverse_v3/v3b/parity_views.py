"""lab diverse parity_views.py: the test rules's PARITY READING. Same painter, same draws and same view statistics as calib_views.py; only the frame of the frame rows differs.
PARITY FRAME = the frame of real letters (methodB.letters() / table(), bcf84ffc): the outline k is moved to the nearest bare sites and s = E.surface(mean over the <= 3 NEAR sites of the mean CT per layer under k).
  Site rules copied from methodB: OFF grid +-160 px, step 2, sorted by (distance^2, dy, dx); a site lies inside the window, holds no bad px and < 1 % missing CT (v == 0); NEAR = edge distance from K <= 64 px, at most 3;
  one far site D (64..160 px) takes part in the 'apart' test exactly as there; sites 8 px apart from each other (8 px ellipse).
  bad = the host window's label != 0 (label 0 is already off dil((T >= 64) | ~papyrus, 8 px), i.e. methodB's own bad mask).
ONE DIFFERENCE (the checker 02:26 point 1): the least edge distance is INNER = 11 px instead of 8, on every layer: the paint is exactly 0 at >= 11 px from K, so no painted px can enter its own frame.
  The profile is read from the RENDERED window (host with this view's paint in it), as for real letters, and asserted equal to the bare host's at the sites.
A letter without a NEAR site has no parity frame and is skipped on the frame rows, as real letters are dropped (count printed).
OUTPUT: VIEWS_<TAG>_<cand>.json in calib_views' format with view['E3'] / frames['E3'] REPLACED by the statistics on the parity frame (the graders read every frame row from 'E3'); the filed E3 layer stays as frames['E3f'].
  Extra keys: par = {s (float), n_near, dmin}, prof = the letter's rise per ABSOLUTE layer (17), kstr = the letter's strength. All non-frame statistics are view_stats' own.
PLANT: candidate name 'plant3' = v2's (c2off) paint field moved 3 layers deeper (layers past the box lost), nothing else changed.
"""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cv2
import dv_measure as DM, dv
DT, BA, DR = DM.DT, DM.DT.BA, DM.DR; md5f = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest(); INNER, NEAR_MAX, FAR_MAX = 11.0, 64, 160
_g = np.mgrid[-160:161:2, -160:161:2].reshape(2, -1).T; OFF = _g[np.lexsort((_g[:, 1], _g[:, 0], (_g ** 2).sum(1)))][1:]
EL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
def sites(K, bad, vz):
    """methodB.letters()' site search for one letter K (H x W bool) -> (near [(y, x)], their edge distances, k, own). Candidates are pre-filtered by correlation; every accepted one is re-tested exactly."""
    HW = K.shape; ys, xs = np.nonzero(K); y0, x0 = int(ys.min()), int(xs.min()); k = K[y0:ys.max() + 1, x0:xs.max() + 1]; h, w = k.shape; dk = cv2.distanceTransform((~K).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    cb = cv2.matchTemplate((bad | K).astype(np.float32), k.astype(np.float32), cv2.TM_CCORR)
    A = OFF + (y0, x0); A = A[(A[:, 0] >= 0) & (A[:, 1] >= 0) & (A[:, 0] + h <= HW[0]) & (A[:, 1] + w <= HW[1])]; A = A[cb[A[:, 0], A[:, 1]] < .5]
    kd = cv2.dilate(np.pad(k, 8).astype(np.uint8), EL).astype(bool); near, dm, D, used = [], [], None, []
    def apart(p, q):
        da, db = q[0] - p[0], q[1] - p[1]
        if abs(da) >= h + 8 or abs(db) >= w + 8: return True
        o = np.zeros((h + 16 + 2 * abs(da), w + 16 + 2 * abs(db)), bool); o[abs(da):abs(da) + h + 16, abs(db):abs(db) + w + 16] = kd; z = np.zeros_like(o); z[abs(da) + 8 + da:abs(da) + 8 + da + h, abs(db) + 8 + db:abs(db) + 8 + db + w] = k; return not (o & z).any()
    for a, b in A:
        a, b = int(a), int(b); s = (slice(a, a + h), slice(b, b + w))
        if bad[s][k].any() or vz[s][k].mean() >= .01: continue
        d = float(dk[s][k].min())
        if d < INNER or not all(apart(u, (a, b)) for u in used): continue
        if d <= NEAR_MAX and len(near) < 3: near.append((a, b)); dm.append(d); used.append((a, b))
        elif NEAR_MAX < d <= FAR_MAX and D is None: D = (a, b); used.append((a, b))
        if len(near) == 3 and D is not None: break
    return near, dm, k
def frame(P, e, K, u):
    """-> (s float or None, n_near, distances) of one painted view: K on the tile, u the rendered tile"""
    w = P.pool.ix[e['w']]; ty, tx = e['tyx']; V = P.pool.v[w]; bad = np.asarray(P.pool.lab[w]) != 0; H, W = bad.shape
    if w not in P._vz: P._vz.clear(); P._vz[w] = (np.asarray(V) == 0).mean(0).astype(np.float32)
    KW = np.zeros((H, W), bool); KW[ty:ty + 160, tx:tx + 160] = K; near, dm, k = sites(KW, bad, P._vz[w])
    if not near: return None, 0, []
    R = np.array(V); R[:, ty:ty + 160, tx:tx + 160] = u; f = lambda X: np.mean([np.asarray(X[:, a:a + k.shape[0], b:b + k.shape[1]], np.float32)[:, k].mean(1) for a, b in near], 0)
    pr, pb = f(R), f(V); np.array_equal(pr, pb) or sys.exit('REFUSED: painted px at a NEAR site (the paint would enter its own frame)')
    return float(DT.SurfE.surface(pr)), len(near), dm
def stats_at(B, u, K, r):
    """view_stats' per-frame block at layer r (same calls)"""
    Bf, Rf = np.asarray(B, np.float64), np.asarray(u, np.float64); din, dout, sd, C = BA.geo(K)
    d = dict(depth=BA.depth(Rf, Bf, K, r).tolist(), dose=BA.dose(Rf, Bf, C, r), edge=BA.edge(Rf, Bf, sd, r).tolist(), dcv=BA.dcv(Rf, Bf, C, r).tolist(), grey=float(Rf[r + 1][C].mean()) if C.any() and r + 1 < 17 else np.nan)
    Rm = np.mean([Rf[z] - Bf[z] for z in (r + 1, r + 2) if 0 <= z < 17] or [np.zeros(K.shape)], 0); d['cen'] = (BA.centroid(np.where(dout <= 8, Rm, 0)) - BA.centroid(K)).tolist(); return d
def plant(e, n=3):
    """v2's paint field moved n layers deeper, nothing else (needs no neighbour paint: P_FE3 = 0)"""
    not e['NB'] and not np.asarray(e['En']).any() or sys.exit('REFUSED: neighbour paint present'); B = np.asarray(e['B'], np.float64); e = dict(e)
    for D_, u_ in (('Ea', 'ua'), ('Eb', 'ub')): D = np.zeros_like(e[D_]); D[n:] = e[D_][:-n]; e[D_] = D; e[u_] = np.clip(np.rint(B + D), 0, 255).astype(np.uint8)
    return e
def views(P, e, arm):
    out = P.views(e, arm)
    for o, K, u, kk in zip(out, (e['Ka'], e['Kb']), (e['ua'], e['ub']), (e['dv']['ka'], e['dv']['kb'])):
        K = np.asarray(K, bool); r = o['frames']['E3']
        if r >= 0: d = stats_at(e['B'], u, K, r); json.dumps(d) == json.dumps(o['E3']) or sys.exit('REFUSED: stats_at != view_stats on the filed frame')          # self-check on every view
        s, n, dm = frame(P, e, K, u); o['frames']['E3f'] = r; o['par'] = dict(s=s, n_near=n, dmin=min(dm) if dm else None); o['kstr'] = None if kk is None else float(kk)
        o['prof'] = (np.asarray(u, np.float64)[:, K].mean(1) - np.asarray(e['B'], np.float64)[:, K].mean(1)).tolist(); o.pop('E3', None); o['frames']['E3'] = -1
        if s is not None: o['frames']['E3'] = int(round(s)); o['E3'] = stats_at(e['B'], u, K, int(round(s)))
    return out
def main():
    a = sys.argv[1:]; pl = '--plant' in a; a = [x for x in a if x != '--plant']; side, tag, k0, k1, files = a[0], a[1], int(a[2]), int(a[3]), a[4:]; t = time.time(); P = DM.Painter(side, files[0]); P._vz = {}
    def run(arm, pl_=False):
        V, Cn = [], []; P.set(arm)
        for k in range(k0, k1):
            for i in range(2):
                e = P.pair(k, i); e = plant(e) if pl_ else e
                for o in views(P, e, arm): o.update(k=k, pair=i); Cn.append(o.pop('_canon')); V.append(o)
        return V, Cn
    VU, CU = run('U'); print(f'U done: {len(VU)} views; {time.time() - t:.0f} s', flush=True)
    for fd, pl_ in [(f, False) for f in files] + ([(files[0], True)] if pl else []):
        cand = 'plant3' if pl_ else os.path.basename(fd)[:-5].split(f'DIALS_{side}_', 1)[-1]; f = f'{DM.OUT}/VIEWS_{tag}_{cand}'
        if os.path.exists(f + '.json'): print('exists', f); continue
        P.Don, P.dmd5 = DR.load_dials(fd, False, DR.CELLS[P.cell]['side']); VD, CD = run('D', pl_); V, Cn = VU + VD, CU + CD; np.save(f + '_canon.npy', np.stack(Cn).astype(np.float32))
        J = dict(views=V, side=side, cell=P.cell, dials=P.Don, dials_file=P.dmd5, plant=pl_, frame='parity', arms=['U', 'D'], k0=k0, k1=k1, seed=DM.SEED, sm=int(P.sm), F=P.F, code=dict(parity_views=md5f(os.path.abspath(__file__)), dv_measure=md5f(DM.__file__)) | DR.code(), canon=md5f(f + '_canon.npy'), sec=time.time() - t)
        json.dump(J, open(f + '.json.tmp', 'w'), default=lambda v: v.tolist() if hasattr(v, 'tolist') else (None if v is None else float(v) if isinstance(v, (np.floating, np.integer)) else str(v))); os.replace(f + '.json.tmp', f + '.json'); print(f'VIEWS_{tag}_{cand}.json {md5f(f + ".json")}; {len(V)} views; {time.time() - t:.0f} s', flush=True)
if __name__ == '__main__': main()
