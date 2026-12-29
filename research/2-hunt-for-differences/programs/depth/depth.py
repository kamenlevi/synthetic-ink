"""lab depth (the test rules, the test rules 47674e79; PF0_DEPTH.md): real faint ink's depth profile against each surface estimator, the ink-pull control, and the detrended label offset.
Reader-free, report-only, CPU, TR2 (i) only. Reuses read-only: basics.py 9ab417d2 (lm, MRG), labelcheck.py 22469415 (the real-letter loader logic, _mv, mask_other, isolation), train3arms11 d4d7d2b9 (s_ef / surface_ef = mr_s's rule, height()).
"""
import os, sys, json, time, argparse, resource, subprocess
for v_ in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v_] = '4'
sys.path.insert(0, 'LABS/basics'); sys.path.insert(0, 'LABS/labelcheck')
import basics as BS          # sets the paths, cv2 threads (4)
import labelcheck as LC      # _mv, mask_other, MINPX, ISO (import only; its main does not run)
import numpy as np, cv2
HERE = f'{BS.LB}/depth'; OUT = f'{HERE}/out'; CHECKED = f'{HERE}/CHECKED_EXT2_DEPTH.txt'
PIN = {'basics.py': '9ab417d2911c3d2cdf8f756bd6509bf3', 'labelcheck.py': '22469415f86b980457ccb6a7e1a5ad2c', 'train3arms11.py': 'd4d7d2b9e2077f847cca05e7dde03d25'}
S8 = [(dy, dx) for dy in range(-8, 9) for dx in range(-8, 9)]; PLANTS = [(2, 2), (-2, -2), (1, -1)]; MINPX = LC.MINPX; ISO = LC.ISO; RSS_MAX = 6.0; FREE_MIN = 6.0
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30          # macOS: bytes
def free_gb():
    o = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout; pg = 16384; d = {}
    for l in o.splitlines():
        if ':' in l:
            k, v = l.split(':', 1); v = v.strip().rstrip('.')
            if v.isdigit(): d[k.strip()] = int(v)
    return (d.get('Pages free', 0) + d.get('Pages inactive', 0)) * pg / 2 ** 30
def guard():
    if rss() > RSS_MAX: stop(f'RSS {rss():.1f} GB > {RSS_MAX}: no partial reading')
    if free_gb() < FREE_MIN: stop(f'free + inactive {free_gb():.1f} GB < {FREE_MIN}: no partial reading')
def s_ring(Q, V, ok, p, k, r0, r1):
    """s_ef (train3arms11) with the ring r0..r1 px: the same code, only the ring bounds and the canvas margin (r1 + 8) change. -> s or None (ring < 200 px)"""
    if (r0, r1) == (6, 20): return Q.s_ef(V, ok, p, k)[0]
    H = V.shape[1]; m = r1 + 8; y0, x0 = max(0, p[0] - m), max(0, p[1] - m); y1, x1 = min(H, p[0] + k.shape[0] + m), min(V.shape[2], p[1] + k.shape[1] + m); Kc = np.zeros((y1 - y0, x1 - x0), bool)
    Kc[p[0] - y0:p[0] - y0 + k.shape[0], p[1] - x0:p[1] - x0 + k.shape[1]] = k; d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= r0) & (d <= r1) & ok[y0:y1, x0:x1]
    if ring.sum() < 200: return None
    return float(Q.surface_ef(np.asarray(V[:, y0:y1, x0:x1], np.float64)[:, ring].mean(1)))
def h_site(Q, V, ok, p, k):
    """height() on the 160 px tile centred on the outline at p: (mean over K = E2-type, mean over the ring 11-20 px label 0 = E4-type; None if < MINPX / < 200 px)"""
    H, Wd = V.shape[1], V.shape[2]; cy, cx = p[0] + k.shape[0] // 2, p[1] + k.shape[1] // 2; ty, tx = int(np.clip(cy - 80, 0, H - 160)), int(np.clip(cx - 80, 0, Wd - 160)); h = Q.height(np.asarray(V[:, ty:ty + 160, tx:tx + 160]))
    Kt = np.zeros((H, Wd), bool); Kt[p[0]:p[0] + k.shape[0], p[1]:p[1] + k.shape[1]] = k; Kt = Kt[ty:ty + 160, tx:tx + 160]; d = cv2.distanceTransform((~Kt).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    ring = (d >= 11) & (d <= 20) & ok[ty:ty + 160, tx:tx + 160]
    return (float(h[Kt].mean()) if Kt.sum() >= MINPX else None), (float(h[ring].mean()) if ring.sum() >= 200 else None)
def detrend(Rm, Kc, valid):
    """plane a + b y + c x, least squares on Rm over the annulus 10-24 px from Kc (valid px, >= 100), subtracted everywhere -> (Rm - plane, n px) or (None, n)"""
    d = cv2.distanceTransform((~Kc).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); A = (d >= 10) & (d <= 24) & valid; n = int(A.sum())
    if n < 100: return None, n
    yy, xx = np.mgrid[:Rm.shape[0], :Rm.shape[1]].astype(np.float64); X = np.stack([np.ones(n), yy[A], xx[A]], 1); c = np.linalg.lstsq(X, Rm[A], rcond=None)[0]
    return Rm - (c[0] + c[1] * yy + c[2] * xx), n
def surf8(Rd, K, valid, plant=(0, 0)):
    """labelcheck.surf over S8: mean Rd over K moved by (dy, dx) + plant's move (K moved by -plant first, so the ink sits plant from the label); nan if < MINPX valid px"""
    K0 = LC._mv(K, -plant[0], -plant[1]) if plant != (0, 0) else K; out = np.full(len(S8), np.nan)
    for j, (dy, dx) in enumerate(S8):
        sel = LC._mv(K0, dy, dx) & valid
        if sel.sum() >= MINPX: out[j] = float(Rd[sel].mean())
    return out
def real(limit=None):
    import tr2 as T2, train3arms11 as Q
    BS.md5f(Q.__file__) == PIN['train3arms11.py'] or stop('train3arms11.py is not d4d7d2b9')
    E, cg5 = T2.E, T2.cg5; z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4'])
    P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'][sel].tolist())]); L = []; drop = {}; MRG = BS.MRG
    for w in sorted(set(z['w'][sel].tolist())):
        if limit is not None and len(L) >= limit: break
        guard(); V = P.sv[w]; H, Wd = V.shape[1], V.shape[2]; lab = np.asarray(P.lab[w]); ok = lab == 0
        for q in np.flatnonzero(sel & (z['w'] == w)):
            if limit is not None and len(L) >= limit: break
            # ---- labelcheck.real()'s canvas logic, unchanged
            k = K[q]; s = float(z['surf'][q]); r = int(round(s)); own = tuple(int(v) for v in z['own'][q]); near = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
            Kf = np.zeros((k.shape[0] + 2 * MRG, k.shape[1] + 2 * MRG), bool); Kf[MRG:MRG + k.shape[0], MRG:MRG + k.shape[1]] = k
            def box(p):
                oy, ox = p[0] - MRG, p[1] - MRG; b = (max(0, -oy), min(Kf.shape[0], H - oy), max(0, -ox), min(Kf.shape[1], Wd - ox))
                return b if b[0] <= MRG and b[1] >= MRG + k.shape[0] and b[2] <= MRG and b[3] >= MRG + k.shape[1] else None
            bo = box(own)
            if bo is None: drop['own K cut'] = drop.get('own K cut', 0) + 1; continue
            nps = [p for p in near if box(p) is not None][:2]
            if not nps: drop['no NEAR with K uncut'] = drop.get('no NEAR with K uncut', 0) + 1; continue
            bs = [bo] + [box(p) for p in nps]; cb = (max(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), min(b[3] for b in bs)); Kc = Kf[cb[0]:cb[1], cb[2]:cb[3]]
            cv = lambda p: np.asarray(V[:, p[0] - MRG + cb[0]:p[0] - MRG + cb[1], p[1] - MRG + cb[2]:p[1] - MRG + cb[3]], np.float64)
            Xo = cv(own); nc = [cv(p) for p in nps]; X1 = nc[0]; zs = [zz for zz in (r + 1, r + 2) if 0 <= zz < 17]
            oy, ox = own[0] - MRG + cb[0], own[1] - MRG + cb[2]; lw = lab[oy:oy + Kc.shape[0], ox:ox + Kc.shape[1]]; valid, _ = LC.mask_other(lw, Kc)
            M2 = 32; y0, x0 = max(0, own[0] - M2), max(0, own[1] - M2); y1, x1 = min(H, own[0] + k.shape[0] + M2), min(Wd, own[1] + k.shape[1] + M2); Kw = np.zeros((y1 - y0, x1 - x0), bool); Kw[own[0] - y0:own[0] - y0 + k.shape[0], own[1] - x0:own[1] - x0 + k.shape[1]] = k
            _, othw = LC.mask_other(lab[y0:y1, x0:x1], Kw, 0); dw = cv2.distanceTransform((~Kw).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE); dmin = float(dw[othw].min()) if othw.any() else np.inf
            o = dict(place=str(z['place'][q]), w=int(w), n_near=len(nc), d_other=dmin, iso=bool(dmin > ISO), K_area=int(Kc.sum()))
            # ---- Part A: profiles and the five estimators (+ the bare-site versions of E1 / E2 / E4 / E5 at NEAR 1)
            o['prof'] = [BS.lm(Xo, zz, Kc) - BS.lm(X1, zz, Kc) for zz in range(17)]
            if len(nc) > 1: o['prof_mn'] = [BS.lm(Xo, zz, Kc) - .5 * (BS.lm(X1, zz, Kc) + BS.lm(nc[1], zz, Kc)) for zz in range(17)]
            o['E1'] = s_ring(Q, V, ok, own, k, 6, 20); o['E5'] = s_ring(Q, V, ok, own, k, 11, 25); o['E2'], o['E4'] = h_site(Q, V, ok, own, k); o['E3'] = s
            n1 = nps[0]; o['E1b'] = s_ring(Q, V, ok, n1, k, 6, 20); o['E5b'] = s_ring(Q, V, ok, n1, k, 11, 25); o['E2b'], o['E4b'] = h_site(Q, V, ok, n1, k)
            o['E1'] = None if o['E1'] is None else float(o['E1']); o['E1b'] = None if o['E1b'] is None else float(o['E1b'])
            # ---- Part B: detrended rise surfaces over S8
            Rm = np.mean([Xo[zz] - X1[zz] for zz in zs], 0); Rd, na = detrend(Rm, Kc, valid); o['ann_px'] = na
            if Rd is not None:
                o['sf'] = surf8(Rd, Kc, valid).tolist(); o['sfp'] = [surf8(Rd, Kc, valid, P_).tolist() for P_ in PLANTS]; o['sf_raw'] = surf8(Rm, Kc, valid).tolist()
                if len(nc) > 1:
                    Rp = np.mean([nc[1][zz] - X1[zz] for zz in zs], 0); Rpd, _ = detrend(Rp, Kc, valid)
                    if Rpd is not None: o['sf_pl'] = surf8(Rpd, Kc, valid).tolist()
            L.append(o)
    return L, drop
def pins():
    for nm, f in (('basics.py', BS.__file__), ('labelcheck.py', LC.__file__)): BS.md5f(f) == PIN[nm] or stop(f'{nm} changed')
    os.path.exists(CHECKED) and BS.md5f(os.path.abspath(__file__)) in open(CHECKED).read() or stop('CHECKED_EXT2_DEPTH.txt does not name this code')
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['smoke', 'run']); a = p.parse_args(); me = BS.md5f(os.path.abspath(__file__)); os.makedirs(OUT, exist_ok=True)
    os.getpriority(os.PRIO_PROCESS, 0) >= 15 or stop('run at nice >= 15')
    if a.mode == 'smoke':          # plumbing only: 3 real letters; prints keys, counts, shapes and RSS, never a statistic
        L, drop = real(3); print(f'SMOKE real: {len(L)} letters, keys {sorted(L[0])}; drops {drop}; len sf {len(L[0].get("sf", []))}; plants {len(L[0].get("sfp", []))}; none-estimators {[sum(l[e] is None for l in L) for e in ("E1","E2","E3","E4","E5","E1b","E2b","E4b","E5b")]}; code {me}; peak RSS {rss():.1f} GB; free {free_gb():.1f} GB', flush=True); sys.exit(0)
    pins(); f = f'{OUT}/DEPTH.json'; os.path.exists(f) and stop('DEPTH.json exists: one reading'); t0 = time.time(); print(f'lab depth depth.py {me}: TR2 (i)', flush=True)
    L, drop = real(); print(f'real TR2 (i): {len(L)} letters, {len({l["place"] for l in L})} places, isolated {sum(l["iso"] for l in L)}; drops {drop}; {time.time() - t0:.0f} s; peak RSS {rss():.1f} GB', flush=True)
    json.dump(dict(code=me, S8=S8, plants=PLANTS, real=L, real_drop=drop), open(f + '.tmp', 'w'), default=lambda x: x.tolist() if hasattr(x, 'tolist') else (None if x is None else str(x))); os.replace(f + '.tmp', f)
    print(f'DEPTH.json {BS.md5f(f)} written; {time.time() - t0:.0f} s', flush=True)
