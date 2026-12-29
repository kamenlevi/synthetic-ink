"""lab bench, MR2 first step (the judge 11:3x via the lead, after the test rules): T_W and T_W', reader-free, pinned before any MR2 code or score.
Per letter, layer offset o from round(s), band b in (FINE = x - G1.2 x, MIDDLE = G1.2 x - G3.31 x; realism.py a5c7625d's feats operators exactly, 2-D per layer, float32 canvas):
  each site's own log rms of the band over the letter's CORE (TRATIO's regions; the same core px at every site), as the test rules section 4;
  l_o,b = log rms(letter CORE) - mean over its NEAR sites (not cut) of log rms(NEAR CORE); T_o,b = place-weighted l (tratio.est, sqrt(n) per place, places resampled, 99 %).
  T is a LOG ratio: MR2 scales the host's own band detail at layer o by exp(T_o,b).
Letter sets and sites exactly rw.py's (2d729a42): T_W on TR2 (i)'s 449 letters (l4 finite in TR2_i.npz), over R_W's window s-3..s+8; T_W' on TRATIO's 396 letters, over R_W''s window s-7..s+6
(all offsets -8..+10 computed and printed). Only letters whose layer is inside the volume (0..16) contribute at that offset; counts printed. The (135) placebo p = N1 - mean(N2, N3) per layer is printed beside.
Bridge (exact, else STOP): for letters also in lab realism's RE_RUN.npz (83f95106), the own-site FINE / MIDDLE at s-3..s+4 equal its F_REAL, and NEAR 1's equal F_N1 where both use the same first NEAR site.
No zeroing, no shaping, no window rule beyond R_W / R_W''s own. CPU, nice 17, 4 threads, no reader."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import tr2 as T2
import cv2
TR, E, np, cg5 = T2.TR, T2.E, T2.np, T2.cg5
OFFS = np.arange(-8, 11); OUT = f'{LB}/mr/out'; SIGF, SIGM = 1.2, 25 * np.sqrt(np.log(2)) / (2 * np.pi)          # realism.py: SIGF 1.2, SIGM = E.S25 = 3.313
RW, RW_MD5 = f'{OUT}/RW.npz', 'ad299587fc9505a282c3ba544493933d'; RE, RE_MD5 = 'LABS/LAB_REALISM_0211/out/RE_RUN.npz', '83f95106e426fae04df6b23f446df6ef'
RM_PY, RM_MD5 = 'LABS/LAB_REALISM_0211/realism.py', 'a5c7625deb2b3ed21ae3a96172a36cc2'
BANDS = ('FINE', 'MIDDLE')
def stop(x): print('REFUSED / STOP: ' + x, flush=True); sys.exit(1)
def band_lrms(X, R):
    """X (n, h, w) float32 layers, R mask -> (2, n): log rms FINE, MIDDLE over R (realism.feats' arithmetic)"""
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGF) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), SIGM) for x in X])
    fi = (X - g1)[:, R].astype(np.float64); mi = (g1 - g2)[:, R].astype(np.float64)
    return np.stack([.5 * np.log(np.maximum((fi ** 2).mean(1), 1e-12)), .5 * np.log(np.maximum((mi ** 2).mean(1), 1e-12))])
def sites_of(z, q, k, H):
    return [tuple(int(v) for v in z['own'][q])] + [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
def measure(P, z, K, sel):
    """-> LR (n, 4 sites, 2 bands, len(OFFS)) log rms; site 0 = own; sites cut are NaN (rw.py's medians() rule); first[q] = the first NEAR site's position (for the bridge)"""
    rr = np.rint(np.asarray(z['surf'], float)).astype(int); LR = np.full((len(K), 4, 2, len(OFFS)), np.nan); first = {}
    for q in np.flatnonzero(sel):
        V = P.sv[int(z['w'][q])]; H = V.shape[1]; k = K[q]; S = sites_of(z, q, k, H)
        js = [j for j, o in enumerate(OFFS) if 0 <= rr[q] + o < 17]; zs = [int(rr[q] + OFFS[j]) for j in js]
        for i, p in enumerate(S):
            (y0, y1, x0, x1), RG, cut = TR.regions(k, p, H)
            if cut: continue
            if i >= 1 and q not in first: first[q] = p
            X = np.asarray(V[zs, y0:y1, x0:x1], np.float32); LR[q, i][:, js] = band_lrms(X, RG['CORE'])
    return LR, first
def profile(LR, sel, place, tag):
    with np.errstate(all='ignore'): l = LR[:, 0] - np.nanmean(LR[:, 1:], 1); pl = LR[:, 1] - np.nanmean(LR[:, 2:], 1)       # (n, 2, offs)
    T = {}; lines = []
    for b, nb in enumerate(BANDS):
        for j, o in enumerate(OFFS):
            ok = sel & np.isfinite(l[:, b, j])
            if ok.sum() < 20 or len(set(place[ok])) < 5: continue
            e = TR.est(l[ok, b, j][None], place[ok]); T[(nb, int(o))] = float(e[0]); okp = sel & np.isfinite(pl[:, b, j]); ep = TR.est(pl[okp, b, j][None], place[okp])
            lines.append(f'  {tag} {nb:6s} s{o:+d}: l {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] (99 %, {e[3]} places, {ok.sum()} letters) -> exp {np.exp(e[0]):.4f}; '
                         f'placebo N1 - mean(N2, N3) {ep[0]:+.4f} [{ep[1]:+.4f}, {ep[2]:+.4f}] ({okp.sum()} letters)' + ('  <- placebo excludes 0' if ep[1] > 0 or ep[2] < 0 else ''))
    return T, l, lines
def bridge(P, LR, first, z, K, setname):
    """own FINE / MIDDLE at s-3..s+4 vs RE_RUN F_REAL; NEAR 1 vs F_N1 where realism's NEAR 1 is the same site -> (largest |d| own, n own, largest |d| near, n near)"""
    sys.path.insert(0, 'LABS/LAB_REALISM_0211'); import realism as RM
    E.md5f(RM_PY) == RM_MD5 or stop('realism.py is not a5c7625d')
    Z = np.load(RE); j8 = [list(OFFS).index(o) for o in range(-3, 5)]; do, dn, no, nn = 0., 0., 0, 0
    for r in np.flatnonzero(Z['set'] == setname):
        q = int(Z['idx'][r])
        if not np.isfinite(LR[q, 0][:, j8]).all(): continue
        mine = np.concatenate([LR[q, 0, 0, j8], LR[q, 0, 1, j8]]); do = max(do, float(np.abs(mine - Z['F_REAL'][r, 8:]).max())); no += 1
        V = P.sv[int(z['w'][q])]; H = V.shape[1]; n1 = [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0 and not TR.regions(K[q], tuple(int(v) for v in p), H, RM.M)[2]]
        if n1 and q in first and n1[0] == first[q] and np.isfinite(LR[q, 1][:, j8]).all() and list(sites_of(z, q, K[q], H)[1:]).index(first[q]) == 0:
            mn = np.concatenate([LR[q, 1, 0, j8], LR[q, 1, 1, j8]]); dn = max(dn, float(np.abs(mn - Z['F_N1'][r, 8:]).max())); nn += 1
    return do, no, dn, nn
def main():
    T2.pins(); E.md5f(RW) == RW_MD5 or stop('RW.npz is not ad299587'); E.md5f(RE) == RE_MD5 or stop('RE_RUN.npz is not 83f95106')
    W = np.load(RW); P = cg5.Pack(E.PACK, 0, 'train'); os.makedirs(OUT, exist_ok=True); res = {}
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); sel = np.isfinite(Z['l4']); T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())])
    ef, Kef = E.load_props(type('A', (), dict(out=TR.EF))); T2.no_h1([P.names[int(w)] for w in set(ef['w'].tolist())])
    np.array_equal(sel, W['ok']) or stop('TR2 (i) letters differ from RW.npz ok'); selp = W['okp'].astype(bool); len(selp) == len(Kef) or stop('TRATIO letters differ from RW.npz okp')
    for tag, zz, KK, ss, offs, nm, sn in (('T_W', z, K, sel, W['offs'], 'TR2 (i)', 'TR2i'), ("T_W'", ef, Kef, selp, W['offsp'], 'TRATIO', 'TRATIO')):
        LR, first = measure(P, zz, KK, ss); do, no, dn, nn = bridge(P, LR, first, zz, KK, sn)
        print(f'{tag} on {nm}\'s {int(ss.sum())} letters (rw.py\'s set): BRIDGE to RE_RUN.npz: own FINE / MIDDLE s-3..s+4 largest |d| {do:.2e} on {no} letters; NEAR 1 {dn:.2e} on {nn} letters (must be 0)', flush=True)
        (do == 0 and dn == 0 and no > 100 and nn > 100) or stop('bridge failed')
        T, l, lines = profile(LR, ss, zz['place'], tag); print('\n'.join(lines))
        miss = [(b, int(o)) for b in BANDS for o in offs if (b, int(o)) not in T]; miss and stop(f'{tag}: no estimate at {miss}')
        for b in BANDS:
            v = [T[(b, int(o))] for o in offs]
            print(f'{tag} {b} PINNED over R_W{"" if tag == "T_W" else chr(39)}\'s window s{int(offs[0]):+d} .. s{int(offs[-1]):+d} (log ratio; MR2 scales the band by exp): ' + ', '.join(f's{int(o):+d} {x:+.4f}' for o, x in zip(offs, v)), flush=True)
            print(f'{tag.replace(chr(39), "P")}_{b} = {json.dumps([round(float(x), 4) for x in v])}', flush=True)
        res[tag] = (LR, l, ss, np.asarray(offs), np.array([[T[(b, int(o))] for o in offs] for b in BANDS]), np.array([[T.get((b, int(o)), np.nan) for o in OFFS] for b in BANDS]))
    a, b_ = res['T_W'], res["T_W'"]
    np.savez(f'{OUT}/TW.npz', LR=a[0], l=a[1], ok=a[2], offs=a[3], tw=a[4], tw_all=a[5], LRp=b_[0], lp=b_[1], okp=b_[2], offsp=b_[3], twp=b_[4], twp_all=b_[5], allof=OFFS, bands=np.array(BANDS))
    print(f'saved {OUT}/TW.npz md5 {E.md5f(f"{OUT}/TW.npz")}; peak {E.YC.foot()}', flush=True)
if __name__ == '__main__': main()
