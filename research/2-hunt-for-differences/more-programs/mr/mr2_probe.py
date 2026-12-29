"""lab bench, MR2 prep (reader-free, no word): does MR2's texture term, the host's own FINE / MIDDLE detail scaled by exp(k T_W) inside TPLANT's LETTER w,
re-measure as k T_W? On (iii)'s 172 eligible TPLANT hosts: arm = MR_1 (mr.py's mr_delta, c = 1) + w ((exp(k T_F) - 1) F(X) + (exp(k T_M) - 1) M(X)) at R_W's layers inside the volume,
F = x - G1.2 x, M = G1.2 x - G3.31 x on the bare canvas; rendered as mr.py (rint, clip, w > 0); measured as tw.py (log rms of each band over TRATIO's CORE, arm minus BARE, per layer).
k in (0 = MR_1 alone, 1, 2). Prints the mean over hosts and the ratio measured / k T. CPU, nice 17, 4 threads."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mr as M
import tw as TWm
np, T, TR, E, P3, cg5, cv2 = M.np, M.T, M.TR, M.E, M.P3, M.cg5, M.cv2
TW_NPZ, TW_MD5 = f'{HERE}/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'
def bands(X):
    g1 = np.stack([cv2.GaussianBlur(x, (0, 0), TWm.SIGF) for x in X]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), TWm.SIGM) for x in X]); return X - g1, g1 - g2
def main():
    M.pins(); E.md5f(TW_NPZ) == TW_MD5 or M.stop('TW.npz'); Z = np.load(TW_NPZ); np.array_equal(Z['offs'], M.R_W_OFFS) or M.stop('offs'); TF, TM = Z['tw'][0], Z['tw'][1]
    P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=M.EF))); KS = (0, 1, 2); RES = {k: [] for k in KS}; CL = {k: [0, 0] for k in KS}
    for h in H_:
        if not P3.eligible(h['s']): continue
        V = P.sv[h['hw']]; k_ = K[h['q']]; H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k_, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32)
        PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32); sel = w > 0; FX, MX = bands(Xc); r = int(round(h['s']))
        (a0, a1, b0, b1), RG, cut = TR.regions(k_, h['at'], H); C = RG['CORE']
        if cut or C.sum() < TR.MINPX: continue
        X0 = np.asarray(V[:, a0:a1, b0:b1], np.float32); zs = [r + int(o) for o in M.R_W_OFFS]; js = [j for j, z in enumerate(zs) if 0 <= z < 17]; zi = [zs[j] for j in js]
        L0 = TWm.band_lrms(X0[zi], C)
        for kk in KS:
            D, _ = M.mr_delta(Xc, Kc, w, h['s'], 1)
            for j in js:
                z = zs[j]; D[z] += w * ((np.exp(kk * TF[j]) - 1) * FX[z] + (np.exp(kk * TM[j]) - 1) * MX[z])
            ii, jj, val, c0, c255, ne = P3.render(Xc, D, sel); CL[kk][0] += c0 + c255; CL[kk][1] += ne
            X1 = X0.copy(); yy, xx = y0 + ii, x0 + jj; m = (yy >= a0) & (yy < a1) & (xx >= b0) & (xx < b1); X1[:, yy[m] - a0, xx[m] - b0] = val[:, m]
            d = np.full((2, len(zs)), np.nan); d[:, js] = TWm.band_lrms(X1[zi], C) - L0; RES[kk].append(d)
    print(f'MR2 probe (reader-free, no word): {len(RES[0])} of (iii)\'s eligible hosts with a usable core; measured = mean over hosts of log rms(arm) - log rms(BARE) on TRATIO\'s CORE, per layer')
    for kk in KS:
        R = np.array(RES[kk]); mu = np.nanmean(R, 0); print(f'  k = {kk} (clipped {CL[kk][0]} of {CL[kk][1]} edited voxels):')
        for b, nb in enumerate(('FINE', 'MIDDLE')):
            tgt = kk * (TF if b == 0 else TM)
            print(f'    {nb:6s} measured: ' + ' '.join(f's{int(o):+d} {x:+.4f}' for o, x in zip(M.R_W_OFFS, mu[b])))
            if kk: print(f'    {nb:6s} target k T: ' + ' '.join(f's{int(o):+d} {x:+.4f}' for o, x in zip(M.R_W_OFFS, tgt)) + f'; measured / target at s+1..s+4: ' + ' '.join(f'{mu[b][j] / tgt[j]:.3f}' for j in range(4, 8)))
    R1 = np.array(RES[1]) - np.array(RES[0]); R2 = np.array(RES[2]) - np.array(RES[0])
    for b, nb in enumerate(('FINE', 'MIDDLE')):
        tg = TF if b == 0 else TM; s1 = np.nanmean(R1, 0)[b]; s2 = np.nanmean(R2, 0)[b]
        print(f'  texture term alone (arm k - MR_1), {nb}: k=1 / T at s+1..s+4 ' + ' '.join(f'{s1[j] / tg[j]:.3f}' for j in range(4, 8)) + '; k=2 / 2T ' + ' '.join(f'{s2[j] / (2 * tg[j]):.3f}' for j in range(4, 8)))
    print(f'peak {E.YC.foot()}', flush=True)
if __name__ == '__main__': main()
