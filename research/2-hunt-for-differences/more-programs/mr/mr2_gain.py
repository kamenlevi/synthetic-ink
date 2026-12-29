"""lab bench, the test rules bf5ab828: MR2's calibrated texture gains, reader-free, pinned before any score, never refitted.
Form (both lanes): at every layer z = round(s) + o (o in R_W's window -3..+8) inside the volume, MR2 c=1 = MR_1 + w (a_F[o] F(X)[z] + a_M[o] M(X)[z]), F = x - G1.2 x, M = G1.2 x - G3.31 x
on the bare canvas (realism.py's operators, tw.py's band_lrms arithmetic), w = TPLANT's LETTER w; rendered as mr.py (rint, clip, w > 0). Pinned as multiplicative gains G = 1 + a per band and layer.
Measure (tw.py's, as (152)): mean over (iii)'s 150 usable hosts of log rms(band over TRATIO's CORE, arm) - log rms(BARE), per band and layer (hosts where that layer is inside the volume).
Solve, jointly per layer (the bands overlap; the probe shows linear response): design points a = (0, 0), (D, 0), (0, D), D = .1 -> A (2 x 2) and b; a* = A^-1 (T_W - b). Verified at a*;
if any band / layer misses gate (c)'s tolerance max(10 % of |T_W|, .01), one refinement a** = a* + A^-1 (T_W - m(a*)), verified again; else STOP. CPU, nice 17, 4 threads, no reader."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mr as M
import tw as TWm
np, T, TR, E, P3, cg5, cv2 = M.np, M.T, M.TR, M.E, M.P3, M.cg5, M.cv2
TW_NPZ, TW_MD5 = f'{HERE}/out/TW.npz', '9b0f1737e4702d0da2dc2fd76629258a'
R152, R152_MD5 = f'{P3.PRE}/FILED_MR2_GAIN_EXT.md', 'bf5ab828738de4672084012fe6055fb6'
OUTF = f'{HERE}/out/MR2_GAINS.npz'; DSTEP = .1; NL = len(M.R_W_OFFS)
def tol(t): return np.maximum(.1 * np.abs(t), .01)
def hosts():
    P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=M.EF))); HS = []
    for h in H_:
        if not P3.eligible(h['s']): continue
        V = P.sv[h['hw']]; k_ = K[h['q']]; H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k_, H); Xc = np.asarray(V[:, y0:y1, x0:x1], np.float32)
        (a0, a1, b0, b1), RG, cut = TR.regions(k_, h['at'], H); C = RG['CORE']
        if cut or C.sum() < TR.MINPX: continue
        PM, _, _ = T.plane_masks(Kc, Wq); w = PM['LETTER'][0].astype(np.float32); g1 = np.stack([cv2.GaussianBlur(x, (0, 0), TWm.SIGF) for x in Xc]); g2 = np.stack([cv2.GaussianBlur(x, (0, 0), TWm.SIGM) for x in Xc])
        X0 = np.asarray(V[:, a0:a1, b0:b1], np.float32); r = int(round(h['s'])); zs = [r + int(o) for o in M.R_W_OFFS]; js = [j for j, z in enumerate(zs) if 0 <= z < 17]; zi = [zs[j] for j in js]
        D0, _ = M.mr_delta(Xc, Kc, w, h['s'], 1)
        HS.append(dict(Xc=Xc, w=w, F=Xc - g1, Mi=g1 - g2, D0=D0, org=(y0, x0), reg=(a0, a1, b0, b1), C=C, X0=X0, zs=zs, js=js, zi=zi, L0=TWm.band_lrms(X0[zi], C)))
    return HS
def measure(HS, aF, aM):
    """-> mean over hosts (2, NL) of the band log rms change on CORE; clipped / edited voxels"""
    R = []; cl = [0, 0]
    for h in HS:
        D = h['D0'].copy()
        for j in h['js']:
            z = h['zs'][j]; D[z] += h['w'] * (aF[j] * h['F'][z] + aM[j] * h['Mi'][z])
        ii, jj, val, c0, c255, ne = P3.render(h['Xc'], D, h['w'] > 0); cl[0] += c0 + c255; cl[1] += ne
        a0, a1, b0, b1 = h['reg']; X1 = h['X0'].copy(); yy, xx = h['org'][0] + ii, h['org'][1] + jj; m = (yy >= a0) & (yy < a1) & (xx >= b0) & (xx < b1); X1[:, yy[m] - a0, xx[m] - b0] = val[:, m]
        d = np.full((2, NL), np.nan); d[:, h['js']] = TWm.band_lrms(X1[h['zi']], h['C']) - h['L0']; R.append(d)
    R = np.array(R); return np.nanmean(R, 0), np.isfinite(R[:, 0]).sum(0), cl
def show(tag, m, Tt, n):
    ok = np.abs(m - Tt) <= tol(Tt)
    for b, nb in enumerate(('FINE', 'MIDDLE')):
        print(f'  {tag} {nb:6s}: ' + ', '.join(f's{int(o):+d} {m[b, j]:+.4f}/{Tt[b, j]:+.4f} ({m[b, j] / Tt[b, j]:.3f}{"" if ok[b, j] else " MISS"})' for j, o in enumerate(M.R_W_OFFS)), flush=True)
    return ok.all()
def main():
    M.pins(); E.md5f(TW_NPZ) == TW_MD5 or M.stop('TW.npz is not 9b0f1737'); E.md5f(R152) == R152_MD5 or M.stop('the test rules is not bf5ab828'); os.path.exists(OUTF) and M.stop('MR2_GAINS.npz exists (never refitted)')
    Z = np.load(TW_NPZ); np.array_equal(Z['offs'], M.R_W_OFFS) or M.stop('T_W offsets'); Tt = np.round(Z['tw'], 4)
    HS = hosts(); print(f'mr2_gain.py {E.md5f(os.path.abspath(__file__))} (filed (152)): {len(HS)} of (iii)\'s eligible hosts with a usable core; target T_W (TW.npz 9b0f1737, rounded as pinned); tolerance max(10 % |T_W|, .01)', flush=True)
    z0 = np.zeros(NL); b, n, _ = measure(HS, z0, z0); mF, _, _ = measure(HS, z0 + DSTEP, z0); mM, _, _ = measure(HS, z0, z0 + DSTEP)
    A = np.stack([(mF - b) / DSTEP, (mM - b) / DSTEP], -1)          # (2 bands, NL, 2 inputs): A[:, j] maps (a_F, a_M) -> (FINE, MIDDLE) at layer j
    print('  response per layer (d FINE / d a_F, d FINE / d a_M ; d MIDDLE / d a_F, d MIDDLE / d a_M), hosts with the layer inside: ' + '; '.join(f's{int(o):+d} {A[0, j, 0]:.3f} {A[0, j, 1]:.3f} ; {A[1, j, 0]:.3f} {A[1, j, 1]:.3f} (n {n[j]})' for j, o in enumerate(M.R_W_OFFS)))
    a = np.array([np.linalg.solve(A[:, j, :], Tt[:, j] - b[:, j]) for j in range(NL)]).T          # (2, NL)
    m1, _, cl = measure(HS, a[0], a[1]); print(f'  gains a* G = 1 + a: FINE ' + ' '.join(f'{1 + x:.4f}' for x in a[0]) + '; MIDDLE ' + ' '.join(f'{1 + x:.4f}' for x in a[1]) + f'; clipped {cl[0]} of {cl[1]} edited voxels')
    ok = show('VERIFY a* measured/target', m1, Tt, n); it = 0
    if not ok:
        a = a + np.array([np.linalg.solve(A[:, j, :], Tt[:, j] - m1[:, j]) for j in range(NL)]).T; m1, _, cl = measure(HS, a[0], a[1]); it = 1
        print(f'  refined a** G = 1 + a: FINE ' + ' '.join(f'{1 + x:.4f}' for x in a[0]) + '; MIDDLE ' + ' '.join(f'{1 + x:.4f}' for x in a[1]) + f'; clipped {cl[0]} of {cl[1]}'); ok = show('VERIFY a** measured/target', m1, Tt, n)
    ok or M.stop('the calibrated gains miss gate (c)\'s tolerance; nothing pinned')
    G = np.round(1 + a, 4); mR, _, _ = measure(HS, G[0] - 1, G[1] - 1); show('VERIFY pinned (4 places) measured/target', mR, Tt, n) or M.stop('rounded gains miss')
    meta = dict(code=E.md5f(os.path.abspath(__file__)), filed='152 bf5ab828', tw='9b0f1737', hosts=len(HS), refined=it, form='MR2 c=1 at z = round(s)+o inside 0..16: X + c R_W[o] m_z w + w ((G_F[o]-1) F(X)[z] + (G_M[o]-1) M(X)[z]); F = x - G1.2 x, M = G1.2 x - G3.31 x (2-D per layer, bare canvas)')
    np.savez(OUTF + '.tmp.npz', offs=M.R_W_OFFS, G_FINE=G[0], G_MIDDLE=G[1], target=Tt, measured=mR, A=A, b=b, meta=json.dumps(meta)); os.replace(OUTF + '.tmp.npz', OUTF)
    print('G_FINE = ' + json.dumps(G[0].tolist()) + '\nG_MIDDLE = ' + json.dumps(G[1].tolist()))
    print(f'saved {OUTF} md5 {E.md5f(OUTF)}; peak {E.YC.foot()}', flush=True)
if __name__ == '__main__': main()
