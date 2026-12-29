"""lab bench, the test rules for the meter's cross-fit half (gate (b): TR2 (i)'s letters carry R_W' and T_W', both measured on TRATIO's letters): the calibrated gains G' for T_W',
by mr2_gain.py's procedure UNCHANGED (its hosts / measure / show, imported), with the profile and window R_W' (offsets -7..+6, RW.npz) in place of R_W, the target T_W' (TW.npz twp).
Reader-free, on (iii)'s 150 usable hosts; pinned before any score; never refitted. CPU, nice 17, 4 threads."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mr2_gain as GN
M, np, E = GN.M, GN.np, GN.E
GAIN_MD5 = 'f37907353ccacd9b934c02d60b272cb7'; OUTF = f'{HERE}/out/MR2_GAINS_P.npz'
def main():
    E.md5f(GN.__file__) == GAIN_MD5 or M.stop('mr2_gain.py is not f3790735'); M.pins(); E.md5f(GN.TW_NPZ) == GN.TW_MD5 or M.stop('TW.npz'); E.md5f(GN.R152) == GN.R152_MD5 or M.stop('(152)')
    os.path.exists(OUTF) and M.stop('MR2_GAINS_P.npz exists (never refitted)')
    W = np.load(M.RW_NPZ); Z = np.load(GN.TW_NPZ); offs = np.asarray(W['offsp']); rwp = np.round(W['rwp'], 4); np.array_equal(Z['offsp'], offs) or M.stop('T_W\' offsets differ from R_W\'s'); Tt = np.round(Z['twp'], 4)
    M.R_W_OFFS, M.R_W = offs, rwp; GN.NL = len(offs)          # mr.mr_delta and mr2_gain read these module globals: R_W' at its own window from here on
    HS = GN.hosts(); print(f'mr2_gainp.py {E.md5f(os.path.abspath(__file__))} (filed (152), cross-fit half) on mr2_gain.py {GAIN_MD5}: {len(HS)} of (iii)\'s eligible hosts with a usable core; R_W\' s{int(offs[0]):+d}..s{int(offs[-1]):+d} {rwp.tolist()}; target T_W\' (TW.npz 9b0f1737)', flush=True)
    z0 = np.zeros(GN.NL); D = GN.DSTEP; b, n, _ = GN.measure(HS, z0, z0); mF, _, _ = GN.measure(HS, z0 + D, z0); mM, _, _ = GN.measure(HS, z0, z0 + D); A = np.stack([(mF - b) / D, (mM - b) / D], -1)
    print('  response per layer (dF/da_F dF/da_M ; dM/da_F dM/da_M): ' + '; '.join(f's{int(o):+d} {A[0, j, 0]:.3f} {A[0, j, 1]:.3f} ; {A[1, j, 0]:.3f} {A[1, j, 1]:.3f} (n {n[j]})' for j, o in enumerate(offs)))
    print('  a = 0 baseline (R_W\' brightness alone), FINE / MIDDLE: ' + ', '.join(f's{int(o):+d} {b[0, j]:+.4f}/{b[1, j]:+.4f}' for j, o in enumerate(offs)))
    a = np.array([np.linalg.solve(A[:, j, :], Tt[:, j] - b[:, j]) for j in range(GN.NL)]).T; m1, _, cl = GN.measure(HS, a[0], a[1]); it = 0
    show = lambda tag, m: [print(f'  {tag} {nb:6s}: ' + ', '.join(f's{int(o):+d} {m[bb, j]:+.4f}/{Tt[bb, j]:+.4f}{"" if abs(m[bb, j] - Tt[bb, j]) <= GN.tol(Tt[bb, j]) else " MISS"}' for j, o in enumerate(offs))) for bb, nb in enumerate(('FINE', 'MIDDLE'))] and None
    show('VERIFY a* measured/target', m1); ok = (np.abs(m1 - Tt) <= GN.tol(Tt)).all()
    if not ok:
        a = a + np.array([np.linalg.solve(A[:, j, :], Tt[:, j] - m1[:, j]) for j in range(GN.NL)]).T; m1, _, cl = GN.measure(HS, a[0], a[1]); it = 1; show('VERIFY a** measured/target', m1); ok = (np.abs(m1 - Tt) <= GN.tol(Tt)).all()
    ok or M.stop('the calibrated gains miss gate (c)\'s tolerance; nothing pinned')
    G = np.round(1 + a, 4); mR, _, cl = GN.measure(HS, G[0] - 1, G[1] - 1); show('VERIFY pinned (4 places)', mR); (np.abs(mR - Tt) <= GN.tol(Tt)).all() or M.stop('rounded gains miss')
    meta = dict(code=E.md5f(os.path.abspath(__file__)), gain_code=GAIN_MD5, filed='152 bf5ab828', tw='9b0f1737', rw='ad299587', hosts=len(HS), refined=it, clipped=cl, form='as MR2_GAINS.npz with R_W\' / T_W\' at offsets -7..+6')
    np.savez(OUTF + '.tmp.npz', offs=offs, rwp=rwp, G_FINE=G[0], G_MIDDLE=G[1], target=Tt, measured=mR, A=A, b=b, meta=json.dumps(meta)); os.replace(OUTF + '.tmp.npz', OUTF)
    print('GP_FINE = ' + json.dumps(G[0].tolist()) + '\nGP_MIDDLE = ' + json.dumps(G[1].tolist()) + f'\nclipped {cl[0]} of {cl[1]} edited voxels\nsaved {OUTF} md5 {E.md5f(OUTF)}; peak {E.YC.foot()}', flush=True)
if __name__ == '__main__': main()
