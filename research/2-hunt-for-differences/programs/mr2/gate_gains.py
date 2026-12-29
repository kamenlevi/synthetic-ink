"""lab bench, the test rulesb14f0: MR2's GATE gains, reader-free, with mr2paint.py d3d1e854 itself (mask = the outline K, k = 1) on (iii)'s 150 usable hosts; a joint 2 x 2 solve per layer
as (152) (design points a = 0 / .1 per band; one refinement only if a band-layer misses; else STOP). Measure: tw.py's (log rms of FINE / MIDDLE over TRATIO's CORE, arm - BARE, mean over hosts
with the layer inside). Two files: GATE_GAINS.npz (R_W from -3, target T_W; gate (a) and the meter's TRATIO half) and GATE_GAINS_P.npz (R_W' from -7, target T_W'; the meter's TR2 (i) half).
Rendering clip(rint(X + D)) on K (plant3.render). Pinned before any score; never refitted. Training keeps the painter lab's (153) gains (gate (c)). CPU, nice 17, 4 threads, no reader."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
HERE = os.path.dirname(os.path.abspath(__file__)); LB = os.path.dirname(HERE); sys.path[:0] = [HERE, f'{LB}/mr']
import mr2 as M2
import tw as TWm
M, np, T, TR, E, P3, cg5 = M2.M, M2.np, M2.T, M2.TR, M2.E, M2.P3, M2.cg5
R157, R157_MD5 = f'{P3.PRE}/FILED_MR2_GAINS_PER_HOSTS_EXT.md', 'a41b14f0b20be61d1256cf40c079f811'; DSTEP = .1
def tol(t): return np.maximum(.1 * np.abs(t), .01)
def hosts():
    P = cg5.Pack(E.PACK, 0, 'train'); zt, H_ = T.load_items(); _, K = E.load_props(type('A', (), dict(out=M.EF))); HS = []
    for h in H_:
        if not P3.eligible(h['s']): continue
        V = P.sv[h['hw']]; k_ = K[h['q']]; H = V.shape[1]; (y0, y1, x0, x1), Kc, Wq = T.canvas(h['at'], k_, H); (a0, a1, b0, b1), RG, cut = TR.regions(k_, h['at'], H); C = RG['CORE']
        if cut or C.sum() < TR.MINPX: continue
        HS.append(dict(Xc=np.asarray(V[:, y0:y1, x0:x1], np.float32), Kc=Kc, s=int(round(h['s'])), org=(y0, x0), reg=(a0, a1, b0, b1), C=C, X0=np.asarray(V[:, a0:a1, b0:b1], np.float32)))
    return HS
def measure(HS, prof, off0, aF, aM):
    R = []; cl = [0, 0]; NL = len(prof)
    for h in HS:
        D, _ = M2.PM2.delta(h['Xc'], h['Kc'], h['s'], 1., prof, off0, 1 + aF, 1 + aM); ii, jj, val, c0, c255, ne = P3.render(h['Xc'], D, h['Kc']); cl[0] += c0 + c255; cl[1] += ne
        a0, a1, b0, b1 = h['reg']; X1 = h['X0'].copy(); yy, xx = h['org'][0] + ii, h['org'][1] + jj; m = (yy >= a0) & (yy < a1) & (xx >= b0) & (xx < b1); X1[:, yy[m] - a0, xx[m] - b0] = val[:, m]
        zs = [h['s'] + off0 + d for d in range(NL)]; js = [j for j, z in enumerate(zs) if 0 <= z < 17]; zi = [zs[j] for j in js]
        d = np.full((2, NL), np.nan); d[:, js] = TWm.band_lrms(X1[zi], h['C']) - TWm.band_lrms(h['X0'][zi], h['C']); R.append(d)
    R = np.array(R); return np.nanmean(R, 0), np.isfinite(R[:, 0]).sum(0), cl
def show(tag, m, Tt, offs):
    ok = np.abs(m - Tt) <= tol(Tt)
    for b, nb in enumerate(('FINE', 'MIDDLE')): print(f'  {tag} {nb:6s}: ' + ', '.join(f's{int(o):+d} {m[b, j]:+.4f}/{Tt[b, j]:+.4f}{"" if ok[b, j] else " MISS"}' for j, o in enumerate(offs)), flush=True)
    return ok.all()
def solve(HS, offs, prof, Tt, name):
    off0 = int(offs[0]); NL = len(offs); z0 = np.zeros(NL); b, n, _ = measure(HS, prof, off0, z0, z0); mF, _, _ = measure(HS, prof, off0, z0 + DSTEP, z0); mM, _, _ = measure(HS, prof, off0, z0, z0 + DSTEP)
    A = np.stack([(mF - b) / DSTEP, (mM - b) / DSTEP], -1)
    print(f'{name}: profile s{off0:+d}..s{int(offs[-1]):+d}; response (dF/da_F dF/da_M ; dM/da_F dM/da_M): ' + '; '.join(f's{int(o):+d} {A[0, j, 0]:.3f} {A[0, j, 1]:.3f} ; {A[1, j, 0]:.3f} {A[1, j, 1]:.3f} (n {n[j]})' for j, o in enumerate(offs)))
    print(f'  a = 0 baseline (brightness alone), FINE / MIDDLE: ' + ', '.join(f's{int(o):+d} {b[0, j]:+.4f}/{b[1, j]:+.4f}' for j, o in enumerate(offs)))
    a = np.array([np.linalg.solve(A[:, j, :], Tt[:, j] - b[:, j]) for j in range(NL)]).T; m1, _, _ = measure(HS, prof, off0, a[0], a[1]); it = 0
    if not show('VERIFY a*', m1, Tt, offs):
        a = a + np.array([np.linalg.solve(A[:, j, :], Tt[:, j] - m1[:, j]) for j in range(NL)]).T; m1, _, _ = measure(HS, prof, off0, a[0], a[1]); it = 1; show('VERIFY a**', m1, Tt, offs) or M2.stop(f'{name}: gains miss; nothing pinned')
    G = np.round(1 + a, 4); mR, _, cl = measure(HS, prof, off0, G[0] - 1, G[1] - 1); show('VERIFY pinned (4 places)', mR, Tt, offs) or M2.stop(f'{name}: rounded gains miss')
    print(f'  {name} G_FINE = {json.dumps(G[0].tolist())}\n  {name} G_MIDDLE = {json.dumps(G[1].tolist())}\n  clipped {cl[0]} of {cl[1]} edited voxels; refined {it}', flush=True); return G, mR, A, b, it, cl
def main():
    M.pins(); E.md5f(M2.PAINT) == M2.PAINT_MD5 or M2.stop('mr2paint.py is not d3d1e854'); E.md5f(R157) == R157_MD5 or M2.stop('the test rules'); E.md5f(M2.TWN) == M2.TW_MD5 or M2.stop('TW.npz')
    outs = (f'{HERE}/out/GATE_GAINS.npz', f'{HERE}/out/GATE_GAINS_P.npz'); any(os.path.exists(f) for f in outs) and M2.stop('gate gains exist (never refitted)')
    W = np.load(M.RW_NPZ); Z = np.load(M2.TWN); me = E.md5f(os.path.abspath(__file__)); HS = hosts()
    print(f'gate_gains.py {me} (filed (157)) on mr2paint.py {M2.PAINT_MD5}: {len(HS)} of (iii)\'s eligible hosts with a usable core; mask K, k = 1; tolerance max(10 % |T|, .01)', flush=True)
    for f, nm, offs, prof, Tt in ((outs[0], 'GATE (R_W, T_W)', W['offs'], np.round(W['rw'], 4), np.round(Z['tw'], 4)), (outs[1], "GATE_P (R_W', T_W')", W['offsp'], np.round(W['rwp'], 4), np.round(Z['twp'], 4))):
        G, mR, A, b, it, cl = solve(HS, np.asarray(offs), prof, Tt, nm)
        np.savez(f + '.tmp.npz', offs=np.asarray(offs), prof=prof, G_FINE=G[0], G_MIDDLE=G[1], target=Tt, measured=mR, A=A, b=b,
                 meta=json.dumps(dict(code=me, paint=M2.PAINT_MD5, filed='157 a41b14f0', tw=M2.TW_MD5, rw=M.RW_MD5, hosts=len(HS), mask='K', k=1, refined=it, clipped=cl))); os.replace(f + '.tmp.npz', f)
        print(f'saved {f} md5 {E.md5f(f)}', flush=True)
    print(f'peak {E.YC.foot()}')
if __name__ == '__main__': main()
