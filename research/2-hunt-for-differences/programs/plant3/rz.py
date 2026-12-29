"""lab bench (142) (iii), step 1: r_z, fixed before any reader score. Reader-free; CT of TR2 (i)'s letters only (0B TRAIN, fold 0; tr2.py 560c8351's letters, TR2_i.npz).
Per letter and layer z in round(s)+1..+4: db_z = log median CT over the letter's CORE (TRATIO's regions: outline eroded 4 px) - mean over its NEAR sites of log median CT over the same core shape.
r_z = exp(place-weighted db_z) - 1, read_mix.est's weighting (sqrt(n) per place), 99 % places resampled (printed only). Letters: those with l4 finite in TR2_i.npz (449).
Bridge: the median over the four layers pooled must equal TR2_i.npz's MED[..., 1] for every site (exact), else STOP. CPU, nice 17, 4 threads."""
import os, sys, json
os.environ.setdefault('OMP_NUM_THREADS', '4')
LB = 'LABS/'; sys.path[:0] = [f'{LB}/tratio2', f'{LB}/tratio']
import tr2 as T2
TR, E, np, cg5 = T2.TR, T2.E, T2.np, T2.cg5
def main():
    T2.pins(); E.md5f(T2.__file__) == '560c8351fdc9f525d8402448fa4b5a01' or T2.stop('tr2.py is not 560c8351')
    z, K = T2.load_letters('i', T2.LET_MD5['i']); Z = np.load(f'{T2.OUT}/TR2_i.npz', allow_pickle=True); E.md5f(f'{T2.OUT}/TR2_i.npz') == '5957e958736bc309253f9e03e1b0807e' or T2.stop('TR2_i.npz')
    l4 = Z['l4']; ok = np.isfinite(l4); P = cg5.Pack(E.PACK, 0, 'train'); T2.no_h1([P.names[int(w)] for w in set(z['w'].tolist())]); rr = np.rint(np.asarray(z['surf'], float)).astype(int)
    MZ = np.full((len(K), 4, 4), np.nan); mx = 0.
    for q in np.flatnonzero(ok):
        V = P.sv[int(z['w'][q])]; H = V.shape[1]; k = K[q]; sites = [tuple(int(v) for v in z['own'][q])] + [tuple(int(v) for v in p) for p in z['near'][q] if p[0] >= 0]
        z4 = rr[q] + T2.L4
        for i, p in enumerate(sites):
            (y0, y1, x0, x1), RG, cut = TR.regions(k, p, H)
            if cut: continue
            va = np.asarray(V[:, y0:y1, x0:x1])[:, RG['CORE']]; MZ[q, i] = [np.median(va[zz]) for zz in z4]
            if np.isfinite(Z['MED'][q, i, 1]): mx = max(mx, abs(float(np.median(va[z4])) - float(Z['MED'][q, i, 1])))
    print(f'BRIDGE: pooled s+1..s+4 core median vs TR2_i MED[..., 1]: largest |difference| {mx:.2e} (must be 0)', flush=True); mx == 0 or T2.stop('bridge failed')
    with np.errstate(all='ignore'): LM = np.log(MZ); db = LM[:, 0] - np.nanmean(LM[:, 1:], 1)          # (n, 4)
    place = z['place']; rz = []
    for j in range(4):
        o = ok & np.isfinite(db[:, j]); e = TR.est(db[o, j][None], place[o]); rz.append(np.exp(e[0]) - 1)
        print(f'  s+{j + 1}: db {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] (99 %, {e[3]} places, {o.sum()} letters) -> r = {np.exp(e[0]) - 1:+.4f}')
    o = ok & np.isfinite(db).all(1); e = TR.est(db[o].mean(1)[None], place[o]); print(f'  the four layers averaged: db {e[0]:+.4f} [{e[1]:+.4f}, {e[2]:+.4f}] -> r {np.exp(e[0]) - 1:+.4f}')
    print('R_Z = ' + json.dumps([round(float(x), 4) for x in rz]))
    np.savez(f'{LB}/plant3/out/RZ.npz', MZ=MZ, db=db, ok=ok, rz=np.array(rz))
if __name__ == '__main__': main()
