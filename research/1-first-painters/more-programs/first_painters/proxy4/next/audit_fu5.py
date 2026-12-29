"""
The batch source is FU5's own: train3p4fu5.py imported (md5 asserted; it imports train3p4r2 6dacd7bb unchanged and sets the half to 'P4B'), R2.build(..., 'U4R0') called exactly as the trainer calls it.
To see the build's ink table and P4 world, mbuild.paint_source is wrapped IN THIS PROCESS ONLY: the wrapper records its DP and ink arguments and returns the original's result untouched (no file changes).
Then z.at(k) for k = 0..K-1 with train3arms15's LOG hook on (every swap pair's ea (label 1), eb (label 0), host window w, item i), as audit_p4f.
  bad_P4 = cg5.dil((t >= 64) | ~pap, 8) on the WHOLE host window, cut to the pair's tile (ty, tx) = ink.I[i][7:9]; miss from the kit's miss_0.npy.
  PASS = slots 0-15 of z.at(k) byte-equal to PUB's RP pool (built as train3p4 does, no ink) for k = 0, 1, 2 (level 4 keeps PUB's real 0-7 and blank 8-15); AND 8 pairs a batch, every pair (ea | eb) & bad_P4 == 0,
  (ea | eb) & miss == 0, host a kit window; AND every item of the host table: (lab == 1) & bad_P4 == 0 and (lab == 0) & bad_P4 == 0; AND every batch 32 crops.
PIXEL COUNT per batch (labelled px only): real ink (slots 0-7), real blank (slots 0-15), painted ink / blank (slots 16-31).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4fu5 as FU; sys.argv = _argv
R2 = FU.R2; X15, T3, A, M, mbuild, mcell = R2.X15, R2.T3, R2.A, R2.M, R2.mbuild, FU.mcell
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'cfile', 'todo', 'out')]; p.add_argument('--k', type=int, default=200); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); arm, s = a.todo.split(':'); s = int(s); c = '0B'; arm == 'FU5' and s in FU.SEEDS or sys.exit('REFUSED: arm / seed')
    R2.CELL == 'P4B' and md5f(a.hosts) == mcell.CELLS['P4B']['hosts'] and md5f(a.cfile) == mcell.CELLS['P4B']['c_file'] or sys.exit('REFUSED: not tonight\'s half / hosts / C file')
    import items3; cg5 = items3.cg5; cgx, px, a2, run = A.frozen(); T3.stem3.add(px, a2); sp = json.load(open(a.split)); t0 = time.time()
    cap = {}; orig = mbuild.paint_source
    def ps(*q): cap['DP'], cap['ink'] = q[2], q[6]; return orig(*q)
    mbuild.paint_source = ps; z, Fv, info = R2.build(a, px, a2, c, s, sp, FU.ARMS[arm]); mbuild.paint_source = orig; DP, ink = cap['DP'], cap['ink']; KW = set(DP.names)
    D0, TU0, W0, src0, _ = T3.world(a, px, a2, c, s, sp, False); r0 = T3.pool('RP', a2, px, D0, TU0, W0, c, s, src0, None)      # PUB's pool as train3p4 builds it (no ink)
    same16 = all(np.array_equal(q[0][:16], u[0][:16]) and np.array_equal(q[1][:16], u[1][:16]) for q, u in ((z.at(k), r0.at(k)) for k in range(3))); del D0, TU0, r0
    st = json.load(open(f'{a.kit}/STORES.json'))['stores']; MISS = np.load(f'{a.kit}/miss_0.npy', mmap_mode='r'); BAD, MS = {}, {}
    def bad(w):
        if w not in BAD: BAD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8); MS[w] = np.unpackbits(MISS[int(st[w][1])], axis=-1).astype(bool)
        return BAD[w], MS[w]
    X15.LOG = []; cnt = dict(real_ink=0, real_blank=0, paint_ink=0, paint_blank=0); V = dict(pairs=0, labelled_px=0, bad_px=0, miss_px=0, foreign_host=0); shapes = set()
    for k in range(a.k):
        Xb, Yb = z.at(k); shapes.add(tuple(Xb.shape)); cnt['real_ink'] += int((Yb[:8] == 1).sum()); cnt['real_blank'] += int((Yb[:16] == 0).sum()); cnt['paint_ink'] += int((Yb[16:] == 1).sum()); cnt['paint_blank'] += int((Yb[16:] == 0).sum())
        for e in X15.LOG:
            w, i = e['w'], e['i']; ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); B, Ms = bad(w); h = (slice(ty, ty + 160), slice(tx, tx + 160)); q = np.asarray(e['ea']) | np.asarray(e['eb'])
            V['pairs'] += 1; V['labelled_px'] += int(q.sum()); V['bad_px'] += int((q & B[h]).sum()); V['miss_px'] += int((q & Ms[h]).sum()); V['foreign_host'] += int(w not in KW)
        X15.LOG = []
    IT = dict(items=len(ink.w), ink_bad_px=0, blank_bad_px=0, items_with_blank_bad=0)
    for i, w in enumerate(ink.w):
        B, _ = bad(w); ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); b = B[ty:ty + 160, tx:tx + 160]; l = ink.lab[i]; IT['ink_bad_px'] += int(((l == 1) & b).sum()); nb = int(((l == 0) & b).sum()); IT['blank_bad_px'] += nb; IT['items_with_blank_bad'] += nb > 0
    crops32 = all(sh[0] == 32 for sh in shapes)
    ok = same16 and crops32 and V['bad_px'] == V['miss_px'] == V['foreign_host'] == IT['ink_bad_px'] == IT['blank_bad_px'] == 0 and V['pairs'] == 8 * a.k
    ih, bh = cnt['real_ink'] + cnt['paint_ink'], cnt['real_blank'] + cnt['paint_blank']
    R = dict(result='PASS' if ok else 'FAIL', arm=arm, cell=FU.ARMS[arm], half=R2.CELL, seed=s, k=a.k, slots_0_15_equal_PUB_k012=same16, batch_shapes=sorted(shapes), crops32=crops32, F_FE3=Fv, info=info, hosts=mcell.CELLS['P4B']['hosts'], pairs=V, items=IT,
             pixels=cnt | dict(real_share_of_ink_half=cnt['real_ink'] / max(ih, 1), real_share_of_blank_half=cnt['real_blank'] / max(bh, 1)),
             code=md5f(os.path.abspath(__file__)), train3p4fu5=md5f(f'{H}/train3p4fu5.py'), train3p4r2=md5f(f'{H}/train3p4r2.py'), rule='CROP_AUDIT_PUBF 5a9ccfa7 (as audit_p4f 939154c2, level 4)', sec=round(time.time() - t0), when=time.strftime('%F %T'))
    json.dump(R, open(a.out, 'w'), indent=1, default=str); print(R['result'], json.dumps(dict(pairs=V, items=IT, pixels=R['pixels'], shapes=sorted(shapes)), default=str), a.out, md5f(a.out), flush=True)
if __name__ == '__main__': main()
