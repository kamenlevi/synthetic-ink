"""lab p4mirror audit_p4fm.py = the painter lab audit_p4f.py 939154c2 on a Paris4 CELL (--cell P4A = the mirror: kit_P4A / ITEMS3_P4A / HOSTS_P4M / C_PUBF_M; --cell P4B = tonight, identity check vs the painter lab's AUDIT_v4).


For one arm (PUBFM0 / PUBFC) and seed: the pool is built with train3p4f's own lines (train3p4f imported, md5 asserted; its remap / f_fe3), then MixB.at(k) for k = 0..K-1 with train3arms15's LOG hook on,
which records every swap pair's ea (label 1), eb (label 0), host window w and item i.
  bad_P4 = cg5.dil((t >= 64) | ~pap, 8) on the WHOLE host window (kit_P4B), then cut to the pair's tile (ty, tx) = ink.I[i][7:9].
  PASS = slots 0-11 of MixB.at(k) byte-equal to PUB's RP pool (built as train3p4 does, no ink) for k = 0, 1, 2 (the checker 17:44); AND every pair: (ea | eb) & bad_P4 == 0, (ea | eb) & miss == 0, and the host is a kit_P4B window; AND every item of the host table: (lab == 1) & bad_P4 == 0 and (lab == 0) & bad_P4 == 0
  (the item check covers every crop that CAN occur, not only the first K batches).
PIXEL COUNT per batch (labelled px only): real ink (slots 0-7, y == 1), real blank (slots 0-11, y == 0), painted ink / painted blank (slots 12-15); shares of the ink half and the blank half.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib, types; HERE = os.path.dirname(os.path.abspath(__file__)); H = HERE if os.path.exists(f'{HERE}/train3p4f.py') else 'LABS/first_painters/code/proxy4/next'; sys.path[:0] = [HERE, H]
import numpy as np
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
F_MD5 = 'dc2cce0382a953c206605679209bc3e9'
md5f(f'{H}/train3p4f.py') == F_MD5 or sys.exit('REFUSED: train3p4f.py is not dc2cce03')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4f as F; import train3p4fm as FM; import mcell; sys.argv = _argv
P4, X15, T3, A, M, L = F.P4, F.X15, F.T3, F.A, F.M, F.L
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'todo', 'out')]; p.add_argument('--k', type=int, default=200); p.add_argument('--cell', required=True, choices=['P4A', 'P4B']); p.add_argument('--cfile', default=None); a = p.parse_args(); cell = a.cell
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); arm, s = a.todo.split(':'); s = int(s); c = '0B'; arm in FM.ARMS and s in P4.SEEDS or sys.exit('REFUSED: arm / seed')
    import items3; cg5 = items3.cg5; cgx, px, a2, run = A.frozen(); T3.stem3.add(px, a2); sp = json.load(open(a.split)); t0 = time.time()
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); real = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)
    DP, TUP, WP, srcP = mcell.world_p4m(A, a2, P4.S, a.kit, a.items, px, s, cell); hr = FM.remap_m(ink, a.hosts, cell); KW = set(DP.names)
    X15.MODE = 'FE3'; X15.F_FE3 = Fv = FM.f_fe3_m(arm, cell, a.cfile, None)
    pp = L.pool0('S', a2, px, DP, TUP, WP, c, s, srcP, ink); nbd = F.strict(pp, DP); z = X15.MixB(real, X15.swapped(pp, ink, px, M.ts(c, s)), M.ts(c, s))      # as train3p4f's own lines
    D0, TU0, W0, src0, _ = T3.world(a, px, a2, c, s, sp, False); r0 = T3.pool('RP', a2, px, D0, TU0, W0, c, s, src0, None)      # the checker 17:44: PUB's pool as train3p4 builds it (no ink)
    same12 = all(np.array_equal(q[0][:12], u[0][:12]) and np.array_equal(q[1][:12], u[1][:12]) for q, u in ((z.at(k), r0.at(k)) for k in range(3))); del D0, TU0, r0
    st = json.load(open(f'{a.kit}/STORES.json'))['stores']; MISS = np.load(f'{a.kit}/miss_0.npy', mmap_mode='r'); BAD, MS = {}, {}
    def bad(w):
        if w not in BAD: BAD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8); MS[w] = np.unpackbits(MISS[int(st[w][1])], axis=-1).astype(bool)
        return BAD[w], MS[w]
    X15.LOG = []; cnt = dict(real_ink=0, real_blank=0, paint_ink=0, paint_blank=0); V = dict(pairs=0, labelled_px=0, bad_px=0, miss_px=0, foreign_host=0)
    for k in range(a.k):
        Xb, Yb = z.at(k); cnt['real_ink'] += int((Yb[:8] == 1).sum()); cnt['real_blank'] += int((Yb[:12] == 0).sum()); cnt['paint_ink'] += int((Yb[12:] == 1).sum()); cnt['paint_blank'] += int((Yb[12:] == 0).sum())
        for e in X15.LOG:
            w, i = e['w'], e['i']; ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); B, Ms = bad(w); h = (slice(ty, ty + 160), slice(tx, tx + 160)); q = np.asarray(e['ea']) | np.asarray(e['eb'])
            V['pairs'] += 1; V['labelled_px'] += int(q.sum()); V['bad_px'] += int((q & B[h]).sum()); V['miss_px'] += int((q & Ms[h]).sum()); V['foreign_host'] += int(w not in KW)
        X15.LOG = []
    IT = dict(items=len(ink.w), ink_bad_px=0, blank_bad_px=0, items_with_blank_bad=0)
    for i, w in enumerate(ink.w):
        B, _ = bad(w); ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); b = B[ty:ty + 160, tx:tx + 160]; l = ink.lab[i]; IT['ink_bad_px'] += int(((l == 1) & b).sum()); nb = int(((l == 0) & b).sum()); IT['blank_bad_px'] += nb; IT['items_with_blank_bad'] += nb > 0
    ok = same12 and V['bad_px'] == V['miss_px'] == V['foreign_host'] == IT['ink_bad_px'] == IT['blank_bad_px'] == 0 and V['pairs'] == 2 * a.k
    ih, bh = cnt['real_ink'] + cnt['paint_ink'], cnt['real_blank'] + cnt['paint_blank']
    R = dict(result='PASS' if ok else 'FAIL', arm=arm, seed=s, k=a.k, slots_0_11_equal_PUB_k012=same12, p4cell=cell, F_FE3=Fv, hosts=mcell.CELLS[cell]['hosts'], strict_blank_removed=nbd, pairs=V, items=IT, pixels=cnt | dict(real_share_of_ink_half=cnt['real_ink'] / max(ih, 1), real_share_of_blank_half=cnt['real_blank'] / max(bh, 1)),
             code=md5f(os.path.abspath(__file__)), train3p4f=F_MD5, train3p4fm=md5f(f'{HERE}/train3p4fm.py'), mcell=md5f(f'{HERE}/mcell.py'), rule='CROP_AUDIT_PUBF 5a9ccfa7', sec=round(time.time() - t0), when=time.strftime('%F %T'))
    json.dump(R, open(a.out, 'w'), indent=1); print(R['result'], json.dumps(dict(pairs=V, items=IT, pixels=R['pixels'])), a.out, md5f(a.out), flush=True)
if __name__ == '__main__': main()
