"""
The batch source is BSL4's own: train3p4bsl.py imported (md5 asserted; it imports train3p4fu5 9dbebef4 and dial_bright a6196263 unchanged), train3p4bsl.build(..., MODE) called exactly as the trainer calls it.
In this process only: the dial's row cap is lifted (d.log; it only limits what is recorded, not what is drawn), and X15.fe2x is wrapped OUTSIDE the dial to count each rendered view's pixels at 255 inside the outline K.
  (c) draw audit: the rendered factors (every view call of K batches) -> quartiles of log2(factor) vs the law (BSL4: U[-0.5, +2.5], quartiles 0.25 / 1.0 / 1.75); gate: each quartile's factor within 10 % of the law's (as BANDS3).
  (d) clip guard: share of painted pixels (inside K, all layers) at 255, over every rendered view; gate <= 5 %.
  (e) known-bad: mode BSL4SHIFT = the band shifted up by 0.3 octave (logu 2^-0.2 .. 2^2.8) is run the same way and must be FLAGGED by the (c) gate against BSL4's law.
  (f) (255f) crop audit as audit_fu5 99d19e8e applies CROP_AUDIT_PUBF 5a9ccfa7 (bad_P4 / miss / foreign host / item table / 32 crops / slots 0-15 = PUB's RP pool for k = 0, 1, 2), with the dial on.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib; H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(f'{H}/train3p4bsl.py') == '5f580f3fde7650cdf8aa84d7a45eb716' or sys.exit('REFUSED: train3p4bsl.py is not 5f580f3f')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4bsl as BS; sys.argv = _argv
R2, FU = BS.R2, BS.FU; X15, T3, A, mbuild, mcell = R2.X15, R2.T3, R2.A, R2.mbuild, BS.mcell
BS.MODES['BSL4SHIFT'] = ('logu', 2 ** -0.2, 2 ** 2.8)          #
LAW = (-0.5, 2.5)
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'cfile', 'todo', 'out')]; p.add_argument('--k', type=int, default=200); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); arm, s = a.todo.split(':'); s = int(s); c = '0B'; arm in ('BSL4', 'BSL4SHIFT') and s in BS.SEEDS or sys.exit('REFUSED: arm / seed')
    R2.CELL == 'P4B' and md5f(a.hosts) == mcell.CELLS['P4B']['hosts'] and md5f(a.cfile) == mcell.CELLS['P4B']['c_file'] or sys.exit('REFUSED: not tonight\'s half / hosts / C file')
    import items3; cg5 = items3.cg5; cgx, px, a2, run = A.frozen(); T3.stem3.add(px, a2); sp = json.load(open(a.split)); t0 = time.time()
    cap = {}; orig = mbuild.paint_source
    def ps(*q): cap['DP'], cap['ink'] = q[2], q[6]; return orig(*q)
    mbuild.paint_source = ps; z, d, Fv, info = BS.build(a, px, a2, c, s, sp, arm); mbuild.paint_source = orig; DP, ink = cap['DP'], cap['ink']; KW = set(DP.names); d.log = 10 ** 9
    CL = dict(px=0, at255=0, views=0); inner = X15.fe2x
    def fe2x(B, E, m, s_, K):
        o = inner(B, E, m, s_, K); v = np.asarray(o); k = np.asarray(K, bool); sel = v[..., k] if v.ndim >= 2 and v.shape[-2:] == k.shape else v
        CL['px'] += int(sel.size); CL['at255'] += int((sel >= 255).sum()); CL['views'] += 1; return o
    X15.fe2x = fe2x
    D0, TU0, W0, src0, _ = T3.world(a, px, a2, c, s, sp, False); r0 = T3.pool('RP', a2, px, D0, TU0, W0, c, s, src0, None)
    same16 = all(np.array_equal(q[0][:16], u[0][:16]) and np.array_equal(q[1][:16], u[1][:16]) for q, u in ((z.at(k), r0.at(k)) for k in range(3))); del D0, TU0, r0
    d.rows = []; CL.update(px=0, at255=0, views=0)
    st = json.load(open(f'{a.kit}/STORES.json'))['stores']; MISS = np.load(f'{a.kit}/miss_0.npy', mmap_mode='r'); BAD, MS = {}, {}
    def bad(w):
        if w not in BAD: BAD[w] = cg5.dil((np.asarray(DP.T(w)) >= 64) | ~np.asarray(DP.P(w)).astype(bool), 8); MS[w] = np.unpackbits(MISS[int(st[w][1])], axis=-1).astype(bool)
        return BAD[w], MS[w]
    X15.LOG = []; V = dict(pairs=0, labelled_px=0, bad_px=0, miss_px=0, foreign_host=0); shapes = set(); nper = set()
    for k in range(a.k):
        n0 = len(d.rows); Xb, Yb = z.at(k); shapes.add(tuple(Xb.shape)); nper.add(len(d.rows) - n0)
        for e in X15.LOG:
            w, i = e['w'], e['i']; ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); Bm, Ms = bad(w); h = (slice(ty, ty + 160), slice(tx, tx + 160)); q = np.asarray(e['ea']) | np.asarray(e['eb'])
            V['pairs'] += 1; V['labelled_px'] += int(q.sum()); V['bad_px'] += int((q & Bm[h]).sum()); V['miss_px'] += int((q & Ms[h]).sum()); V['foreign_host'] += int(w not in KW)
        X15.LOG = []
    IT = dict(items=len(ink.w), ink_bad_px=0, blank_bad_px=0, items_with_blank_bad=0)
    for i, w in enumerate(ink.w):
        Bm, _ = bad(w); ty, tx = int(ink.I[i][7]), int(ink.I[i][8]); b = Bm[ty:ty + 160, tx:tx + 160]; l = ink.lab[i]; IT['ink_bad_px'] += int(((l == 1) & b).sum()); nb = int(((l == 0) & b).sum()); IT['blank_bad_px'] += nb; IT['items_with_blank_bad'] += nb > 0
    f = np.array([r['factor'] for r in d.rows]); u = np.log2(f); qs = np.percentile(u, [25, 50, 75]); lq = [LAW[0] + (LAW[1] - LAW[0]) * p for p in (.25, .5, .75)]
    dev = [float(2 ** (x - y) - 1) for x, y in zip(qs, lq)]; draw_ok = all(abs(x) <= .10 for x in dev)
    crop_ok = same16 and all(sh[0] == 32 for sh in shapes) and V['bad_px'] == V['miss_px'] == V['foreign_host'] == IT['ink_bad_px'] == IT['blank_bad_px'] == 0 and V['pairs'] == 8 * a.k
    clip = CL['at255'] / max(CL['px'], 1)
    R = dict(arm=arm, mode=list(BS.MODES[arm]), seed=s, k=a.k, F_base=Fv, views=len(f), view_calls_per_batch=sorted(nper),
             draw=dict(law_log2=LAW, law_quartiles_log2=lq, quartiles_log2=[float(x) for x in qs], factor_dev=dev, gate='each quartile factor within 10 % of the law (BANDS3)', result='PASS' if draw_ok else ('FLAGGED' if arm == 'BSL4SHIFT' else 'FAIL'),
                       factor_min=float(f.min()), factor_max=float(f.max()), F_max=float(Fv * f.max())),
             clip=dict(painted_px=CL['px'], at255=CL['at255'], share=clip, rendered_views=CL['views'], result='PASS' if clip <= .05 else 'FAIL'),
             crop_255f=dict(result='PASS' if crop_ok else 'FAIL', slots_0_15_equal_PUB_k012=same16, batch_shapes=sorted(shapes), pairs=V, items=IT, rule='CROP_AUDIT_PUBF 5a9ccfa7 (as audit_fu5 99d19e8e, dial on)'),
             dial=info['dial'], code=md5f(os.path.abspath(__file__)), train3p4bsl=md5f(f'{H}/train3p4bsl.py'), sec=round(time.time() - t0), when=time.strftime('%F %T'))
    json.dump(R, open(a.out, 'w'), indent=1, default=str); print(arm, 'draw', R['draw']['result'], [round(x, 4) for x in dev], '| clip', R['clip']['result'], f'{clip:.5f}', '| 255f', R['crop_255f']['result'], '| views', len(f), sorted(nper), a.out, md5f(a.out), flush=True)
if __name__ == '__main__': main()
