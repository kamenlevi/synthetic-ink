"""
The batch source is built as the painter lab's train3p4sc 9e7418d8 build() does, from train3p4r2 6dacd7bb's own functions (imported UNCHANGED): T3.world, T3.pool('RP') (R0 = PUB's RP pool), mbuild.world, R2.real_source('R0'),
  F = R2.f_cell('Tp', cfile), mbuild.paint_source(..., F, sm), z = N.MixD(real, sw, sm, *R2.LAY[2]); then Dial(X15, ink, F, seed, modes, switch, per='use', force=True).install(z), modes from the band file BANDS (md5 asserted, anchor == F to 1e-15).

Per batch k < K: slot md5s (x and y, all 22 slots) and, from train3arms15's LOG, per painted view the clip count (painted px at 255) and audit_p4t c64e7381's view(); the dial's per-view log (k, n, view, phase, factor).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); NX = 'LABS/first_painters/code/proxy4/next'
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PIN = {f'{HERE}/audit_p4t.py': 'c64e7381051fd8bc0768ec492a720f51', f'{HERE}/dial_bright.py': 'a61962633a9c29e2fc88ae1106a28c9c', f'{NX}/train3p4r2.py': '6dacd7bbde82519cd08b5fc5d94c5de9'}
for _f, _m in PIN.items(): md5f(_f) == _m or sys.exit(f'REFUSED: {_f} is not {_m}')
sys.path[:0] = [HERE, NX]
import numpy as np, cv2
h = lambda v: hashlib.md5(np.ascontiguousarray(v).tobytes()).hexdigest()
def slots(b): return [[h(b[0][j]), h(b[1][j])] for j in range(len(b[0]))]
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'kit', 'items', 'hosts', 'out')]; p.add_argument('--cfile', required=True); p.add_argument('--afile', default=None)
    p.add_argument('--bands', required=True); p.add_argument('--bands-md5', required=True); p.add_argument('--mode', required=True, choices=['MATCHED', 'COLLAPSED', 'BROAD', 'FAINT', 'CURRIC', 'FAINT_SHIFT', 'NODIAL'])
    p.add_argument('--k', type=int, default=400); p.add_argument('--seed', type=int, default=511); a = p.parse_args()
    os.path.exists(a.out) and sys.exit('REFUSED: output exists'); os.getpriority(os.PRIO_PROCESS, 0) >= 15 or sys.exit('REFUSED: run at nice >= 15'); md5f(a.bands) == a.bands_md5 or sys.exit('REFUSED: band file md5')
    BF = json.load(open(a.bands)); SW = a.k // 2; T = lambda L: [tuple(m) for m in L]
    MODES = {q: T(BF['modes'][q]['modes']) for q in ('MATCHED', 'BROAD', 'FAINT', 'CURRIC')} | {q: T(BF['audit_only'][q]['modes']) for q in ('COLLAPSED', 'FAINT_SHIFT')}
    import audit_p4t as AU, dial_bright as DB
    _argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4r2 as R2; sys.argv = _argv
    N, mbuild, X15, T3, A, M, stem3 = R2.N, R2.mbuild, R2.X15, R2.T3, R2.A, R2.M, R2.stem3
    s = a.seed; c = '0B'; a.todo = f'Tp:{s}'; t0 = time.time(); cg5, px, a2, run = A.frozen(); stem3.add(px, a2); cv2.setNumThreads(1); sp = json.load(open(a.split))
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                                     # train3p4sc 9e7418d8 build()'s lines
    DP, TUP, WP, srcP = mbuild.world(A, a2, R2.P4.S, a.kit, a.items, px, s, R2.CELL); real, info = R2.real_source(a, px, a2, c, s, p0, DP, TUP, WP, srcP, 'R0')
    F = R2.f_cell('Tp', a.cfile); abs(float(BF['anchor_F_TP']) - F) < 1e-15 or sys.exit('REFUSED: band anchor is not F_T'); sm = M.ts(c, s)
    sw, hr, nbd, pp = mbuild.paint_source(a2, px, DP, TUP, WP, srcP, ink, a.hosts, R2.CELL, c, s, F, sm); Rr, Bb, Pp = R2.LAY[2]; z = N.MixD(real, sw, sm, Rr, Bb, Pp)
    F0 = X15.F_FE3; print('built screen layout MixD', (Rr, Bb, Pp), 'F', F, 'X15.F_FE3', F0, round(time.time() - t0), 's', flush=True)
    d = None
    if a.mode != 'NODIAL':
        ms = MODES[a.mode]; d = DB.Dial(X15, ink, F, s, ms, switch=(SW if len(ms) == 2 else None), per='use', force=True); d.log = 10 ** 9; z = d.install(z)
    SL, clip, rows = [], [0, 0], []
    for k in range(a.k):
        X15.LOG = []; b = z.at(k); E = X15.LOG; X15.LOG = None; SL.append(slots(b))
        for e in E:
            B = np.asarray(e['B'], np.int16)
            for R_, K_, r_ in ((e['ua'], e['Ka'], e['s']), (e['ub'], e['Kb'], e['sb'])):
                R = np.asarray(R_, np.int16); P = R != B; clip[0] += int((P & (R == 255)).sum()); clip[1] += int(P.sum()); o = AU.view(e['B'], R_, K_, r_, e['box']); o.update(place=str(e['w'])); rows.append(o)
        if k % 100 == 0: print('k', k, round(time.time() - t0), 's', flush=True)
    if d is not None: d.uninstall(); 'use' not in vars(ink) or sys.exit('REFUSED: ink.use not removed')
    X15.F_FE3 == F0 or sys.exit('REFUSED: F_FE3 not restored'); S = AU.summary(rows)
    O = dict(tool='bands3_audit.py', mode=a.mode, layout=[Rr, Bb, Pp], F_T=F, X15_F_FE3=F0, bands_md5=a.bands_md5, seed=s, k=a.k, audit_switch=SW, slots_per_batch=len(SL[0]), slots=SL, painted_views_logged=len(rows),
             dial=(None if d is None else dict(info=d.info(), rows=[[r['k'], r['n'], r['view'], r['phase'], r['factor']] for r in d.rows])), clip_px=clip, clip255_share=clip[0] / max(clip[1], 1), G8=S['G8'], G8_quartiles=S['G8_quartiles'], G5=S['G5'],
             host_windows=hr['host_windows'], strict_blank_removed=nbd, code={'bands3_audit.py': md5f(os.path.abspath(__file__))} | {os.path.basename(f): m for f, m in PIN.items()}, sec=time.time() - t0)
    json.dump(O, open(a.out + '.tmp', 'w')); os.replace(a.out + '.tmp', a.out); print('BANDS3', a.mode, 'views', len(rows), 'clip', round(O['clip255_share'], 5), 'G8', round(S['G8'], 4), a.out, md5f(a.out), flush=True)
