"""PARIS4 ROUND 2 CELLS ON THE MIRROR (the painter lab; (260) ebee92e8 as amended by (264) c9cf7295, (265) acdd04e0, (267) f42a4db5, (268) 5dcPLACE_A94; cells = CELLS_R2.json dd2ae2db). Trains on half P4B (cell 'P4A' in mcell's naming), cell 0B, 19 200 steps.
Imported UNCHANGED (md5-pinned copies in this folder, of the files the checker checked in lab p4mirror): mcell 68e48459, mbuild 42dc4a49, mlog (train3p4fl's logging lines), train3p4fm 90eac3cc (-> train3p4f dc2cce03); train3p40 0d0a9957;
train3p4n c1662984 (MixD only). NO new batch object: every cell is a filed object over a filed real source.
  REAL SOURCE (real_set):  R0   = PUB's RP pool (T3.pool('RP'), unchanged)
                           R10  = mbuild.union_letters on R10.json de1b6d06's 10 letters (mbuild.letters_k), as train3p40m's PUB40-M does with its 40
                           R40  = the same on C_PUBF_M 961b7e80's 40 (mbuild.load_c) = train3p40m's PUB40-M source
                           Rall = mbuild.union_full on all source windows = train3p4m's PUBR-M source
  PAINT (paint, F_FE3, ratio form (256a) / (265) B):  U = X15.F_FE3 (1.36); T = mbuild.f_fe3_m('PUBFC', 'P4A', C_PUBF_M) = 1.36 x C.G8 / M0.G8; T' = 1.36 x G8_ALL / M0.G8, G8_ALL below ((268) 2);
        source = mbuild.paint_source (HOSTS_P4M remap, FE3 at F, pool0 + (255f) strict, swapped), as train3p4fm.build.
  LAYOUT: no paint -> the union itself (as PUB40 / PUBR train); L1 -> X15.MixB(real, paint, sm) (= train3p4fm's batch source; = MixD(8, 4, 2)); L2 -> MixD(8, 6, 4); L4 -> MixD(8, 8, 8); TFO ((260) 5 (c)) -> MixD(0, 4, 6).
  ORDER (as train3p4n.build): T3.world (ink loaded only for paint cells, as train3p40m / train3p4fm), RP pool, mbuild.world, [real source], [f_fe3 + paint_source], batch object.
IDENTITY CONTROLS (Mac, 200 logged batches + losses byte-equal as JSON, by the lab's cmp_steplog): T1R0 s511 vs train3p4fm PUBFC-M s511; U1R0 s511 vs PUBFM0-M s511; A40 s511 vs train3p40m PUB40-M s511; AR s511 vs train3p4m PUBR-M s511.
Tag T3__R2<CELL>__0B__sS (T' written Tp). Logging (258) 5 via mlog; --stop-after N writes only the step log. C6S is NOT here (lab p4tune's build).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import numpy as np, cv2
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PINS = {'mcell.py': '68e48459db4cfb31ab69e1849b4a425d', 'mbuild.py': '42dc4a497d10491939ad9136e910c3e1', 'train3p4fm.py': '90eac3cc63b530ce6b7e972fc022aced', 'train3p40.py': '0d0a9957039adb2df97244157b720cdf', 'train3p4n.py': 'c1662984cf56277cfd1722cee5852ca7', 'mlog.py': '1534b2f5d128a220da5b59614b249777'}
for f_, m_ in PINS.items(): md5f(f'{H}/{f_}') == m_ or sys.exit(f'REFUSED: {f_} is not {m_[:8]}')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4fm as FM, train3p40 as P40, train3p4n as N; sys.argv = _argv
import mcell, mbuild, mlog
F0, P4, X, X15, T3, A, C, M, L, stem3 = FM.F0, FM.P4, FM.X, FM.X15, FM.T3, FM.A, FM.C, FM.M, FM.L, FM.stem3
CELL, R10_MD5, CF_MD5 = 'P4A', 'de1b6d060bea33f1ba17d974edb19526', '961b7e800153699b4f2927e23072c677'
G8_ALL = 0.0836173406          # (268) 2: P4B's 1 264 eligible letters, meas_targets.targets() on T_P4_VC_P4B cd2ef462 (the checker 22:54); the judge's pick of digits pending -> confirm before freeze
LAY = {1: (8, 4, 2), 2: (8, 6, 4), 4: (8, 8, 8), 'FO': (0, 4, 6)}      # 'FO' = (260) 5 (c) fake-only: no real crop, 4 blank (PUB's slots 8-11), 6 pairs
def cells():
    C_ = {}
    for n, p, l, r, ss in (('A10', None, None, 'R10', (511, 512)), ('A40', None, None, 'R40', (511, 512, 513)), ('AR', None, None, 'Rall', (511, 512, 513)),
                           ('T1R0', 'T', 1, 'R0', (511, 512, 513)), ('T2R0', 'T', 2, 'R0', (511, 512)), ('T4R0', 'T', 4, 'R0', (511, 512)),
                           ('T1R40', 'T', 1, 'R40', (511, 512)), ('T2R40', 'T', 2, 'R40', (511, 512)), ('T4R40', 'T', 4, 'R40', (511, 512)),
                           ('T2R10', 'T', 2, 'R10', (511, 512)), ('T2Rall', 'T', 2, 'Rall', (511, 512)),
                           ('U1R0', 'U', 1, 'R0', (511, 512, 513)), ('U4R0', 'U', 4, 'R0', (511, 512)), ('U1R40', 'U', 1, 'R40', (511, 512)),
                           ('Tp1R0', 'Tp', 1, 'R0', (511, 512, 513)), ('Tp1R40', 'Tp', 1, 'R40', (511, 512, 513)),
                           ('TFO', 'T', 'FO', 'R0', (511, 512))):      # (260) 5 (c): Read 3 (ii) CMOST - PUB AHEAD (READ3 e33f9c40) -> addition, read in R2-2
        C_[n] = dict(paint=p, level=l, real_set=r, seeds=ss)
    return C_
CELLS = cells()
def f_cell(p, cfile):
    if p == 'U': return X15.F_FE3
    if p == 'T': return FM.f_fe3_m('PUBFC', CELL, cfile, None)
    if p == 'Tp': return X15.F_FE3 * G8_ALL / F0.M0['G8']
def real_source(a, px, a2, c, s, p0, DP, TUP, WP, srcP, R):
    """-> (source, info): the cell's real source by the mirror's own build functions"""
    if R == 'R0': return p0, dict(real='PUB RP pool')
    if R == 'Rall': u, pP = mbuild.union_full(a2, px, p0, DP, TUP, WP, srcP, s, M.ts(c, s)); return u, dict(real='Rall', p4_windows=len(srcP), n0=u.n0, nP4=u.nP, share=list(map(float, u.share)))
    if R == 'R40': Ls = mbuild.load_c(a.cfile, CELL)
    else:
        md5f(a.r10) == R10_MD5 or sys.exit('REFUSED: not R10.json de1b6d06'); J = json.load(open(a.r10)); Ls = J['letters']; len(Ls) == 10 or sys.exit('REFUSED: not 10 letters')
        Lc = mbuild.load_c(a.cfile, CELL); [Lc[i] for i in J['index_in_40']] == Ls or sys.exit('REFUSED: R10 is not a subset of the 40 at its filed indexes')
    K = mbuild.letters_k(DP, Ls, px); u, pP, nP_all = mbuild.union_letters(a2, px, p0, DP, TUP, WP, srcP, s, M.ts(c, s), K)
    return u, dict(real=R, letters=len(Ls), letter_windows=sorted({w for w, _, _ in K}), k_px=int(sum(k.sum() for _, k, _ in K)), masked_ink_px=pP.masked_ink_px, nP_all=nP_all, n0=u.n0, nP4=u.nP, share=list(map(float, u.share)))
def build(a, px, a2, c, s, sp, cell):
    """-> (batch source, F or None, info) for cell `cell`, in train3p4n.build's order"""
    Z = CELLS[cell]; paint = Z['paint'] is not None
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, paint); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)                               # PUB's (MB's) real pool, unchanged
    DP, TUP, WP, srcP = mbuild.world(A, a2, P4.S, a.kit, a.items, px, s, CELL); real, info = real_source(a, px, a2, c, s, p0, DP, TUP, WP, srcP, Z['real_set'])
    if not paint: return real, None, dict(info, layout=None)
    F = f_cell(Z['paint'], a.cfile); sm = M.ts(c, s); sw, hr, nbd, pp = mbuild.paint_source(a2, px, DP, TUP, WP, srcP, ink, a.hosts, CELL, c, s, F, sm); R, B, P = LAY[Z['level']]
    z = X15.MixB(real, sw, sm) if Z['level'] == 1 else N.MixD(real, sw, sm, R, B, P)
    return z, F, dict(info, host_windows=hr['host_windows'], strict_blank_removed=nbd, layout=dict(real=R, blank=B, pairs=P, crops=R + B + 2 * P))
def code(): return {'train3p4r2.py': md5f(os.path.abspath(__file__))} | PINS | FM.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--r10', required=True); p.add_argument('--steps', type=int, required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); cell, s = a.todo.split(':'); s = int(s); c = '0B'
    assert cell in CELLS and s in CELLS[cell]['seeds'] and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed Round 2 cell / seed'
    F0.m0_check(); md5f(a.cfile) == CF_MD5 or sys.exit('REFUSED: not C_PUBF_M 961b7e80'); md5f(a.hosts) == mcell.CELLS[CELL]['hosts'] or sys.exit('REFUSED: not HOSTS_P4M')
    os.makedirs(a.out, exist_ok=True); nm = f'T3__R2{cell}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, F, info = build(a, px, a2, c, s, sp, cell); print('R2', cell, CELLS[cell], 's', s, 'F_FE3', F if F is None else round(F, 6), info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm='R2' + cell, r2cell=cell, cell=c, p4cell=CELL, train_half=mcell.CELLS[CELL]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   F_FE3=F, info=info, logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5', batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm='R2' + cell, r2cell=cell, spec=CELLS[cell], cell=c, p4cell=CELL, train_half=mcell.CELLS[CELL]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3' if F else None, F_FE3=F, G8_ALL=G8_ALL if CELLS[cell]['paint'] == 'Tp' else None,
                   hosts=mcell.CELLS[CELL]['hosts'], c_file=CF_MD5, r10=R10_MD5, kit=mcell.CELLS[CELL]['kit'], items=mcell.CELLS[CELL]['items'], filed_255f='91c74aa2', fileds='(260) ebee92e8 / (264) c9cf7295 / (265) acdd04e0 / (267) f42a4db5 / (268) 5dcPLACE_A94', info=info, train_loss=loss, sec=time.time() - t,
                   weights=md5f(f + '.pt'), split=md5f(a.split), threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), code=code()), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
