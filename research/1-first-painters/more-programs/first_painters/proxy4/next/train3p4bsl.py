"""PARIS4 BSL4 (the painter lab; the test rules, the screen's triggered confirmation; PRE-STAGED under (286), runs only after our own figure): FU5's RECIPE WITH THE SCREEN'S PER-USE DIAL AT BROAD, ANCHORED AT M0.
A WRAPPER THAT IMPORTS train3p4fu5.py 9dbebef4 UNCHANGED (which sets train3p4r2's CELL to 'P4B' = tonight's split, trains on half P4A) and dial_bright.py a6196263 UNCHANGED (the screen's dial; the checker CHECKED 00:38, BANDS3 PASS).
  build() = train3p4r2.build's own lines for cell U4R0 (untuned paint F = f_cell('U') = 1.36 = M0, level 4 = N.MixD(8, 8, 8), real source R0), keeping `ink` for the dial, then the screen's call:
  Dial(X15, ink, F, seed, [mode], per='use', force=True).install(z), as train3p4sc does (its band file's 'code' field). Modes: BSL4 = ('logu', 2^-0.5, 2^2.5) (F = 1.36 x 2^U, U ~ U[-0.5, +2.5]);
  BSL4ID = ('logu', 1, 1) = the band collapsed to one value, factor exactly 1.0, so F_FE3 = 1.36 x 1.0, the same float: (287) (b)'s identity arm, refused without --stop-after; its first 200 batches must equal FU5's level-4 s511 stream.
Runs: BSL4 s511-s513, 19 200 steps (LR as Round 2), tag T3__BSL4__0B__sS. Logging (258) 5 by mlog (unchanged) + the dial's per-use draws (recomputed from dial_bright.factor, as train3p4sc). No Paris4 real letter enters.
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
PINS = {'train3p4fu5.py': '9dbebef4c599ca06dced312d985f8861', 'dial_bright.py': 'a61962633a9c29e2fc88ae1106a28c9c'}
for f_, m_ in PINS.items(): md5f(f'{H}/{f_}') == m_ or sys.exit(f'REFUSED: {f_} is not the checked {m_[:8]}')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4fu5 as FU; sys.argv = _argv
import dial_bright as DB
R2 = FU.R2; mcell, mlog, cv2 = FU.mcell, FU.mlog, FU.cv2; X, X15, A, C, M, F0, stem3, T3, N, P4, mbuild = R2.X, R2.X15, R2.A, R2.C, R2.M, R2.F0, R2.stem3, R2.T3, R2.N, R2.P4, R2.mbuild
HALF = FU.HALF; CELL = 'U4R0'; SEEDS = (511, 512, 513); MODES = {'BSL4': ('logu', 2 ** -0.5, 2 ** 2.5), 'BSL4ID': ('logu', 1.0, 1.0)}
FILEDS = '(287) 122289735e25b9ddb0a8605d4b0fb2e7 BSL4; (278) 90b1708e FU5; (271) e1bfa33f 2 BROAD; (285) 39e40358; (286) 5e0ed11d'
def draws(d, K, nv):
    """the dial's factors for logged batches k < K and view calls n < nv, recomputed from dial_bright's pure per-use rule (the draws happen in the forked C.Ahead helpers): factor(mode, seed, -1, 0, (k, n))"""
    return [[round(DB.factor(d.modes[0], d.seed, -1, 0, (k, n)), 9) for n in range(nv)] for k in range(K)]
def build(a, px, a2, c, s, sp, arm):
    """train3p4r2.build's lines for U4R0, keeping `ink` for the dial; -> (dialled batch source, dial, F, info)"""
    Z = R2.CELLS[CELL]; assert Z['paint'] == 'U' and Z['level'] == 4 and Z['real_set'] == 'R0' and R2.CELL == HALF
    D, TU, W, src, ink = T3.world(a, px, a2, c, s, sp, True); p0 = T3.pool('RP', a2, px, D, TU, W, c, s, src, None)
    DP, TUP, WP, srcP = mbuild.world(A, a2, P4.S, a.kit, a.items, px, s, R2.CELL); real, info = R2.real_source(a, px, a2, c, s, p0, DP, TUP, WP, srcP, Z['real_set'])
    F = R2.f_cell(Z['paint'], a.cfile); sm = M.ts(c, s); sw, hr, nbd, pp = mbuild.paint_source(a2, px, DP, TUP, WP, srcP, ink, a.hosts, R2.CELL, c, s, F, sm); Rr, Bb, Pp = R2.LAY[Z['level']]
    z = N.MixD(real, sw, sm, Rr, Bb, Pp); d = DB.Dial(X15, ink, F, s, [MODES[arm]], per='use', force=True); z = d.install(z)
    return z, d, F, dict(info, F_base=F, host_windows=hr['host_windows'], strict_blank_removed=nbd, layout=dict(real=Rr, blank=Bb, pairs=Pp, crops=Rr + Bb + 2 * Pp), dial=d.info())
def code(): return {'train3p4bsl.py': md5f(os.path.abspath(__file__))} | PINS | R2.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--steps', type=int, required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'
    assert arm in MODES and s in SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed BSL4 run / seed'
    arm == 'BSL4' or a.stop_after > 0 or sys.exit('REFUSED: BSL4ID is the identity arm only (needs --stop-after)')
    R2.CELL == HALF or sys.exit('REFUSED: half changed'); F0.m0_check(); md5f(a.cfile) == mcell.CELLS[HALF]['c_file'] or sys.exit('REFUSED: not C_PUBF 1461f236'); md5f(a.hosts) == mcell.CELLS[HALF]['hosts'] or sys.exit('REFUSED: not HOSTS_P4 8c659055')
    os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, d, F, info = build(a, px, a2, c, s, sp, arm); print(arm, MODES[arm], '= U4R0 + dial, half', HALF, 's', s, 'steps', a.steps, 'F_base', round(F, 6), info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm=arm, r2cell=CELL, cell=c, p4cell=HALF, train_half=mcell.CELLS[HALF]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   F_FE3=F, info=info, dial_draws=draws(d, len(rows), 2 * info['layout']['pairs']), logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5', bsl_fileds=FILEDS, batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w'), default=float)
    os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, r2cell=CELL, spec=R2.CELLS[CELL], cell=c, p4cell=HALF, train_half=mcell.CELLS[HALF]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F, dial=info['dial'],
                   hosts=mcell.CELLS[HALF]['hosts'], c_file=mcell.CELLS[HALF]['c_file'], kit=mcell.CELLS[HALF]['kit'], items=mcell.CELLS[HALF]['items'], filed_255f='91c74aa2', bsl_fileds=FILEDS, info=info, train_loss=loss, sec=time.time() - t,
                   weights=md5f(f + '.pt'), split=md5f(a.split), threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), code=code()), open(f + '.json.tmp', 'w'), default=float)
    os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s, weights {md5f(f + ".pt")}', flush=True)
