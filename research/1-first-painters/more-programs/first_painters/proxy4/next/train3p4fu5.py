"""
A WRAPPER THAT IMPORTS train3p4r2.py 6dacd7bb UNCHANGED (md5 asserted; it asserts its own pins) and changes only WHICH RUNS and WHICH HALF'S KIT ((278) 2 (a)'s preferred form):
  R2.CELL = 'P4B' (mcell's 'P4B' = tonight: trains on half P4A, kit_P4B e908172d / ITEMS3_P4B a0627ff3 / HOSTS_P4 8c659055 / C_PUBF 1461f236, the cell lab p4mirror built for its identity controls),
  then R2.build(..., 'U4R0') = untuned paint (F_FE3 = X15.F_FE3 1.36, M0, F0.m0_check()) at level 4 (N.MixD(8, 8, 8): 8 real public, 8 blank, 8 FE3 swap pairs = 32 crops), real source R0 (PUB's RP pool).
  Every build line is train3p4r2's; mbuild.world / paint_source read the cell from R2.CELL at call time.
Runs: FU5 s511-s513, 19 200 steps (LR as Round 2), tag T3__FU5__0B__sS.
Identity arm FU5L1 (refused without --stop-after): R2.build(..., 'U1R0') on the same half = X15.MixB with untuned paint = PUBF-M0's recipe; (278) 2 (b) / (c) compare its first 200 batches with PUBF-M0 s511's.
Logging (258) 5 by mlog (unchanged); --stop-after N writes only the step log. No Paris4 real letter enters. --r10 is not taken (no U cell reads it).
"""
import os
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'
import sys, json, time, argparse, hashlib
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
md5f = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
md5f(f'{H}/train3p4r2.py') == '6dacd7bbde82519cd08b5fc5d94c5de9' or sys.exit('REFUSED: train3p4r2.py is not 6dacd7bb')
_argv = sys.argv; sys.argv = [sys.argv[0]]; import train3p4r2 as R2; sys.argv = _argv
import cv2, mcell, mlog
X, X15, A, C, M, F0, stem3 = R2.X, R2.X15, R2.A, R2.C, R2.M, R2.F0, R2.stem3
HALF = 'P4B'; R2.CELL = HALF                                         # the one change of half: tonight's split (trains on half P4A)
ARMS = {'FU5': 'U4R0', 'FU5L1': 'U1R0'}; SEEDS = (511, 512, 513)
FILEDS = '(278) 90b1708e FU5; (277) be7b15a6 8; (279) 424cf6d6'
def code(): return {'train3p4fu5.py': md5f(os.path.abspath(__file__))} | R2.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--steps', type=int, required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); arm, s = a.todo.split(':'); s = int(s); c = '0B'; cell = ARMS.get(arm)
    assert cell in R2.CELLS and R2.CELLS[cell]['paint'] == 'U' and s in SEEDS and s in X.SEEDS[c] and (a.dry or a.steps == X.STEPS and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed FU5 run / seed'
    arm == 'FU5' or a.stop_after > 0 or sys.exit('REFUSED: FU5L1 is the identity arm only (needs --stop-after)')
    R2.CELL == HALF or sys.exit('REFUSED: half changed'); F0.m0_check(); md5f(a.cfile) == mcell.CELLS[HALF]['c_file'] or sys.exit('REFUSED: not C_PUBF 1461f236'); md5f(a.hosts) == mcell.CELLS[HALF]['hosts'] or sys.exit('REFUSED: not HOSTS_P4 8c659055')
    os.makedirs(a.out, exist_ok=True); nm = f'T3__{arm}__{c}__s{s}'; f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, F, info = R2.build(a, px, a2, c, s, sp, cell); print(arm, '=', cell, R2.CELLS[cell], 'half', HALF, 's', s, 'steps', a.steps, 'F_FE3', round(F, 6), info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    json.dump(dict(arm=arm, r2cell=cell, cell=c, p4cell=HALF, train_half=mcell.CELLS[HALF]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   F_FE3=F, info=info, logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5', fu_fileds=FILEDS, batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, r2cell=cell, spec=R2.CELLS[cell], cell=c, p4cell=HALF, train_half=mcell.CELLS[HALF]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3', F_FE3=F,
                   hosts=mcell.CELLS[HALF]['hosts'], c_file=mcell.CELLS[HALF]['c_file'], kit=mcell.CELLS[HALF]['kit'], items=mcell.CELLS[HALF]['items'], filed_255f='91c74aa2', fileds='(260) ebee92e8 / (264) c9cf7295 / (265) acdd04e0 / (267) f42a4db5 / (268) 5dcPLACE_A94', fu_fileds=FILEDS, info=info, train_loss=loss, sec=time.time() - t,
                   weights=md5f(f + '.pt'), split=md5f(a.split), threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), code=code()), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
