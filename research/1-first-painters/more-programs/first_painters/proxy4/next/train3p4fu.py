"""PARIS4 ROUND 2 FOLLOW-UPS FU2 + FU3 ON THE MIRROR (the painter lab; (261) e674PLACE_A2 1 FU2 / FU3, fired by (277) be7b15a6 6 on Read R2-1 9d92a9b9 / 3e627145).
train3p4fu = train3p4r2 6dacd7bb imported UNCHANGED (its build(), CELLS, f_cell, code() and pins; mlog's (258) 5 logger) + a run table of exactly the FU runs and their steps:
  FU2 (longer training): T2R40 (the filed F2 choice when Q1 is not AHEAD) and A40, 38 400 steps (2x), seeds 511 / 512 (the Round 2 seeds, so the 2x - 1x comparison is paired). Tag T3__FU2<CELL>__0B__sS (own tag: the seeds repeat Round 2's).
  FU3 (Q1's added seeds): T1R40 / T2R40 / T4R40 +2 seeds each (513, 514) and A40 +1 (514), 19 200 steps, so each Q1 cell has 4. Tag T3__R2<CELL>__0B__sS (the same filed cells; these seeds were never run, so no name repeats).
Everything else (data, paint, layout, F_FE3, hosts, C sample, R10, logging, record fields) is train3p4r2's; the record adds fu / fu_fileds. TRAINING ONLY: nothing is scored here.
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
RUNS = {('FU2', 'T2R40', 511): 38400, ('FU2', 'T2R40', 512): 38400, ('FU2', 'A40', 511): 38400, ('FU2', 'A40', 512): 38400,
        ('FU3', 'T1R40', 513): 19200, ('FU3', 'T1R40', 514): 19200, ('FU3', 'T2R40', 513): 19200, ('FU3', 'T2R40', 514): 19200,
        ('FU3', 'T4R40', 513): 19200, ('FU3', 'T4R40', 514): 19200, ('FU3', 'A40', 514): 19200}
FU_FILEDS = '(261) e674PLACE_A2 1 FU2 / FU3; (277) be7b15a6 6'
def tag(fu, cell, c, s): return f'T3__{"FU2" if fu == "FU2" else "R2"}{cell}__{c}__s{s}'
def code(): return {'train3p4fu.py': md5f(os.path.abspath(__file__))} | R2.code()
if __name__ == '__main__':
    p = argparse.ArgumentParser(); [p.add_argument(x) for x in ('pack', 'split', 'ink', 'out', 'todo', 'kit', 'items', 'hosts')]; p.add_argument('--cfile', required=True); p.add_argument('--r10', required=True); p.add_argument('--steps', type=int, required=True)
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda']); p.add_argument('--helpers', type=int, default=0); p.add_argument('--dry', action='store_true'); p.add_argument('--log', type=int, default=200); p.add_argument('--stop-after', type=int, default=0); a = p.parse_args()
    cg5, px, a2, run = A.frozen(); stem3.add(px, a2); import torch; torch.set_num_threads(2); stem3.full_precision(); cv2.setNumThreads(1); sp = json.load(open(a.split)); fu, cell, s = a.todo.split(':'); s = int(s); c = '0B'
    assert (fu, cell, s) in RUNS and cell in R2.CELLS and s in X.SEEDS[c] and (a.dry or a.steps == RUNS[(fu, cell, s)] and X15.G.STRONG == 1 and not X15.G.DRYSET), 'REFUSED: not a filed FU run / seed / steps'
    F0.m0_check(); md5f(a.cfile) == R2.CF_MD5 or sys.exit('REFUSED: not C_PUBF_M 961b7e80'); md5f(a.hosts) == mcell.CELLS[R2.CELL]['hosts'] or sys.exit('REFUSED: not HOSTS_P4M')
    os.makedirs(a.out, exist_ok=True); nm = tag(fu, cell, c, s); f = f'{a.out}/{nm}'; assert not os.path.exists(f + '.json'), 'done already'; lg = f + '.steplog.json'; assert not os.path.exists(lg), 'log done already'
    z, F, info = R2.build(a, px, a2, c, s, sp, cell); print(fu, cell, R2.CELLS[cell], 's', s, 'steps', a.steps, 'F_FE3', F if F is None else round(F, 6), info, 'LOG', a.log, 'stop', a.stop_after, flush=True)
    z = C.Ahead(z, a.helpers, a.steps) if a.helpers else z; t = time.time(); r, rows, losses = mlog.logged_train(a2, torch, a.log, a.stop_after)(z, X.NET, M.ts(c, s), a.steps, a.device)
    arm = ('FU2' if fu == 'FU2' else 'R2') + cell
    json.dump(dict(arm=arm, fu=fu, r2cell=cell, cell=c, p4cell=R2.CELL, train_half=mcell.CELLS[R2.CELL]['train_half'], seed=s, steps=a.steps, stop_after=a.stop_after, log=a.log, device=a.device, helpers=a.helpers, gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__,
                   F_FE3=F, info=info, logger=md5f(os.path.abspath(__file__)), code=code(), filed='(258) 16dd191e 5', fu_fileds=FU_FILEDS, batches=rows, losses=losses, sec=time.time() - t), open(lg + '.tmp', 'w')); os.replace(lg + '.tmp', lg); print('STEPLOG', lg, md5f(lg), len(rows), 'batches', len(losses), 'losses', flush=True)
    if r is None: sys.exit(0)
    m, loss = r; torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f + '.pt')
    json.dump(dict(arm=arm, fu=fu, r2cell=cell, spec=R2.CELLS[cell], cell=c, p4cell=R2.CELL, train_half=mcell.CELLS[R2.CELL]['train_half'], seed=s, net=X.NET, steps=a.steps, dry=a.dry, mode='FE3' if F else None, F_FE3=F, G8_ALL=R2.G8_ALL if R2.CELLS[cell]['paint'] == 'Tp' else None,
                   hosts=mcell.CELLS[R2.CELL]['hosts'], c_file=R2.CF_MD5, r10=R2.R10_MD5, kit=mcell.CELLS[R2.CELL]['kit'], items=mcell.CELLS[R2.CELL]['items'], filed_255f='91c74aa2', fileds='(260) ebee92e8 / (264) c9cf7295 / (265) acdd04e0 / (267) f42a4db5 / (268) 5dcPLACE_A94', fu_fileds=FU_FILEDS, info=info, train_loss=loss, sec=time.time() - t,
                   weights=md5f(f + '.pt'), split=md5f(a.split), threads={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')}, device=a.device,
                   gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else a.device, torch=torch.__version__, precision=stem3.precision() | dict(params=stem3.dtypes(m)), steplog=md5f(lg), code=code()), open(f + '.json.tmp', 'w')); os.replace(f + '.json.tmp', f + '.json'); print(f'RUN {nm}: {time.time() - t:.0f} s for {a.steps} steps', flush=True)
